"""End-to-end inference pipeline. Computes T1 and T2 predictions in-memory and
writes the final submission CSV. No intermediate template CSV is read or
copied.

T2 path:
    base_t2 (6-way) + 0.20*zrow(slot)
                    + 20.0*qwen_full   (sparse top-K from Qwen3-VL-Reranker)
                    + 0.5 *zrow(f4its_dfn5b)
                    + 0.5 *zrow(jv4_mv)
                    + 0.5 *zrow(f4its_llm)
                    + 0.5 *zrow(q3vl_embedding)
    -> three NNN(K=20, lam=L) variants for L in {3.0, 2.0, 0.5} (proper formula
       for the last)
    -> three (asymmetric DSL T=3) -> argmax  ==> three T2 prediction arrays
    -> Borda T2 (plurality vote across the three; threshold=2; first array is
       the anchor)

T1 path:
    For each base in {ens6way_dfn5b_t1, ens7way_jv4_t1, ens6way_multicap_t1,
                      ens6way_tta_t1}:
        base_z = zrow(base) -> NNN(K=20, lam=0.3) -> zrow
        fused  = base_z + 0.20 * zrow(qwen_ing_prior_t1)
        preds  = adaptive_k_gap(fused, k_min=1, k_max=6)
    -> Four T1 multi-label prediction sets per image
    -> Borda T1 (keep an ingredient if at least threshold of the four
       inputs include it; threshold=2)

Final CSV row order is taken from the dataset's images.txt manifests.
"""
from __future__ import annotations
import argparse, csv, logging
from collections import Counter
from pathlib import Path
import numpy as np

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("phase2-full")


def zrow(s):
    m = s.mean(1, keepdims=True); sd = s.std(1, keepdims=True) + 1e-6
    return (s - m) / sd


def softmax(x, axis, T=1.0):
    x = x * T; x = x - x.max(axis=axis, keepdims=True); ex = np.exp(x)
    return ex / (ex.sum(axis=axis, keepdims=True) + 1e-12)


def dsl_asym(A, T):
    Ap = softmax(A, axis=0, T=T)
    return softmax(A * Ap, axis=1, T=1.0)


def nnn_count_based(sim, K, lam):
    N, C = sim.shape
    topk = np.argpartition(-sim, K, axis=1)[:, :K]
    kappa = np.zeros(C, dtype=np.float64)
    for i in range(N):
        kappa[topk[i]] += 1
    kappa_safe = np.maximum(kappa, 1.0)
    beta = np.log(kappa_safe / kappa_safe.mean())
    return (sim - lam * beta[None, :]).astype(np.float32)


def nnn_paper_proper(sim, K, lam):
    topk_q = np.argpartition(-sim, K, axis=0)[:K, :]
    gathered = np.take_along_axis(sim, topk_q, axis=0)
    beta = gathered.mean(axis=0).astype(np.float64)
    return (sim - lam * beta[None, :]).astype(np.float32)


def adaptive_k_gap(sim_row, k_min=1, k_max=6):
    order = np.argsort(-sim_row)
    top = sim_row[order[:k_max]]
    diffs = top[:-1] - top[1:]
    if len(diffs) == 0:
        return order[:k_min].tolist()
    cut = int(np.argmax(diffs)) + 1
    cut = max(k_min, min(k_max, cut))
    return sorted(order[:cut].tolist())


def t1_pipeline_one_base(base_t1, qwen_prior, w_prior, nnn_K, nnn_lam, k_min, k_max):
    base_z = zrow(base_t1)
    base_z = nnn_count_based(base_z, K=nnn_K, lam=nnn_lam)
    base_z = zrow(base_z)
    prior_z = zrow(qwen_prior)
    fused = base_z + w_prior * prior_z
    return [adaptive_k_gap(fused[i], k_min, k_max) for i in range(fused.shape[0])]


def borda_t1(prediction_sets_per_image, threshold, anchor_idx=0):
    n = len(prediction_sets_per_image[0])
    out = []
    for i in range(n):
        votes = Counter()
        for sets in prediction_sets_per_image:
            for ing in sets[i]:
                votes[ing] += 1
        kept = sorted([ing for ing, v in votes.items() if v >= threshold])
        if not kept:
            kept = sorted(prediction_sets_per_image[anchor_idx][i])
        out.append(kept)
    return out


def borda_t2(arrays, threshold, anchor_idx=0):
    n = len(arrays[0])
    out = np.zeros(n, dtype=np.int64)
    for i in range(n):
        votes = Counter()
        for arr in arrays:
            votes[int(arr[i])] += 1
        top, count = votes.most_common(1)[0]
        if count >= threshold and top != int(arrays[anchor_idx][i]):
            out[i] = top
        else:
            out[i] = int(arrays[anchor_idx][i])
    return out


def main():
    ap = argparse.ArgumentParser()
    # T2 inputs
    ap.add_argument("--t2-base",            required=True, help="6-way T2 base ensemble (z-row averaged)")
    ap.add_argument("--slot-sim",           required=True)
    ap.add_argument("--qwen-rerank-probs",  required=True, help="(N_t2, top_k) Qwen3-VL-Reranker raw probs")
    ap.add_argument("--blip-topk-cand",     required=True, help="(N_t2, top_k) BLIP-ITM top-K column indices")
    ap.add_argument("--f4its-dfn5b-sim",    required=True)
    ap.add_argument("--jv4mv-sim",          required=True)
    ap.add_argument("--f4its-llm-sim",      required=True)
    ap.add_argument("--q3vle-sim",          required=True)
    # T1 inputs
    ap.add_argument("--t1-bases", nargs="+", required=True,
                    help="One or more T1 base ensemble .npy paths (e.g. ens6way_dfn5b, ens7way_jv4, "
                         "ens6way_multicap, ens6way_tta). Each gets independent NNN + qwen prior + "
                         "adaptive-k decoding; the resulting prediction sets are Borda-fused.")
    ap.add_argument("--qwen-prior-t1",      required=True, help="(N_t1, 399) boolean prior")
    # Manifests
    ap.add_argument("--t1-images-txt",      required=True)
    ap.add_argument("--t2-images-txt",      required=True)
    # T2 hyperparams
    ap.add_argument("--w-slot",             type=float, default=0.20)
    ap.add_argument("--w-qwen-full",        type=float, default=20.0)
    ap.add_argument("--w-f4its-dfn5b",      type=float, default=0.5)
    ap.add_argument("--w-jv4mv",            type=float, default=0.5)
    ap.add_argument("--w-f4its-llm",        type=float, default=0.5)
    ap.add_argument("--w-q3vle",            type=float, default=0.5)
    ap.add_argument("--nnn-K-t2",           type=int,   default=20)
    ap.add_argument("--nnn-lam-t2-list",    nargs="+", type=float, default=[3.0, 2.0, 0.5])
    ap.add_argument("--nnn-t2-formulae",    nargs="+", default=["count", "count", "proper"],
                    help="One of {count, proper} per NNN variant")
    ap.add_argument("--dsl-T",              type=float, default=3.0)
    ap.add_argument("--borda-t2-threshold", type=int,   default=2)
    # T1 hyperparams
    ap.add_argument("--w-prior-t1",         type=float, default=0.20)
    ap.add_argument("--nnn-K-t1",           type=int,   default=20)
    ap.add_argument("--nnn-lam-t1",         type=float, default=0.3)
    ap.add_argument("--k-min",              type=int,   default=1)
    ap.add_argument("--k-max",              type=int,   default=6)
    ap.add_argument("--borda-t1-threshold", type=int,   default=3,
                    help="Keep an ingredient if at least this many T1 base "
                         "predictions include it. Default 3 matches the LB "
                         "reference recipe for 4- or 5-way Borda.")
    ap.add_argument("--output",             required=True)
    args = ap.parse_args()

    # === Stage 1: T2 pre-DSL stack ============================================
    base_t2 = np.load(args.t2_base).astype(np.float32)
    slot    = np.load(args.slot_sim).astype(np.float32)
    qwen_p  = np.load(args.qwen_rerank_probs).astype(np.float32)
    blip_tk = np.load(args.blip_topk_cand).astype(np.int64)
    f4dfn5b = np.load(args.f4its_dfn5b_sim).astype(np.float32)
    jv4mv   = np.load(args.jv4mv_sim).astype(np.float32)
    f4llm   = np.load(args.f4its_llm_sim).astype(np.float32)
    q3vle   = np.load(args.q3vle_sim).astype(np.float32)
    log.info(f"T2 inputs loaded; base shape={base_t2.shape}")

    qmin = qwen_p.min(axis=1, keepdims=True)
    qmax = qwen_p.max(axis=1, keepdims=True)
    qwen_minmax = (qwen_p - qmin) / (qmax - qmin + 1e-8)
    qwen_full = np.zeros_like(base_t2)
    np.put_along_axis(qwen_full, blip_tk, qwen_minmax, axis=1)

    pre_dsl = (base_t2
               + args.w_slot        * zrow(slot)
               + args.w_qwen_full   * qwen_full
               + args.w_f4its_dfn5b * zrow(f4dfn5b)
               + args.w_jv4mv       * zrow(jv4mv)
               + args.w_f4its_llm   * zrow(f4llm)
               + args.w_q3vle       * zrow(q3vle))
    log.info(f"T2 pre-DSL: shape={pre_dsl.shape} mean={pre_dsl.mean():.3f} std={pre_dsl.std():.3f}")

    # === Stage 2: three NNN variants, then asymmetric DSL, then argmax ========
    if len(args.nnn_lam_t2_list) != len(args.nnn_t2_formulae):
        raise ValueError("--nnn-lam-t2-list and --nnn-t2-formulae must be the same length")
    t2_argmaxes = []
    for lam, formula in zip(args.nnn_lam_t2_list, args.nnn_t2_formulae):
        if formula == "count":
            corr = nnn_count_based(pre_dsl, K=args.nnn_K_t2, lam=lam)
        elif formula == "proper":
            corr = nnn_paper_proper(pre_dsl, K=args.nnn_K_t2, lam=lam)
        else:
            raise ValueError(f"Unknown NNN formula: {formula}")
        argmax = dsl_asym(corr, T=args.dsl_T).argmax(axis=1)
        log.info(f"  NNN ({formula}, lam={lam}): unique top-1 = {len(set(argmax.tolist()))}")
        t2_argmaxes.append(argmax)
    t2_pred = borda_t2(t2_argmaxes, threshold=args.borda_t2_threshold, anchor_idx=0)
    log.info(f"T2 final (Borda over {len(t2_argmaxes)}): unique top-1 = {len(set(t2_pred.tolist()))}")

    # === Stage 3: T1 pipeline per base, then Borda ============================
    qwen_prior_t1 = np.load(args.qwen_prior_t1).astype(np.float32)
    log.info(f"T1 qwen prior loaded: shape={qwen_prior_t1.shape}")

    t1_prediction_sets = []
    for base_path in args.t1_bases:
        base_t1 = np.load(base_path).astype(np.float32)
        log.info(f"  T1 base {base_path}: shape={base_t1.shape}")
        preds = t1_pipeline_one_base(base_t1, qwen_prior_t1,
                                     w_prior=args.w_prior_t1,
                                     nnn_K=args.nnn_K_t1,
                                     nnn_lam=args.nnn_lam_t1,
                                     k_min=args.k_min, k_max=args.k_max)
        t1_prediction_sets.append(preds)
    t1_final = borda_t1(t1_prediction_sets, threshold=args.borda_t1_threshold, anchor_idx=0)
    k_dist = np.bincount([len(p) for p in t1_final])
    log.info(f"T1 final (Borda over {len(t1_prediction_sets)}): k-dist={dict(enumerate(k_dist))}")

    # === Stage 4: write CSV ===================================================
    with open(args.t1_images_txt) as f:
        n_t1 = sum(1 for line in f if line.strip())
    with open(args.t2_images_txt) as f:
        n_t2 = sum(1 for line in f if line.strip())

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["row_id", "Usage", "class_ids", "Task"])
        w.writeheader()
        for i in range(n_t1):
            w.writerow({"row_id": i, "Usage": "Public",
                        "class_ids": "-".join(map(str, sorted(t1_final[i]))),
                        "Task": "multi"})
        for i in range(n_t2):
            w.writerow({"row_id": n_t1 + i, "Usage": "Public",
                        "class_ids": str(int(t2_pred[i])),
                        "Task": "single"})
    log.info(f"Saved -> {args.output}  (rows: {n_t1} T1 + {n_t2} T2 = {n_t1 + n_t2})")


if __name__ == "__main__":
    main()
