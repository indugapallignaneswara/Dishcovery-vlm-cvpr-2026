"""Recompute jv4 MaxSim with corrected axis — BATCHED version.

Bug: jv4_multivector_encode.py:150 used `scores.max(dim=0)` (max over image patches,
sum over caption tokens). Canonical ColBERT MaxSim with image-as-query is
`Σ_p max_t <i_p, c_t>` → max over caption tokens (dim=1), sum over image patches.

Batched implementation: pad images to P_max, batch caption matmul on GPU.
"""
from __future__ import annotations
import argparse, logging, time
import numpy as np
import torch

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("jv4mv-fix")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--img-mv", default="submissions/jv4_mv_t2_img_emb.npy")
    ap.add_argument("--txt-mv", default="submissions/jv4_mv_t2_txt_emb.npy")
    ap.add_argument("--output", required=True)
    ap.add_argument("--direction", default="image_query", choices=["image_query", "caption_query"])
    ap.add_argument("--cap-batch", type=int, default=32)
    args = ap.parse_args()

    log.info("Loading multi-vectors...")
    img_mv = np.load(args.img_mv, allow_pickle=True)
    txt_mv = np.load(args.txt_mv, allow_pickle=True)
    N, C = len(img_mv), len(txt_mv)
    P_lens = np.array([x.shape[0] for x in img_mv])
    Q_lens = np.array([x.shape[0] for x in txt_mv])
    P_max = int(P_lens.max()); Q_max = int(Q_lens.max())
    D = img_mv[0].shape[1]
    log.info(f"N={N} (P max={P_max}), C={C} (Q max={Q_max}), D={D}")

    # L2 normalize
    def l2n(x):
        x = x.astype(np.float32)
        n = np.linalg.norm(x, axis=-1, keepdims=True) + 1e-8
        return (x / n).astype(np.float16)

    # Pad and stack images: (N, P_max, D)
    img_pad = np.zeros((N, P_max, D), dtype=np.float16)
    img_mask = np.zeros((N, P_max), dtype=bool)  # True where REAL patch
    for i, x in enumerate(img_mv):
        xn = l2n(x)
        img_pad[i, :xn.shape[0]] = xn
        img_mask[i, :xn.shape[0]] = True
    img_gpu = torch.from_numpy(img_pad).to("cuda")              # (N, P_max, D)
    img_mask_gpu = torch.from_numpy(img_mask).to("cuda")        # (N, P_max) bool
    log.info(f"Image tensor on GPU: {img_gpu.shape} dtype={img_gpu.dtype} VRAM={torch.cuda.memory_allocated()/1024**3:.2f}GB")

    sim = np.zeros((N, C), dtype=np.float32)

    t0 = time.time()
    for c0 in range(0, C, args.cap_batch):
        c1 = min(c0 + args.cap_batch, C)
        B = c1 - c0
        # Pad caption batch: (B, Q_max, D)
        txt_pad = np.zeros((B, Q_max, D), dtype=np.float16)
        txt_mask = np.zeros((B, Q_max), dtype=bool)
        for k, ci in enumerate(range(c0, c1)):
            xn = l2n(txt_mv[ci])
            txt_pad[k, :xn.shape[0]] = xn
            txt_mask[k, :xn.shape[0]] = True
        txt_gpu = torch.from_numpy(txt_pad).to("cuda")          # (B, Q_max, D)
        txt_mask_gpu = torch.from_numpy(txt_mask).to("cuda")    # (B, Q_max) bool

        # scores: (N, B, P_max, Q_max) = img_gpu @ txt_gpu.T per pair
        # Compute via einsum: i_npd @ t_bqd -> s_nbpq
        # But (N, B, P_max, Q_max) might be huge. N=2892, B=32, P_max=~?, Q_max=~?
        # If P_max=300, Q_max=128: 2892 * 32 * 300 * 128 * 2 (fp16) = 7.1 GB per batch — OK
        scores = torch.einsum("npd,bqd->nbpq", img_gpu, txt_gpu)  # fp16

        # Mask out padding entries to -inf (for max) or 0 (for sum)
        # img_mask_gpu: (N, P_max), txt_mask_gpu: (B, Q_max)
        # Set scores[n, b, p, q] = -inf where img_mask[n, p] is False OR txt_mask[b, q] is False
        # Use very negative number for fp16
        VERY_NEG = -65000.0  # fp16 safe
        # Mask along p: scores[~img_mask] -> VERY_NEG
        p_mask = img_mask_gpu.unsqueeze(1).unsqueeze(-1)         # (N, 1, P_max, 1)
        q_mask = txt_mask_gpu.unsqueeze(0).unsqueeze(-2)         # (1, B, 1, Q_max)
        scores = torch.where(p_mask & q_mask, scores, torch.tensor(VERY_NEG, dtype=scores.dtype, device=scores.device))

        if args.direction == "image_query":
            # For each (n, b, p): max over q. Then sum over p (only real patches).
            maxs = scores.max(dim=-1).values                    # (N, B, P_max)
            # Zero out padding patches before summing
            maxs = torch.where(img_mask_gpu.unsqueeze(1), maxs, torch.zeros_like(maxs))
            s = maxs.sum(dim=-1)                                # (N, B)
        else:
            # caption_query (original): for each (n, b, q): max over p. Then sum over q.
            maxs = scores.max(dim=-2).values                    # (N, B, Q_max)
            maxs = torch.where(txt_mask_gpu.unsqueeze(0), maxs, torch.zeros_like(maxs))
            s = maxs.sum(dim=-1)                                # (N, B)

        sim[:, c0:c1] = s.float().cpu().numpy()
        del scores, maxs, s, txt_gpu, txt_mask_gpu

        if (c0 // args.cap_batch) % 5 == 0 or c1 == C:
            elapsed = time.time() - t0
            done = c1
            rate = done / elapsed
            eta = (C - done) / max(rate, 1e-6) / 60
            log.info(f"  cap {done}/{C} rate={rate:.1f}/s ETA={eta:.1f}min VRAM={torch.cuda.memory_allocated()/1024**3:.1f}GB")

    log.info(f"Done in {(time.time()-t0)/60:.1f}min")
    log.info(f"Sim: {sim.shape} mean={sim.mean():.4f} std={sim.std():.4f} unique-top1={len(set(sim.argmax(1).tolist()))}")
    np.save(args.output, sim.astype(np.float32))
    log.info(f"Saved → {args.output}")


if __name__ == "__main__":
    main()
