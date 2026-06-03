"""Direct Ingredient Matching for Test1 (multi-label F1).

For each test image:
  - VLM extracted an ingredients list (e.g., ["tofu", "minced meat", "green onions"])
  - Test1 candidates are "A plate of food containing X" where X is a single ingredient
  - Score each candidate against VLM ingredients using:
      * exact string match (token-level)
      * lemma match (simple stemming + singular/plural)
      * BGE semantic match (fallback)
  - Produce a (N_images, 399) sim matrix
  - Fuse with existing CLIP ensemble sim

This bypasses CLIP image-text space entirely on the ingredient side — no more
semantic hallucination (tofu != soy milk) that doomed VLM-as-query.

Usage:
  python scripts/vlm_ingredient_match.py \
    --out-dir submissions/vlm_ing_match
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from pathlib import Path

import numpy as np
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("ingmatch")


def extract_candidate_ingredient(caption: str) -> str:
    """From 'A plate of food containing X' → X (lowercased)."""
    m = re.match(r"A plate of food containing (.+?)$", caption.strip(), re.IGNORECASE)
    return (m.group(1) if m else caption).strip().lower()


def normalize_token(s: str) -> str:
    """Simple normalization: lowercase, strip, collapse spaces."""
    return re.sub(r"\s+", " ", s.strip().lower())


def simple_lemma(s: str) -> set:
    """Return a set of normalized forms: original + singular + plural variants.
    Covers ~90% of food-term morphology without NLTK."""
    s = normalize_token(s)
    variants = {s}
    words = s.split()
    if not words:
        return variants
    # For each word, try singular/plural variations
    def word_variants(w):
        v = {w}
        # Simple plural/singular
        if w.endswith("ies") and len(w) > 3:
            v.add(w[:-3] + "y")
        elif w.endswith("es") and len(w) > 2:
            v.add(w[:-2])
            v.add(w[:-1])
        elif w.endswith("s") and len(w) > 1 and not w.endswith("ss"):
            v.add(w[:-1])
        else:
            v.add(w + "s")
            if w.endswith("y"):
                v.add(w[:-1] + "ies")
        return v

    last_variants = word_variants(words[-1])
    for lv in last_variants:
        variants.add(" ".join(words[:-1] + [lv]))
    return variants


_GENERIC_VLM_TOKENS = {
    "sauce", "food", "dish", "oil", "salt", "pepper", "water", "seasoning",
    "garnish", "spice", "spices", "dressing", "cream", "juice", "broth",
    "stock", "herbs", "herb", "flavor", "condiment", "syrup", "dip",
}


def score_pair_exact(vlm_ing: str, cand_ing: str) -> float:
    """Returns 1.0 if exact, 0.8 if substring (non-generic), 0.7 lemma, etc."""
    v = normalize_token(vlm_ing)
    c = normalize_token(cand_ing)
    if v == c:
        return 1.0
    # Don't let generic VLM tokens ('sauce') substring-match everything
    if v in _GENERIC_VLM_TOKENS:
        return 0.0
    # Substring match (handles 'tofu' in 'firm tofu' and 'green onions' in 'onions')
    if c in v or v in c:
        return 0.8
    # Lemma/morphology match
    v_lemmas = simple_lemma(v)
    c_lemmas = simple_lemma(c)
    if v_lemmas & c_lemmas:
        return 0.7
    # Token-set overlap
    v_toks = set(v.split()) - {"sauce", "the", "a", "an", "and"}
    c_toks = set(c.split()) - {"sauce", "the", "a", "an", "and"}
    if v_toks and c_toks and (v_toks & c_toks):
        overlap = len(v_toks & c_toks) / max(len(v_toks), len(c_toks))
        return 0.4 * overlap
    return 0.0


def build_ing_match_sim(vlm_records: dict, files: list, cand_ingredients: list,
                        use_bge: bool = True, bge_weight: float = 0.3) -> np.ndarray:
    """Return (N_images, N_candidates) sim matrix."""
    N, C = len(files), len(cand_ingredients)
    sim = np.zeros((N, C), dtype=np.float32)

    # Exact/lemma/substring pass
    log.info("Phase 1: exact/lemma/substring matching...")
    stats = {"exact": 0, "substring": 0, "lemma": 0, "partial": 0, "none": 0, "total_pairs": 0}
    for i, fn in enumerate(tqdm(files, desc="exact")):
        rec = vlm_records.get(fn, {})
        vlm_ings = rec.get("ingredients", [])
        if not isinstance(vlm_ings, list):
            vlm_ings = []
        vlm_ings = [str(x).strip() for x in vlm_ings if str(x).strip()]
        if not vlm_ings:
            continue
        for c, cand in enumerate(cand_ingredients):
            best = 0.0
            for vi in vlm_ings:
                s = score_pair_exact(vi, cand)
                if s > best:
                    best = s
                if best >= 1.0:
                    break
            sim[i, c] = best
            stats["total_pairs"] += 1
            if best >= 1.0:
                stats["exact"] += 1
            elif best >= 0.8:
                stats["substring"] += 1
            elif best >= 0.7:
                stats["lemma"] += 1
            elif best > 0:
                stats["partial"] += 1
            else:
                stats["none"] += 1

    log.info(f"  exact: {stats['exact']}  substring: {stats['substring']}  "
             f"lemma: {stats['lemma']}  partial: {stats['partial']}  "
             f"no-match: {stats['none']} of {stats['total_pairs']}")

    if use_bge:
        log.info("Phase 2: BGE semantic fallback for no-match pairs...")
        try:
            from transformers import AutoTokenizer, AutoModel
            import torch, torch.nn.functional as F
            tok = AutoTokenizer.from_pretrained("BAAI/bge-large-en-v1.5")
            model = AutoModel.from_pretrained("BAAI/bge-large-en-v1.5", dtype=torch.bfloat16).to("cuda").eval()

            @torch.no_grad()
            def encode(texts, bs=128):
                embs = []
                for s in range(0, len(texts), bs):
                    chunk = texts[s:s+bs]
                    inp = tok(chunk, padding=True, truncation=True, max_length=64, return_tensors="pt").to("cuda")
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        out = model(**inp)
                        pooled = out.last_hidden_state[:, 0]
                        pooled = F.normalize(pooled.float(), dim=-1)
                    embs.append(pooled.cpu().numpy())
                return np.concatenate(embs, axis=0)

            # Encode ALL unique VLM ingredients once
            all_vlm = set()
            for fn in files:
                for ing in vlm_records.get(fn, {}).get("ingredients", []) or []:
                    s = normalize_token(str(ing))
                    if s:
                        all_vlm.add(s)
            all_vlm = sorted(all_vlm)
            log.info(f"  encoding {len(all_vlm)} unique VLM ingredients + {C} candidates")
            vlm_emb = encode(all_vlm)
            cand_emb = encode(cand_ingredients)
            vlm_idx = {v: i for i, v in enumerate(all_vlm)}

            # For each image, for each candidate where exact failed, compute max BGE sim
            log.info("  computing BGE fallback scores...")
            upgraded = 0
            for i, fn in enumerate(tqdm(files, desc="bge")):
                rec = vlm_records.get(fn, {})
                vlm_ings = [normalize_token(str(x)) for x in (rec.get("ingredients") or []) if str(x).strip()]
                vlm_idx_list = [vlm_idx[v] for v in vlm_ings if v in vlm_idx]
                if not vlm_idx_list:
                    continue
                # Max cosine across all VLM ingredients for this image
                img_vlm_emb = vlm_emb[vlm_idx_list]  # (n_v, d)
                bge_sim_row = (img_vlm_emb @ cand_emb.T).max(axis=0)  # (C,)
                # Only boost cells that had low exact score
                mask = sim[i] < 0.7
                # Add BGE score weighted, clipped to [0, 1]
                new_vals = sim[i].copy()
                new_vals[mask] = np.maximum(sim[i, mask], bge_weight * bge_sim_row[mask])
                upgraded += int((new_vals > sim[i]).sum())
                sim[i] = new_vals
            log.info(f"  upgraded {upgraded} cells with BGE fallback")
        except Exception as e:
            log.warning(f"BGE fallback failed: {e}")

    return sim


def read_jsonl(path: Path) -> dict:
    recs = {}
    with open(path) as f:
        for line in f:
            try:
                r = json.loads(line)
                recs[r["filename"]] = r
            except Exception:
                continue
    return recs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--captions-dir", default="submissions/vlm_captions")
    p.add_argument("--test-base", default="data/kaggle_test/dishcovery_26/Baseline")
    p.add_argument("--out-dir", default="submissions/vlm_ing_match_bge")
    p.add_argument("--no-bge", action="store_true", help="Skip BGE semantic fallback")
    p.add_argument("--bge-weight", type=float, default=0.3, help="Weight on BGE fallback (0..1)")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t1_dir = Path(args.test_base) / "Test1"
    with open(t1_dir / "images.txt") as f:
        files = [l.strip() for l in f if l.strip()]
    with open(t1_dir / "captions.txt") as f:
        candidates = [l.strip() for l in f if l.strip()]
    cand_ingredients = [extract_candidate_ingredient(c) for c in candidates]

    vlm_recs = read_jsonl(Path(args.captions_dir) / "test1.jsonl")
    log.info(f"Test1: {len(files)} images, {len(candidates)} candidates, "
             f"{len(vlm_recs)} VLM captions")

    sim = build_ing_match_sim(vlm_recs, files, cand_ingredients,
                              use_bge=not args.no_bge, bge_weight=args.bge_weight)

    out_sim = out_dir / "test1_sim.npy"
    np.save(out_sim, sim)
    log.info(f"Saved {out_sim} shape={sim.shape} mean={sim.mean():.4f} std={sim.std():.4f}")

    # Distribution of top-1 matches
    from collections import Counter
    top1 = sim.argmax(axis=1)
    c = Counter(top1.tolist())
    log.info(f"Top-1 coverage: {len(c)}/{len(candidates)} unique candidates")
    log.info(f"  top-10 most predicted:")
    for idx, cnt in c.most_common(10):
        log.info(f"    {cnt}x: {candidates[idx][:60]}")


if __name__ == "__main__":
    main()
