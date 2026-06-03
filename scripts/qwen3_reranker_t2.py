"""Qwen3-VL-Reranker-8B production T2 reranking.

For each of 2892 T2 images, score top-K candidates (default K=20 from BLIP)
with Qwen3-VL-Reranker-8B. Output: (2892, K) logit scores aligned with
existing `blip_xenc_rerank_t2_topk_cand.npy` indices.

Used as a soft-additive signal in the T2 stack, like Jina-m0 (+0.010 LB).

Strict GPU 0 only.
"""
from __future__ import annotations


import argparse
import gc
import json
import logging
import time
from pathlib import Path

import numpy as np
import torch

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("q3rprod")


def load_topk_candidates(path: str) -> np.ndarray:
    a = np.load(path).astype(np.int64)
    assert a.ndim == 2, f"expected 2D, got {a.shape}"
    return a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path",  default="data/models/Qwen_Qwen3-VL-Reranker-8B")
    ap.add_argument("--topk-cand",   default="submissions/blip_xenc_rerank_t2_topk_cand.npy")
    ap.add_argument("--captions",    default="data/kaggle_test/dishcovery_26/Baseline/Test2/captions.json")
    ap.add_argument("--images-txt",  default="data/kaggle_test/dishcovery_26/Baseline/Test2/images.txt")
    ap.add_argument("--imgs-dir",    default="data/kaggle_test/dishcovery_26/Baseline/Test2/imgs")
    ap.add_argument("--output",      default="submissions/qwen3_reranker_t2_probs.npy")
    ap.add_argument("--batch-size",  type=int, default=8)
    ap.add_argument("--prompt",      default="Retrieve text relevant to the food image.")
    args = ap.parse_args()

    log.info("Loading Qwen3-VL-Reranker-8B...")
    from sentence_transformers import CrossEncoder
    t0 = time.time()
    model = CrossEncoder(args.model_path, model_kwargs={"torch_dtype": torch.float16},
                         device="cuda:0")
    log.info(f"Loaded in {time.time()-t0:.1f}s. VRAM={torch.cuda.memory_allocated(0)/1024**3:.2f}GB")

    # Load metadata
    topk = load_topk_candidates(args.topk_cand)
    N, K = topk.shape
    with open(args.captions) as f:
        pool_caps = json.load(f)
    with open(args.images_txt) as f:
        files = [l.strip() for l in f if l.strip()]
    assert N == len(files), f"topk N={N} vs files {len(files)}"
    log.info(f"Reranking {N} images x {K} candidates each = {N*K} pairs")

    img_paths = [str(Path(args.imgs_dir) / fn) for fn in files]
    scores = np.zeros((N, K), dtype=np.float32)
    progress_path = Path(args.output).with_suffix(".progress.npz")

    # Resume support
    start_i = 0
    if progress_path.exists():
        d = np.load(progress_path)
        if d["scores"].shape == scores.shape:
            scores = d["scores"]
            start_i = int(d["last_done"])
            log.info(f"Resuming from i={start_i} ({progress_path})")

    t_start = time.time()
    for i in range(start_i, N):
        img_path = img_paths[i]
        candidate_ids = topk[i]
        candidate_caps = [pool_caps[int(c)] for c in candidate_ids]
        # Build (image, text) pairs
        pairs = [(img_path, cap) for cap in candidate_caps]
        # Predict in one batch (K=20 should fit comfortably)
        with torch.inference_mode():
            row_scores = model.predict(pairs, prompt=args.prompt, batch_size=args.batch_size,
                                        show_progress_bar=False)
        scores[i] = row_scores
        if (i + 1) % 50 == 0:
            elapsed = time.time() - t_start
            done = (i + 1) - start_i
            rate = done / elapsed
            eta = (N - i - 1) / rate / 60
            log.info(f"  {i+1}/{N} rate={rate:.2f} img/s ETA={eta:.1f}min "
                     f"VRAM={torch.cuda.memory_allocated(0)/1024**3:.1f}GB")
            # Incremental checkpoint — never lose more than ~3 min of work to a crash
            np.savez(progress_path, scores=scores, last_done=np.array([i + 1]))

    log.info(f"Reranking done in {(time.time()-t_start)/60:.1f}min")
    log.info(f"Scores: {scores.shape} mean={scores.mean():+.3f} std={scores.std():.3f}")
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, scores)
    log.info(f"Saved → {args.output}")


if __name__ == "__main__":
    main()
