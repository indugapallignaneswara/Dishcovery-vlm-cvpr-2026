"""Qwen3-VL-Embedding-8B as 7th encoder.

Per Endgame Intel doc Section 5: highest-EV cross-axis primitive
(+0.015-0.030 expected, P=0.75, Apache 2.0 license).

Encodes:
  - Test1 images + 399 ingredient captions
  - Test2 images + 4650 dense captions

Uses sentence-transformers wrapper for compatibility with the Qwen3-VL-Embedding
checkpoint (similar to Qwen3-VL-Reranker integration).
"""
from __future__ import annotations


import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
import torch

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("q3vle")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default="data/models/Qwen_Qwen3-VL-Embedding-8B")
    ap.add_argument("--test-base",  default="data/kaggle_test/dishcovery_26/Baseline")
    ap.add_argument("--split",      default="Test2", choices=["Test1", "Test2"])
    ap.add_argument("--output-img", required=True)
    ap.add_argument("--output-txt", required=True)
    ap.add_argument("--output-sim", required=True)
    ap.add_argument("--img-batch",  type=int, default=8)
    ap.add_argument("--txt-batch",  type=int, default=32)
    args = ap.parse_args()

    log.info(f"Loading {args.model_path} via SentenceTransformers")
    from sentence_transformers import SentenceTransformer
    t0 = time.time()
    model = SentenceTransformer(args.model_path, model_kwargs={"torch_dtype": torch.float16},
                                device="cuda:0", trust_remote_code=True)
    log.info(f"Loaded in {time.time()-t0:.0f}s. VRAM={torch.cuda.memory_allocated(0)/1024**3:.2f}GB")

    split_dir = Path(args.test_base) / args.split
    with open(split_dir / "images.txt") as f:
        files = [l.strip() for l in f if l.strip()]
    if args.split == "Test1":
        with open(split_dir / "captions.txt") as f:
            caps = [l.strip() for l in f if l.strip()]
    else:
        with open(split_dir / "captions.json") as f:
            caps = json.load(f)
    log.info(f"[{args.split}] {len(files)} imgs x {len(caps)} caps")

    img_paths = [str(split_dir / "imgs" / fn) for fn in files]

    # Encode images
    log.info("Encoding images...")
    t0 = time.time()
    img_embs = model.encode([{"image": p} for p in img_paths],
                             batch_size=args.img_batch, show_progress_bar=True,
                             convert_to_numpy=True)
    log.info(f"Image embs: {img_embs.shape} in {time.time()-t0:.0f}s")

    # Encode captions
    log.info("Encoding captions...")
    t0 = time.time()
    txt_embs = model.encode(caps, batch_size=args.txt_batch,
                            show_progress_bar=True, convert_to_numpy=True)
    log.info(f"Text embs: {txt_embs.shape} in {time.time()-t0:.0f}s")

    # L2-normalize
    def l2n(x, eps=1e-8):
        return x / (np.linalg.norm(x, axis=-1, keepdims=True) + eps)
    img_embs_n = l2n(img_embs)
    txt_embs_n = l2n(txt_embs)
    sim = img_embs_n @ txt_embs_n.T
    log.info(f"Sim: {sim.shape} mean={sim.mean():+.4f} std={sim.std():.4f}")
    log.info(f"  unique top-1: {len(set(sim.argmax(1).tolist()))}/{sim.shape[0]}")

    Path(args.output_img).parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output_img, img_embs_n.astype(np.float32))
    np.save(args.output_txt, txt_embs_n.astype(np.float32))
    np.save(args.output_sim, sim.astype(np.float32))
    log.info(f"Saved -> {args.output_sim}")


if __name__ == "__main__":
    main()
