"""Cross-encoder reranker for Test2 using BLIP-ITM-large-coco.

Unlike bi-encoder retrieval (dot product of separate embeddings), BLIP-ITM jointly
attends over image and text tokens in a fused transformer, producing a binary
match score. Strictly more expressive — the architecture gap we've been missing.

For each Test2 image:
  1. Take top-K candidates from base ensemble
  2. Run BLIP-ITM on each (image, candidate) pair → match probability
  3. Fuse: final = w_base * base_sim_norm + (1-w_base) * blip_prob
  4. argmax over top-K → final_top1

Usage:
  python scripts/blip_cross_encoder_rerank.py \
    --base-sim-t2 submissions/ensemble_4way_20260416_002658_t2.npy \
    --top-k 20 --w-base 0.4 \
    --output submissions/blip_xenc_rerank_t2.npy
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm
from transformers import BlipForImageTextRetrieval, BlipProcessor

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("blipxenc")


def load_blip(path: str, device="cuda", dtype=torch.bfloat16):
    log.info(f"Loading BLIP-ITM from {path}")
    processor = BlipProcessor.from_pretrained(path)
    model = BlipForImageTextRetrieval.from_pretrained(path, torch_dtype=dtype).to(device).eval()
    log.info(f"  VRAM={torch.cuda.memory_allocated()/1024**3:.2f} GB")
    return model, processor


@torch.no_grad()
def score_pairs_batch(model, processor, images_pil, texts, device="cuda"):
    """Return (N,) array of ITM match probabilities for paired (image_i, text_i)."""
    inputs = processor(images=images_pil, text=texts, padding=True, truncation=True,
                       max_length=64, return_tensors="pt").to(device)
    # use_itm_head=True is default; outputs.itm_score is (N, 2): [no_match, match]
    outputs = model(**inputs, use_itm_head=True)
    logits = outputs.itm_score.float()  # (N, 2)
    probs = F.softmax(logits, dim=-1)[:, 1]  # P(match)
    return probs.cpu().numpy()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-path", default="data/models/blip_itm_large")
    p.add_argument("--base-sim-t2", required=True)
    p.add_argument("--captions-json", default="data/kaggle_test/dishcovery_26/Baseline/Test2/captions.json")
    p.add_argument("--images-txt", default="data/kaggle_test/dishcovery_26/Baseline/Test2/images.txt")
    p.add_argument("--images-dir", default="data/kaggle_test/dishcovery_26/Baseline/Test2/imgs")
    p.add_argument("--top-k", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=16, help="pairs per forward pass")
    p.add_argument("--w-base", type=float, default=0.4)
    p.add_argument("--output", required=True)
    p.add_argument("--save-probs", action="store_true")
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args()

    model, processor = load_blip(args.model_path)

    with open(args.captions_json) as f:
        caps = json.load(f)
    with open(args.images_txt) as f:
        files = [l.strip() for l in f if l.strip()]
    base_sim = np.load(args.base_sim_t2)
    assert base_sim.shape == (len(files), len(caps))
    log.info(f"{len(files)} imgs, {len(caps)} caps, base_sim {base_sim.shape}")

    if args.limit:
        files = files[:args.limit]
        base_sim = base_sim[:args.limit]

    # Pre-compute top-K candidates per image
    topk_cand = np.argsort(-base_sim, axis=1)[:, :args.top_k]  # (N, k)
    topk_base = np.take_along_axis(base_sim, topk_cand, axis=1)
    # Normalize base sim rows to [0, 1]
    tb_min = topk_base.min(axis=1, keepdims=True)
    tb_rng = topk_base.max(axis=1, keepdims=True) - tb_min + 1e-8
    topk_base_norm = (topk_base - tb_min) / tb_rng

    # Build all (image_idx, cand_idx) pairs
    pairs = []
    for i in range(len(files)):
        for k in range(args.top_k):
            pairs.append((i, int(topk_cand[i, k])))
    log.info(f"Total pairs: {len(pairs)}, batch={args.batch_size}")

    # Cache images as PIL with resize
    MAX_SIDE = 512
    def load_img(idx):
        try:
            img = Image.open(Path(args.images_dir) / files[idx]).convert("RGB")
            w, h = img.size
            if max(w, h) > MAX_SIDE:
                s = MAX_SIDE / max(w, h)
                img = img.resize((int(w * s), int(h * s)), Image.BICUBIC)
            return img
        except Exception:
            return Image.new("RGB", (224, 224), (0, 0, 0))

    blip_probs_flat = np.zeros(len(pairs), dtype=np.float32)
    t0 = time.time()
    pbar = tqdm(range(0, len(pairs), args.batch_size), desc="BLIP-xenc")
    for s in pbar:
        batch = pairs[s:s + args.batch_size]
        imgs = [load_img(i) for i, _ in batch]
        texts = [caps[c] for _, c in batch]
        try:
            probs = score_pairs_batch(model, processor, imgs, texts)
        except Exception as e:
            log.warning(f"batch {s} fail: {e}")
            probs = np.full(len(batch), 0.5)
        blip_probs_flat[s:s + len(batch)] = probs
        if s and s % (args.batch_size * 100) == 0:
            rate = (s + len(batch)) / max(time.time() - t0, 1)
            pbar.set_postfix(ppm=f"{rate:.1f}",
                             eta_min=f"{(len(pairs)-s)/rate/60:.1f}")

    # Reshape to (N, k)
    blip_probs = blip_probs_flat.reshape(len(files), args.top_k)
    log.info(f"BLIP prob stats: mean_top_prob={blip_probs.max(axis=1).mean():.3f}, "
             f"mean_all={blip_probs.mean():.3f}")

    # Fuse and argmax
    fused = args.w_base * topk_base_norm + (1 - args.w_base) * blip_probs
    chosen_k = fused.argmax(axis=1)
    final_top1 = topk_cand[np.arange(len(files)), chosen_k]

    base_argmax = base_sim.argmax(axis=1)
    changed = (final_top1 != base_argmax).sum()
    log.info(f"Cross-encoder changed {changed}/{len(files)} ({100*changed/len(files):.1f}%)")

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, final_top1)
    if args.save_probs:
        np.save(str(out).replace(".npy", "_probs.npy"), blip_probs)
        np.save(str(out).replace(".npy", "_topk_cand.npy"), topk_cand)
    log.info(f"Saved {out}")


if __name__ == "__main__":
    main()
