"""Encode Test2 images + captions with jina-embeddings-v4 (Qwen2.5-VL-3B backbone).

MLLM-backbone embedder — research says this is the highest-leverage primitive.
Use task="retrieval" adapter, single-vector mode.

Output: submissions/jina_v4_t2_sim.npy (2892, 4650) cosine sim.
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

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("jv4")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-path", default="data/models/jina_embeddings_v4")
    p.add_argument("--test-base", default="data/kaggle_test/dishcovery_26/Baseline")
    p.add_argument("--split", default="Test2")
    p.add_argument("--output-sim", default="submissions/jina_v4_t2_sim.npy")
    p.add_argument("--output-img", default="submissions/jina_v4_t2_img.npy")
    p.add_argument("--output-txt", default="submissions/jina_v4_t2_txt.npy")
    p.add_argument("--img-batch", type=int, default=8)
    p.add_argument("--txt-batch", type=int, default=32)
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args()

    from transformers import AutoModel

    log.info(f"Loading jina-embeddings-v4 from {args.model_path}")
    model = AutoModel.from_pretrained(
        args.model_path,
        trust_remote_code=True,
        torch_dtype=torch.float16,
    ).to("cuda").eval()
    log.info(f"Loaded. VRAM={torch.cuda.memory_allocated()/1024**3:.2f} GB")

    split_dir = Path(args.test_base) / args.split
    with open(split_dir / "images.txt") as f:
        files = [l.strip() for l in f if l.strip()]
    if args.split == "Test1":
        with open(split_dir / "captions.txt") as f:
            caps = [l.strip() for l in f if l.strip()]
    else:
        with open(split_dir / "captions.json") as f:
            caps = json.load(f)
    if args.limit:
        files = files[:args.limit]
    N, C = len(files), len(caps)
    log.info(f"[{args.split}] {N} images x {C} captions")

    # Encode images
    img_paths = [str(split_dir / "imgs" / fn) for fn in files]
    log.info("Encoding images...")
    t0 = time.time()
    img_embs_list = model.encode_image(
        images=img_paths,
        task="retrieval",
        batch_size=args.img_batch,
    )
    # jina-v4 returns list of tensors/arrays — stack them
    if isinstance(img_embs_list, list):
        img_emb = np.stack([
            (x.float().cpu().numpy() if torch.is_tensor(x) else np.asarray(x))
            for x in img_embs_list
        ])
    else:
        img_emb = img_embs_list.float().cpu().numpy() if torch.is_tensor(img_embs_list) else np.asarray(img_embs_list)
    img_emb = img_emb / (np.linalg.norm(img_emb, axis=1, keepdims=True) + 1e-8)
    log.info(f"  img_emb: {img_emb.shape} in {time.time()-t0:.0f}s")

    # Encode captions
    log.info("Encoding captions...")
    t0 = time.time()
    txt_embs_list = model.encode_text(
        texts=caps,
        task="retrieval",
        prompt_name="passage",
        batch_size=args.txt_batch,
    )
    if isinstance(txt_embs_list, list):
        txt_emb = np.stack([
            (x.float().cpu().numpy() if torch.is_tensor(x) else np.asarray(x))
            for x in txt_embs_list
        ])
    else:
        txt_emb = txt_embs_list.float().cpu().numpy() if torch.is_tensor(txt_embs_list) else np.asarray(txt_embs_list)
    txt_emb = txt_emb / (np.linalg.norm(txt_emb, axis=1, keepdims=True) + 1e-8)
    log.info(f"  txt_emb: {txt_emb.shape} in {time.time()-t0:.0f}s")

    sim = img_emb @ txt_emb.T
    log.info(f"Sim: {sim.shape} mean={sim.mean():.4f} std={sim.std():.4f}")
    log.info(f"Unique top-1: {len(set(sim.argmax(1).tolist()))}/{C}")

    for arr, path in [(sim, args.output_sim), (img_emb, args.output_img), (txt_emb, args.output_txt)]:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.save(path, arr.astype(np.float32))
        log.info(f"Saved → {path}")


if __name__ == "__main__":
    main()
