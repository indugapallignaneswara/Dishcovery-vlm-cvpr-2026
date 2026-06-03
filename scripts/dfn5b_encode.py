"""Encode Test1 + Test2 with DFN5B-CLIP-ViT-H-14-378.

DFN5B is trained on Apple's 5B data-filtered dataset - food-rich (recipe blogs
survive DFN filtering). Its training data differs from SigLIP2, OpenCLIP-bigG,
and LLM2CLIP, making it a strong orthogonal addition to our ensemble.

Outputs (for drop-in use in ensemble_submit.py):
  submissions/dfn5b_embeddings/test1_sim.npy  (6756, 399)
  submissions/dfn5b_embeddings/test2_sim.npy  (2892, 4650)
  submissions/dfn5b_embeddings/test{1,2}_img.npy - image embeddings
  submissions/dfn5b_embeddings/test{1,2}_txt.npy - text embeddings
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
log = logging.getLogger("dfn5b")


def load_model(model_path: str, device: str = "cuda"):
    import open_clip

    log.info(f"Loading DFN5B from {model_path}")
    # Load from local checkpoint - use 'dfn5b' config name
    model, _, preprocess = open_clip.create_model_and_transforms(
        model_name="ViT-H-14-378-quickgelu",
        pretrained=f"{model_path}/open_clip_pytorch_model.bin",
        device=device,
    )
    model = model.to(device).eval()
    # Use fp16 for speed on 3090
    model = model.half()
    tokenizer = open_clip.get_tokenizer("ViT-H-14-378-quickgelu")
    log.info(f"Loaded. VRAM={torch.cuda.memory_allocated()/1024**3:.2f} GB")
    return model, preprocess, tokenizer


@torch.no_grad()
def encode_images(model, preprocess, paths, batch_size=32, device="cuda"):
    embs = []
    for i in tqdm(range(0, len(paths), batch_size), desc="images", ncols=80):
        chunk_paths = paths[i: i + batch_size]
        imgs = []
        for p in chunk_paths:
            try:
                img = Image.open(p).convert("RGB")
            except Exception as e:
                log.warning(f"load fail {p}: {e}")
                img = Image.new("RGB", (378, 378), (128, 128, 128))
            imgs.append(preprocess(img))
        px = torch.stack(imgs).to(device).half()
        feat = model.encode_image(px)
        feat = F.normalize(feat.float(), dim=-1)
        embs.append(feat.cpu().numpy())
    return np.concatenate(embs, axis=0)


@torch.no_grad()
def encode_texts(model, tokenizer, texts, batch_size=256, device="cuda"):
    embs = []
    for i in tqdm(range(0, len(texts), batch_size), desc="texts", ncols=80):
        chunk = texts[i: i + batch_size]
        toks = tokenizer(chunk).to(device)
        feat = model.encode_text(toks)
        feat = F.normalize(feat.float(), dim=-1)
        embs.append(feat.cpu().numpy())
    return np.concatenate(embs, axis=0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-path", default="data/models/dfn5b_clip_H14_378")
    p.add_argument("--test-base", default="data/kaggle_test/dishcovery_26/Baseline")
    p.add_argument("--out-dir", default="submissions/dfn5b_embeddings")
    p.add_argument("--splits", nargs="+", default=["Test1", "Test2"])
    p.add_argument("--img-bs", type=int, default=32)
    p.add_argument("--txt-bs", type=int, default=256)
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model, preprocess, tokenizer = load_model(args.model_path)

    for name in args.splits:
        split_dir = Path(args.test_base) / name
        with open(split_dir / "images.txt") as f:
            files = [l.strip() for l in f if l.strip()]
        paths = [split_dir / "imgs" / fn for fn in files]

        if name == "Test1":
            with open(split_dir / "captions.txt") as f:
                caps = [l.strip() for l in f if l.strip()]
        else:
            with open(split_dir / "captions.json") as f:
                caps = json.load(f)

        log.info(f"[{name}] {len(files)} imgs x {len(caps)} captions")

        t0 = time.time()
        img_emb = encode_images(model, preprocess, paths, batch_size=args.img_bs)
        log.info(f"  images in {time.time()-t0:.0f}s: {img_emb.shape}")

        t0 = time.time()
        txt_emb = encode_texts(model, tokenizer, caps, batch_size=args.txt_bs)
        log.info(f"  texts in {time.time()-t0:.0f}s: {txt_emb.shape}")

        sim = img_emb @ txt_emb.T
        log.info(f"  sim: shape={sim.shape} mean={sim.mean():.4f} std={sim.std():.4f}")

        split_name = name.lower()
        np.save(out_dir / f"{split_name}_sim.npy", sim.astype(np.float32))
        np.save(out_dir / f"{split_name}_img.npy", img_emb.astype(np.float32))
        np.save(out_dir / f"{split_name}_txt.npy", txt_emb.astype(np.float32))
        log.info(f"  saved {out_dir}/{split_name}_*.npy")

    log.info("Done.")


if __name__ == "__main__":
    main()
