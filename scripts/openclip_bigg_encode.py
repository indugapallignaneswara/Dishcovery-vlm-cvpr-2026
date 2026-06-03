"""OpenCLIP ViT-bigG-14 zero-shot inference on the test set.
Different pretraining (LAION-2B) from SigLIP2 → gives ensemble diversity.
"""

from __future__ import annotations

import csv
import json
import logging
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

import open_clip

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("ocbigg")


class ImagePathDataset(Dataset):
    def __init__(self, paths, preprocess):
        self.paths = paths
        self.preprocess = preprocess

    def __len__(self): return len(self.paths)

    def __getitem__(self, i):
        try:
            img = Image.open(self.paths[i]).convert("RGB")
        except Exception:
            img = Image.new("RGB", (224, 224), (0, 0, 0))
        return self.preprocess(img)


def encode_images(model, preprocess, paths, batch_size=64, num_workers=4):
    ds = ImagePathDataset(paths, preprocess)
    loader = DataLoader(
        ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
        multiprocessing_context="spawn",
    )
    embs = []
    for batch in tqdm(loader, desc="Images"):
        pixel_values = batch.to("cuda", non_blocking=True, dtype=torch.bfloat16)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            feats = model.encode_image(pixel_values)
            feats = F.normalize(feats.float(), dim=-1)
        embs.append(feats.cpu().numpy())
    return np.concatenate(embs, axis=0)


def encode_texts(model, tokenizer, texts, batch_size=256):
    embs = []
    for i in tqdm(range(0, len(texts), batch_size), desc="Texts"):
        chunk = texts[i:i + batch_size]
        tokens = tokenizer(chunk).to("cuda")
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            feats = model.encode_text(tokens)
            feats = F.normalize(feats.float(), dim=-1)
        embs.append(feats.cpu().numpy())
    return np.concatenate(embs, axis=0)


def main():
    device = "cuda"
    test_base = Path("data/kaggle_test/dishcovery_26/Baseline")

    log.info("Loading OpenCLIP ViT-bigG-14 (LAION-2B)...")
    model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-bigG-14", pretrained="laion2b_s39b_b160k",
    )
    model = model.to(device).to(torch.bfloat16).eval()
    tokenizer = open_clip.get_tokenizer("ViT-bigG-14")
    n_params = sum(p.numel() for p in model.parameters())
    log.info(f"  Loaded, {n_params/1e6:.0f}M params, bf16")

    results = {}

    # ---- Test 1 ----
    log.info("=== Test 1 ===")
    t1_dir = test_base / "Test1"
    with open(t1_dir / "captions.txt") as f:
        t1_caps = [line.strip() for line in f if line.strip()]
    with open(t1_dir / "images.txt") as f:
        t1_files = [line.strip() for line in f if line.strip()]
    t1_paths = [t1_dir / "imgs" / fn for fn in t1_files]
    log.info(f"  {len(t1_paths)} images, {len(t1_caps)} captions")

    t0 = time.time()
    t1_img = encode_images(model, preprocess, t1_paths)
    log.info(f"  imgs encoded in {time.time()-t0:.1f}s: {t1_img.shape}")
    t0 = time.time()
    t1_txt = encode_texts(model, tokenizer, t1_caps)
    log.info(f"  txts encoded in {time.time()-t0:.1f}s: {t1_txt.shape}")
    t1_sim = t1_img @ t1_txt.T
    log.info(f"  sim: mean={t1_sim.mean():.4f}, std={t1_sim.std():.4f}")
    t1_top5 = np.argsort(-t1_sim, axis=1)[:, :5]

    # ---- Test 2 ----
    log.info("=== Test 2 ===")
    t2_dir = test_base / "Test2"
    with open(t2_dir / "captions.json") as f:
        t2_caps = json.load(f)
    with open(t2_dir / "images.txt") as f:
        t2_files = [line.strip() for line in f if line.strip()]
    t2_paths = [t2_dir / "imgs" / fn for fn in t2_files]
    log.info(f"  {len(t2_paths)} images, {len(t2_caps)} captions")

    t0 = time.time()
    t2_img = encode_images(model, preprocess, t2_paths)
    log.info(f"  imgs encoded in {time.time()-t0:.1f}s: {t2_img.shape}")
    t0 = time.time()
    t2_txt = encode_texts(model, tokenizer, t2_caps)
    log.info(f"  txts encoded in {time.time()-t0:.1f}s: {t2_txt.shape}")
    t2_sim = t2_img @ t2_txt.T
    t2_top1 = t2_sim.argmax(axis=1)
    log.info(f"  sim: mean={t2_sim.mean():.4f}, std={t2_sim.std():.4f}")

    # ---- Save ----
    out_dir = Path("submissions/openclip_bigG_embeddings")
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "test1_sim.npy", t1_sim)
    np.save(out_dir / "test2_sim.npy", t2_sim)
    np.save(out_dir / "test1_img.npy", t1_img.astype(np.float32))
    np.save(out_dir / "test1_txt.npy", t1_txt.astype(np.float32))
    np.save(out_dir / "test2_img.npy", t2_img.astype(np.float32))
    np.save(out_dir / "test2_txt.npy", t2_txt.astype(np.float32))
    log.info(f"Saved embeddings to {out_dir}")

    # ---- CSV ----
    ts = time.strftime("%Y%m%d_%H%M%S")
    out_csv = Path(f"submissions/openclip_bigG_{ts}.csv")
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["row_id", "Usage", "class_ids", "Task"])
        for i in range(len(t1_files)):
            cols = np.sort(t1_top5[i]).tolist()
            w.writerow([i, "Public", "-".join(str(c) for c in cols), "multi"])
        for j, cls in enumerate(t2_top1):
            w.writerow([len(t1_files) + j, "Public", str(int(cls)), "single"])
    log.info(f"Saved {out_csv}")


if __name__ == "__main__":
    main()
