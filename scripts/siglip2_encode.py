"""Zero-shot SigLIP2 submission — NO LoRA, NO training, just pretrained.

Purpose: establishes whether our LoRA training has been net-positive or net-negative.
If this scores ≥ our current best (0.40630), training was damaging the model.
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
from torchvision import transforms
from tqdm import tqdm
from transformers import AutoModel, AutoProcessor

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("zero")


class ImagePathDataset(Dataset):
    def __init__(self, paths, image_size=384):
        self.paths = paths
        # Match SigLIP processor: anisotropic resize to (384, 384), BICUBIC
        self.transform = transforms.Compose([
            transforms.Resize(
                (image_size, image_size),
                interpolation=transforms.InterpolationMode.BICUBIC,
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ])

    def __len__(self): return len(self.paths)

    def __getitem__(self, i):
        try:
            img = Image.open(self.paths[i]).convert("RGB")
        except Exception:
            img = Image.new("RGB", (384, 384), (0, 0, 0))
        return self.transform(img)


def encode_images_zs(model, paths, batch_size=128, num_workers=4):
    ds = ImagePathDataset(paths)
    loader = DataLoader(
        ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
        multiprocessing_context="spawn",
    )
    embs = []
    for batch in tqdm(loader, desc="Images"):
        pixel_values = batch.to("cuda", non_blocking=True, dtype=torch.bfloat16)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model.get_image_features(pixel_values=pixel_values)
            pooled = out.pooler_output if hasattr(out, "pooler_output") else out
            pooled = F.normalize(pooled.float(), dim=-1)
        embs.append(pooled.cpu().numpy())
    return np.concatenate(embs, axis=0)


def encode_texts_zs(model, processor, texts, batch_size=256):
    embs = []
    for i in tqdm(range(0, len(texts), batch_size), desc="Texts"):
        chunk = texts[i:i + batch_size]
        inp = processor(
            text=chunk, padding="max_length", truncation=True,
            max_length=64, return_tensors="pt",
        )
        input_ids = inp["input_ids"].to("cuda", non_blocking=True)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model.get_text_features(input_ids=input_ids)
            pooled = out.pooler_output if hasattr(out, "pooler_output") else out
            pooled = F.normalize(pooled.float(), dim=-1)
        embs.append(pooled.cpu().numpy())
    return np.concatenate(embs, axis=0)


def main():
    device = "cuda"
    test_base = Path("data/kaggle_test/dishcovery_26/Baseline")

    log.info("Loading zero-shot SigLIP2 (NO LoRA, NO training)...")
    model = AutoModel.from_pretrained(
        "google/siglip-so400m-patch14-384", dtype=torch.bfloat16
    ).to(device).eval()
    processor = AutoProcessor.from_pretrained("google/siglip-so400m-patch14-384")
    log.info(f"  logit_scale (pretrained, untrained): {model.logit_scale.item():.4f}")

    results = {}

    # ---- Test 1 (multi-label F1, 399 ingredient captions, top-5) ----
    log.info("=== Test 1 ===")
    t1_dir = test_base / "Test1"
    with open(t1_dir / "captions.txt") as f:
        t1_caps = [line.strip() for line in f if line.strip()]
    with open(t1_dir / "images.txt") as f:
        t1_files = [line.strip() for line in f if line.strip()]
    t1_paths = [t1_dir / "imgs" / fn for fn in t1_files]
    log.info(f"  {len(t1_paths)} images, {len(t1_caps)} captions")

    t0 = time.time()
    t1_img = encode_images_zs(model, t1_paths)
    log.info(f"  imgs encoded in {time.time()-t0:.1f}s: {t1_img.shape}")
    t0 = time.time()
    t1_txt = encode_texts_zs(model, processor, t1_caps)
    log.info(f"  txts encoded in {time.time()-t0:.1f}s: {t1_txt.shape}")
    t1_sim = t1_img @ t1_txt.T
    t1_top5 = np.argsort(-t1_sim, axis=1)[:, :5]
    log.info(f"  sim: mean={t1_sim.mean():.4f}, std={t1_sim.std():.4f}")
    results["test1"] = {"sim_shape": list(t1_sim.shape), "top5": t1_top5}

    # ---- Test 2 (single-label accuracy, 4650 dense captions, argmax) ----
    log.info("=== Test 2 ===")
    t2_dir = test_base / "Test2"
    with open(t2_dir / "captions.json") as f:
        t2_caps = json.load(f)
    with open(t2_dir / "images.txt") as f:
        t2_files = [line.strip() for line in f if line.strip()]
    t2_paths = [t2_dir / "imgs" / fn for fn in t2_files]
    log.info(f"  {len(t2_paths)} images, {len(t2_caps)} captions")

    t0 = time.time()
    t2_img = encode_images_zs(model, t2_paths)
    log.info(f"  imgs encoded in {time.time()-t0:.1f}s: {t2_img.shape}")
    t0 = time.time()
    t2_txt = encode_texts_zs(model, processor, t2_caps)
    log.info(f"  txts encoded in {time.time()-t0:.1f}s: {t2_txt.shape}")
    t2_sim = t2_img @ t2_txt.T
    t2_top1 = t2_sim.argmax(axis=1)
    log.info(f"  sim: mean={t2_sim.mean():.4f}, std={t2_sim.std():.4f}")

    # ---- Save embeddings for ensemble use later ----
    out_dir = Path("submissions/zero_shot_embeddings")
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "test1_sim.npy", t1_sim)
    np.save(out_dir / "test2_sim.npy", t2_sim)
    np.save(out_dir / "test1_img_embs.npy", t1_img)
    np.save(out_dir / "test1_txt_embs.npy", t1_txt)
    np.save(out_dir / "test2_img_embs.npy", t2_img)
    np.save(out_dir / "test2_txt_embs.npy", t2_txt)
    # Aliased filenames so downstream multi-template / TTA scripts can find
    # the image embeddings under the convention used by the other encoder
    # scripts (test*_img.npy / test*_txt.npy).
    np.save(out_dir / "test1_img.npy", t1_img.astype(np.float32))
    np.save(out_dir / "test1_txt.npy", t1_txt.astype(np.float32))
    np.save(out_dir / "test2_img.npy", t2_img.astype(np.float32))
    np.save(out_dir / "test2_txt.npy", t2_txt.astype(np.float32))
    log.info(f"Saved embeddings to {out_dir}")

    # ---- Write submission CSV ----
    ts = time.strftime("%Y%m%d_%H%M%S")
    out_csv = Path(f"submissions/zero_shot_{ts}.csv")
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["row_id", "Usage", "class_ids", "Task"])
        for i in range(len(t1_files)):
            cols = np.sort(t1_top5[i]).tolist()
            w.writerow([i, "Public", "-".join(str(c) for c in cols), "multi"])
        for j, cls in enumerate(t2_top1):
            w.writerow([len(t1_files) + j, "Public", str(int(cls)), "single"])
    log.info(f"Saved {out_csv}")

    # ---- Sanity: prediction diversity ----
    from collections import Counter
    c1 = Counter(t1_top5.flatten().tolist())
    log.info(f"Test1 top-5 diversity: {len(c1)}/399 captions used")
    log.info(f"  top-5 most predicted:")
    for idx, cnt in c1.most_common(5):
        log.info(f"    {cnt}x ({100*cnt/len(t1_files):.1f}%): {t1_caps[idx][:80]}")

    c2 = Counter(t2_top1.tolist())
    log.info(f"Test2 argmax diversity: {len(c2)}/{len(t2_caps)} captions used")
    log.info(f"  top-5 most predicted:")
    for idx, cnt in c2.most_common(5):
        log.info(f"    {cnt}x ({100*cnt/len(t2_files):.1f}%): {t2_caps[idx][:80]}")

    log.info("")
    log.info(f"Wrote: {out_csv}")


if __name__ == "__main__":
    main()
