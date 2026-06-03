"""LLM2CLIP zero-shot inference on the test set (Test1 + Test2).

Uses a non-gated Microsoft-released LLM text encoder + a CLIP vision model
fine-tuned with LLM-as-teacher. Handles long Test2 captions (max_length=512)
that vanilla CLIP's 77-token text encoder truncates.

Run with the LLM2CLIP venv: source .venv_llm2clip/bin/activate
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("llm2clip")


class ImageDataset(Dataset):
    def __init__(self, paths, processor, image_size=336):
        self.paths = paths
        self.processor = processor
        self.image_size = image_size

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        try:
            img = Image.open(self.paths[i]).convert("RGB")
        except Exception:
            img = Image.new("RGB", (self.image_size, self.image_size), (0, 0, 0))
        return self.processor(images=img, return_tensors="pt").pixel_values[0]


def load_models(vision_path, llm_path, device="cuda", dtype=torch.bfloat16):
    from transformers import AutoConfig, AutoModel, AutoTokenizer, BitsAndBytesConfig, CLIPImageProcessor
    from llm2vec import LLM2Vec

    log.info(f"Loading vision: {vision_path}")
    processor = CLIPImageProcessor.from_pretrained("openai/clip-vit-large-patch14-336")
    vision = AutoModel.from_pretrained(
        vision_path, torch_dtype=dtype, trust_remote_code=True,
    ).to(device).eval()
    log.info(f"  vision ok, VRAM={torch.cuda.memory_allocated()/1024**3:.2f} GB")

    log.info(f"Loading LLM text encoder (4-bit NF4): {llm_path}")
    config = AutoConfig.from_pretrained(llm_path, trust_remote_code=True)
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
                             bnb_4bit_use_double_quant=True, bnb_4bit_quant_type="nf4")
    llm = AutoModel.from_pretrained(llm_path, quantization_config=bnb, config=config,
                                    trust_remote_code=True, device_map="cuda")
    tokenizer = AutoTokenizer.from_pretrained(llm_path)
    tokenizer.padding_side = "left"
    llm.config._name_or_path = "meta-llama/Meta-Llama-3-8B-Instruct"
    l2v = LLM2Vec(llm, tokenizer, pooling_mode="mean", max_length=512, doc_max_length=512)
    log.info(f"  text ok, VRAM={torch.cuda.memory_allocated()/1024**3:.2f} GB")
    return vision, processor, l2v


@torch.no_grad()
def encode_images(vision, processor, paths, batch_size=32, num_workers=4, device="cuda"):
    ds = ImageDataset(paths, processor)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False,
                        num_workers=num_workers, pin_memory=True, multiprocessing_context="spawn")
    embs = []
    for batch in tqdm(loader, desc="images"):
        px = batch.to(device, non_blocking=True, dtype=torch.bfloat16)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            feats = vision.get_image_features(px)
            feats = F.normalize(feats.float(), dim=-1)
        embs.append(feats.cpu().numpy())
    return np.concatenate(embs, axis=0)


@torch.no_grad()
def encode_texts(vision, l2v, texts, batch_size=32, device="cuda"):
    embs = []
    for i in tqdm(range(0, len(texts), batch_size), desc="texts"):
        chunk = texts[i:i + batch_size]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            # llm2vec returns text embeddings; then project via vision model
            txt_feats = l2v.encode(chunk, convert_to_tensor=True).to(device)
            proj = vision.get_text_features(txt_feats.to(torch.bfloat16))
            proj = F.normalize(proj.float(), dim=-1)
        embs.append(proj.cpu().numpy())
    return np.concatenate(embs, axis=0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--vision-path", default="data/models/llm2clip_oa_L14_336")
    p.add_argument("--llm-path", default="data/models/llm2clip_llama3_8b_cc")
    p.add_argument("--test-base", default="data/kaggle_test/dishcovery_26/Baseline")
    p.add_argument("--out-dir", default="submissions/llm2clip_embeddings")
    p.add_argument("--splits", nargs="+", default=["Test1", "Test2"])
    p.add_argument("--img-bs", type=int, default=32)
    p.add_argument("--txt-bs", type=int, default=32)
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    vision, processor, l2v = load_models(args.vision_path, args.llm_path)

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
        log.info(f"[{name}] {len(files)} imgs, {len(caps)} caps")

        t0 = time.time()
        img_emb = encode_images(vision, processor, paths, batch_size=args.img_bs)
        log.info(f"  imgs in {time.time()-t0:.1f}s: {img_emb.shape}")
        t0 = time.time()
        txt_emb = encode_texts(vision, l2v, caps, batch_size=args.txt_bs)
        log.info(f"  txts in {time.time()-t0:.1f}s: {txt_emb.shape}")
        sim = img_emb @ txt_emb.T
        log.info(f"  sim: mean={sim.mean():.4f} std={sim.std():.4f}")

        np.save(out_dir / f"{name.lower()}_sim.npy", sim)
        np.save(out_dir / f"{name.lower()}_img.npy", img_emb)
        np.save(out_dir / f"{name.lower()}_txt.npy", txt_emb)
        log.info(f"  saved {out_dir}/{name.lower()}_*.npy")


if __name__ == "__main__":
    main()
