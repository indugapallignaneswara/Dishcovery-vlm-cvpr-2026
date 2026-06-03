"""F4-ITS bidirectional query fusion (per arxiv:2508.17037).

For each T2 image i:
  fused_query = w_img * image_emb + w_text * caption_text_emb
where caption is Qwen-generated description of image.

Then compute fused_query @ caption_pool_emb.T -> new (2892, 4650) sim matrix.

This is GENUINELY DIFFERENT from our existing pipeline:
  - oai/llm2clip text-text sims: caption_emb_image @ caption_emb_pool (text-text)
  - F4-ITS bidirectional: (image_emb + α*caption_emb) @ caption_pool_emb (mixed query)

Per F4-ITS paper: w_img=0.7, w_text=0.3 yields ~+10% R@1 on dense caption retrieval.

Strict GPU 0 only.
"""
from __future__ import annotations


import argparse
import json
import logging
import re
import time
from pathlib import Path

import numpy as np
import torch

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("f4its")


def l2_normalize(x: np.ndarray, axis: int = -1, eps: float = 1e-8) -> np.ndarray:
    n = np.linalg.norm(x, axis=axis, keepdims=True) + eps
    return x / n


def encode_with_dfn5b(texts: list[str], device: str = "cuda") -> np.ndarray:
    import open_clip
    log.info("Loading DFN5B-CLIP...")
    model, _, _ = open_clip.create_model_and_transforms(
        "ViT-H-14-378-quickgelu",
        pretrained="data/models/dfn5b_clip_H14_378/open_clip_pytorch_model.bin",
        device=device,
    )
    model = model.to(device).eval().half()
    tok = open_clip.get_tokenizer("ViT-H-14-378-quickgelu")
    embs = []
    bs = 32
    for i in range(0, len(texts), bs):
        batch = texts[i:i+bs]
        toks = tok(batch).to(device)
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16):
            e = model.encode_text(toks)
        embs.append(e.float().cpu().numpy())
        if (i // bs) % 20 == 0:
            log.info(f"  dfn5b text {i}/{len(texts)}")
    del model
    torch.cuda.empty_cache()
    return np.concatenate(embs, axis=0).astype(np.float32)


def encode_with_siglip2(texts: list[str], device: str = "cuda") -> np.ndarray:
    from transformers import AutoModel, AutoTokenizer
    log.info("Loading SigLIP2-SO400M-384...")
    model_path = "data/models/siglip2_so400m_384"
    # Need actual weights - check if cached
    import os
    if not os.path.exists(f"{model_path}/model.safetensors") and not os.path.exists(f"{model_path}/pytorch_model.bin"):
        log.warning(f"SigLIP2 weights not in {model_path} - downloading from HF (~3GB)")
        from huggingface_hub import snapshot_download
        snapshot_download(repo_id="google/siglip2-so400m-patch14-384", local_dir=model_path)
    model = AutoModel.from_pretrained(model_path, torch_dtype=torch.float16).to(device).eval()
    tok = AutoTokenizer.from_pretrained(model_path)
    embs = []
    bs = 16
    for i in range(0, len(texts), bs):
        batch = texts[i:i+bs]
        inp = tok(batch, return_tensors="pt", padding="max_length", truncation=True, max_length=64).to(device)
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16):
            e = model.get_text_features(**inp)
        embs.append(e.float().cpu().numpy())
        if (i // bs) % 30 == 0:
            log.info(f"  siglip2 text {i}/{len(texts)}")
    del model
    torch.cuda.empty_cache()
    return np.concatenate(embs, axis=0).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder",       default="dfn5b", choices=["dfn5b", "siglip2"])
    ap.add_argument("--qwen-captions", default="submissions/qwen_t2_generated_captions.json")
    ap.add_argument("--images-txt",    default="data/kaggle_test/dishcovery_26/Baseline/Test2/images.txt")
    ap.add_argument("--img-emb",       required=True, help="Cached test2_img.npy for this encoder")
    ap.add_argument("--pool-txt-emb",  required=True, help="Cached test2_txt.npy for this encoder (4650 captions)")
    ap.add_argument("--w-img",         type=float, default=0.7, help="image weight (per F4-ITS paper)")
    ap.add_argument("--w-text",        type=float, default=0.3, help="caption text weight (per F4-ITS paper)")
    ap.add_argument("--output-sim",    required=True)
    ap.add_argument("--output-cap-emb", required=True)
    args = ap.parse_args()

    log.info(f"=== F4-ITS bidirectional fusion: encoder={args.encoder} ===")

    # 1. Load Qwen captions per image, in image order
    qwen = json.load(open(args.qwen_captions))
    with open(args.images_txt) as f:
        files = [l.strip() for l in f if l.strip()]
    captions = [qwen.get(fn, "") for fn in files]
    log.info(f"Loaded {len(captions)} Qwen image captions")
    log.info(f"  empty: {sum(1 for c in captions if not c)}")

    # 2. Load cached embeddings
    img_emb = np.load(args.img_emb).astype(np.float32)
    img_emb_n = l2_normalize(img_emb, axis=-1)
    log.info(f"Image embs: {img_emb_n.shape}")

    pool_txt_emb = np.load(args.pool_txt_emb).astype(np.float32)
    pool_txt_emb_n = l2_normalize(pool_txt_emb, axis=-1)
    log.info(f"Pool text embs: {pool_txt_emb_n.shape}")

    assert img_emb_n.shape[0] == len(captions), f"img/captions mismatch"

    # 3. Encode Qwen captions per image
    t0 = time.time()
    if args.encoder == "dfn5b":
        cap_emb = encode_with_dfn5b(captions)
    elif args.encoder == "siglip2":
        cap_emb = encode_with_siglip2(captions)
    else:
        raise ValueError(args.encoder)
    cap_emb_n = l2_normalize(cap_emb, axis=-1)
    log.info(f"Encoded {len(captions)} captions in {time.time()-t0:.0f}s, shape={cap_emb_n.shape}")
    np.save(args.output_cap_emb, cap_emb_n)

    # 4. Bidirectional query fusion
    fused_q = args.w_img * img_emb_n + args.w_text * cap_emb_n  # (N, D)
    fused_q_n = l2_normalize(fused_q, axis=-1)

    # 5. Compute new sim
    sim = (fused_q_n @ pool_txt_emb_n.T).astype(np.float32)
    log.info(f"Fused sim: {sim.shape} mean={sim.mean():+.4f} std={sim.std():.4f}")
    log.info(f"  unique top-1: {len(set(sim.argmax(1).tolist()))}/{sim.shape[0]}")

    # 6. Compare to pure-image (no fusion) sim
    pure_sim = (img_emb_n @ pool_txt_emb_n.T).astype(np.float32)
    pure_top1 = pure_sim.argmax(1)
    fused_top1 = sim.argmax(1)
    n_diff = (pure_top1 != fused_top1).sum()
    log.info(f"  vs pure image sim top-1: {n_diff}/{sim.shape[0]} different ({n_diff/sim.shape[0]*100:.1f}%)")

    np.save(args.output_sim, sim)
    log.info(f"Saved sim -> {args.output_sim}")
    log.info(f"Saved cap_emb -> {args.output_cap_emb}")


if __name__ == "__main__":
    main()
