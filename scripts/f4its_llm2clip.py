"""F4-ITS bidirectional fusion using LLM2CLIP text encoder (parallel to DFN5B variant).

Encode 2892 Qwen image captions with LLM2Vec(Llama-3-8B, 4-bit), fuse with
cached LLM2CLIP image embeddings: query = 0.7*image + 0.3*caption_text.
Compute new T2 sim against cached pool text embeddings.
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
log = logging.getLogger("f4llm")


def l2_normalize(x: np.ndarray, axis: int = -1, eps: float = 1e-8) -> np.ndarray:
    n = np.linalg.norm(x, axis=axis, keepdims=True) + eps
    return x / n


def encode_with_llm2clip(texts: list[str], llm_path: str,
                         vision_path: str = "data/models/llm2clip_oa_L14_336",
                         device: str = "cuda") -> np.ndarray:
    """Encode texts via Llama-3-8B-cc -> CLIP projection (1280-d aligned space)."""
    from transformers import AutoModel, AutoConfig, AutoTokenizer, BitsAndBytesConfig
    from llm2vec import LLM2Vec
    import torch.nn.functional as F

    log.info(f"Loading LLM2Vec 4-bit from {llm_path}")
    cfg = AutoConfig.from_pretrained(llm_path, trust_remote_code=True)
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
    )
    llm = AutoModel.from_pretrained(
        llm_path, quantization_config=bnb, config=cfg,
        trust_remote_code=True, device_map="auto",
    )
    tok = AutoTokenizer.from_pretrained(llm_path)
    tok.padding_side = "left"
    llm.config._name_or_path = "meta-llama/Meta-Llama-3-8B-Instruct"
    l2v = LLM2Vec(llm, tok, pooling_mode="mean", max_length=256)

    log.info(f"Loading vision tower (with CLIP projection) from {vision_path}")
    vision = AutoModel.from_pretrained(
        vision_path, torch_dtype=torch.bfloat16, trust_remote_code=True
    ).to(device).eval()
    log.info(f"VRAM after both: {torch.cuda.memory_allocated()/1024**3:.2f}GB")

    embs = []
    bs = 16
    t0 = time.time()
    for i in range(0, len(texts), bs):
        batch = texts[i:i+bs]
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            txt_feats = l2v.encode(batch, convert_to_tensor=True).to(device)  # (B, 4096)
            proj = vision.get_text_features(txt_feats.to(torch.bfloat16))  # (B, 1280)
            proj = F.normalize(proj.float(), dim=-1)
        embs.append(proj.cpu().numpy())
        if (i // bs) % 20 == 0:
            log.info(f"  llm2clip text {i}/{len(texts)} ({time.time()-t0:.0f}s)")
    out = np.concatenate(embs, axis=0).astype(np.float32)
    log.info(f"Encoded shape={out.shape} in {time.time()-t0:.0f}s")
    del llm, l2v, vision
    torch.cuda.empty_cache()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm-path",      default="data/models/llm2clip_llama3_8b_cc")
    ap.add_argument("--qwen-captions", default="submissions/qwen_t2_generated_captions.json")
    ap.add_argument("--images-txt",    default="data/kaggle_test/dishcovery_26/Baseline/Test2/images.txt")
    ap.add_argument("--img-emb",       default="submissions/llm2clip_embeddings/test2_img.npy")
    ap.add_argument("--pool-txt-emb",  default="submissions/llm2clip_embeddings/test2_txt.npy")
    ap.add_argument("--w-img",         type=float, default=0.7)
    ap.add_argument("--w-text",        type=float, default=0.3)
    ap.add_argument("--output-sim",    required=True)
    ap.add_argument("--output-cap-emb", required=True)
    args = ap.parse_args()

    qwen = json.load(open(args.qwen_captions))
    with open(args.images_txt) as f:
        files = [l.strip() for l in f if l.strip()]
    captions = [qwen.get(fn, "") for fn in files]
    log.info(f"Loaded {len(captions)} captions, empty: {sum(1 for c in captions if not c)}")

    img_emb_n = l2_normalize(np.load(args.img_emb).astype(np.float32))
    pool_txt_emb_n = l2_normalize(np.load(args.pool_txt_emb).astype(np.float32))
    log.info(f"img: {img_emb_n.shape}, pool_txt: {pool_txt_emb_n.shape}")

    cap_emb = encode_with_llm2clip(captions, args.llm_path)
    cap_emb_n = l2_normalize(cap_emb)
    np.save(args.output_cap_emb, cap_emb_n)

    # Bidirectional query fusion
    fused_q = args.w_img * img_emb_n + args.w_text * cap_emb_n
    fused_q_n = l2_normalize(fused_q)

    sim = (fused_q_n @ pool_txt_emb_n.T).astype(np.float32)
    log.info(f"Fused sim: {sim.shape} mean={sim.mean():+.4f} std={sim.std():.4f}")
    log.info(f"  unique top-1: {len(set(sim.argmax(1).tolist()))}/{sim.shape[0]}")

    # Compare to pure-image
    pure_top1 = (img_emb_n @ pool_txt_emb_n.T).argmax(1)
    fused_top1 = sim.argmax(1)
    n_diff = (pure_top1 != fused_top1).sum()
    log.info(f"  vs pure image: {n_diff}/{sim.shape[0]} different ({n_diff/sim.shape[0]*100:.1f}%)")

    np.save(args.output_sim, sim)
    log.info(f"Saved -> {args.output_sim}")


if __name__ == "__main__":
    main()
