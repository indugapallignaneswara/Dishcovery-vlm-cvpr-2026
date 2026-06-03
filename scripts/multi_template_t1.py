"""Multi-template prompt ensembling for T1.

For each of the 399 ingredient classes, encode with N templates,
average the resulting text embeddings to get a more robust per-class
representation. Then re-compute T1 sim = image @ avg_text.

Models: SigLIP2-SO400M, OpenCLIP-bigG, DFN5B-CLIP, LLM2CLIP (all 4 we have
img embeddings for). Stage1-LoRA and BGE-ing-match skipped (custom code).

Templates (5):
  1. "A plate of food containing {X}."        ← original
  2. "A dish with {X}."
  3. "Food featuring {X}."
  4. "Close-up of {X} on a plate."
  5. "Cooked {X} prepared as a meal."

Output: per-encoder T1 sim matrix using prompt-ensembled text embeddings.
Run sequentially per encoder on GPU 0.

Strategy: for each encoder, load text encoder, encode 399x5=1995 prompts,
avg per ingredient → 399 text embeds, dot with cached test1_img embeds → sim.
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
log = logging.getLogger("mt1")


TEMPLATES = [
    "A plate of food containing {X}.",
    "A dish with {X}.",
    "Food featuring {X}.",
    "Close-up of {X} on a plate.",
    "Cooked {X} prepared as a meal.",
]


def load_t1_ingredients(path: str) -> list[str]:
    with open(path) as f:
        caps = [l.strip() for l in f if l.strip()]
    out = []
    for c in caps:
        ing = re.sub(r"A plate of food containing ", "", c, flags=re.IGNORECASE).strip()
        ing = ing.rstrip(".").strip()
        out.append(ing)
    return out


def render_prompts(ingredients: list[str], templates: list[str]) -> list[str]:
    """399 ingredients x N templates → 399*N prompts (flattened)."""
    out = []
    for ing in ingredients:
        for tmpl in templates:
            out.append(tmpl.format(X=ing))
    return out


def avg_per_ingredient(text_emb_flat: np.ndarray, n_templates: int) -> np.ndarray:
    """text_emb_flat (399*N, D) → (399, D) average."""
    n_total, D = text_emb_flat.shape
    n_ing = n_total // n_templates
    assert n_ing * n_templates == n_total, f"shape mismatch {text_emb_flat.shape} {n_templates}"
    return text_emb_flat.reshape(n_ing, n_templates, D).mean(axis=1)


def l2_normalize(x: np.ndarray, axis: int = -1, eps: float = 1e-8) -> np.ndarray:
    n = np.linalg.norm(x, axis=axis, keepdims=True) + eps
    return x / n


def encode_dfn5b(prompts: list[str]) -> np.ndarray:
    """Encode with DFN5B-CLIP."""
    import open_clip
    log.info("Loading DFN5B-CLIP...")
    model, _, _ = open_clip.create_model_and_transforms(
        'ViT-H-14-378-quickgelu', pretrained="data/models/dfn5b_clip_H14_378/open_clip_pytorch_model.bin")
    model = model.to('cuda').eval()
    tok = open_clip.get_tokenizer('ViT-H-14-378-quickgelu')
    embs = []
    bs = 64
    for i in range(0, len(prompts), bs):
        batch = prompts[i:i+bs]
        toks = tok(batch).to('cuda')
        with torch.inference_mode(), torch.amp.autocast('cuda', dtype=torch.float16):
            e = model.encode_text(toks)
        embs.append(e.float().cpu().numpy())
    return np.concatenate(embs, axis=0)


def encode_openclip_bigG(prompts: list[str]) -> np.ndarray:
    import open_clip
    log.info("Loading OpenCLIP-bigG-14...")
    model, _, _ = open_clip.create_model_and_transforms(
        'ViT-bigG-14', pretrained='laion2b_s39b_b160k')
    model = model.to('cuda').eval()
    tok = open_clip.get_tokenizer('ViT-bigG-14')
    embs = []
    bs = 64
    for i in range(0, len(prompts), bs):
        batch = prompts[i:i+bs]
        toks = tok(batch).to('cuda')
        with torch.inference_mode(), torch.amp.autocast('cuda', dtype=torch.float16):
            e = model.encode_text(toks)
        embs.append(e.float().cpu().numpy())
    return np.concatenate(embs, axis=0)


def encode_siglip2(prompts: list[str]) -> np.ndarray:
    """Encode with SigLIP2-SO400M-384."""
    from transformers import AutoModel, AutoProcessor
    log.info("Loading SigLIP2-SO400M-384...")
    model = AutoModel.from_pretrained("google/siglip2-so400m-patch14-384").to('cuda').eval()
    proc = AutoProcessor.from_pretrained("google/siglip2-so400m-patch14-384")
    embs = []
    bs = 32
    for i in range(0, len(prompts), bs):
        batch = prompts[i:i+bs]
        inp = proc(text=batch, return_tensors='pt', padding="max_length", truncation=True, max_length=64).to('cuda')
        with torch.inference_mode(), torch.amp.autocast('cuda', dtype=torch.float16):
            e = model.get_text_features(**inp)
        # Newer transformers returns BaseModelOutputWithPooling; older returns
        # a plain tensor. Handle both.
        if hasattr(e, "pooler_output"):
            e = e.pooler_output
        elif hasattr(e, "last_hidden_state"):
            e = e.last_hidden_state.mean(dim=1)
        embs.append(e.float().cpu().numpy())
    return np.concatenate(embs, axis=0)


def encode_llm2clip(prompts: list[str]) -> np.ndarray:
    """Encode with the LLM2CLIP joint text head.

    Loads the vision tower (only for its text projection) plus the 4-bit
    Llama-3-8B text encoder wrapped through LLM2Vec. Run this branch under
    the .venv_llm2clip environment because LLM2Vec pins transformers~=4.46.
    """
    import torch.nn.functional as F
    from llm2vec import LLM2Vec
    from transformers import AutoConfig, AutoModel, AutoTokenizer, BitsAndBytesConfig

    log.info("Loading LLM2CLIP vision (for text projection)...")
    vision = AutoModel.from_pretrained(
        "data/models/llm2clip_oa_L14_336",
        torch_dtype=torch.bfloat16, trust_remote_code=True,
    ).to("cuda").eval()

    log.info("Loading LLM2CLIP text encoder (4-bit NF4)...")
    llm_path = "data/models/llm2clip_llama3_8b_cc"
    config = AutoConfig.from_pretrained(llm_path, trust_remote_code=True)
    bnb = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True, bnb_4bit_quant_type="nf4",
    )
    llm = AutoModel.from_pretrained(
        llm_path, quantization_config=bnb, config=config,
        trust_remote_code=True, device_map="cuda",
    )
    tokenizer = AutoTokenizer.from_pretrained(llm_path)
    tokenizer.padding_side = "left"
    llm.config._name_or_path = "meta-llama/Meta-Llama-3-8B-Instruct"
    l2v = LLM2Vec(llm, tokenizer, pooling_mode="mean",
                  max_length=512, doc_max_length=512)

    embs = []
    bs = 32
    for i in range(0, len(prompts), bs):
        chunk = prompts[i:i + bs]
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            txt_feats = l2v.encode(chunk, convert_to_tensor=True).to("cuda")
            proj = vision.get_text_features(txt_feats.to(torch.bfloat16))
            proj = F.normalize(proj.float(), dim=-1)
        embs.append(proj.cpu().numpy())
    return np.concatenate(embs, axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", required=True,
                    choices=["dfn5b", "siglip2", "openclip_bigg", "llm2clip"])
    ap.add_argument("--t1-captions", default="data/kaggle_test/dishcovery_26/Baseline/Test1/captions.txt")
    ap.add_argument("--img-emb", required=True, help="Path to cached test1_img.npy for this encoder")
    ap.add_argument("--output-sim", required=True)
    ap.add_argument("--output-txt-emb", required=True, help="Path to save the prompt-ensembled text embs")
    args = ap.parse_args()

    ingredients = load_t1_ingredients(args.t1_captions)
    log.info(f"Loaded {len(ingredients)} ingredients")

    prompts = render_prompts(ingredients, TEMPLATES)
    log.info(f"Generated {len(prompts)} prompts ({len(ingredients)} x {len(TEMPLATES)})")

    encoders = {
        "dfn5b": encode_dfn5b,
        "siglip2": encode_siglip2,
        "openclip_bigg": encode_openclip_bigG,
        "llm2clip": encode_llm2clip,
    }
    encoder_fn = encoders[args.encoder]

    t0 = time.time()
    text_emb_flat = encoder_fn(prompts)
    log.info(f"Encoded {text_emb_flat.shape} in {time.time()-t0:.0f}s")

    text_emb_avg = avg_per_ingredient(text_emb_flat, n_templates=len(TEMPLATES))
    text_emb_avg = l2_normalize(text_emb_avg, axis=-1)
    log.info(f"Avg per ingredient: {text_emb_avg.shape}")

    img_emb = np.load(args.img_emb).astype(np.float32)
    img_emb = l2_normalize(img_emb, axis=-1)
    log.info(f"Image emb: {img_emb.shape}")

    sim = (img_emb @ text_emb_avg.T).astype(np.float32)
    log.info(f"Sim: {sim.shape} mean={sim.mean():+.4f} std={sim.std():.4f}")

    Path(args.output_sim).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output_txt_emb).parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output_sim, sim)
    np.save(args.output_txt_emb, text_emb_avg.astype(np.float32))
    log.info(f"Saved sim → {args.output_sim}")
    log.info(f"Saved txt → {args.output_txt_emb}")


if __name__ == "__main__":
    main()
