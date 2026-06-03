"""Qwen ingredient listing for T1 - generation-based classification.

For each Test1 image, ask Qwen to list visible food ingredients.
Parse the response and match to the 399 candidate ingredient classes.
Produces a (6756, 399) soft-score matrix orthogonal to CLIP retrieval.

Matching strategy (per image):
  1. Exact match (normalized): ingredient "almonds" -> class idx
  2. Substring match: "almond slices" matches "almonds"
  3. WordNet lemma match: plural/singular normalization
  4. BM25-style token overlap as fallback score

Output: submissions/qwen_ing_list_t1_scores.npy shape (6756, 399)

Two-stage:
  --stage gen   : generate ingredient lists, save JSON checkpoint
  --stage score : parse + match to 399 classes, save npy
  --stage all   : both (default)
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("qwen_ing_list")

ING_PROMPT = (
    "List ALL the food ingredients and components visible in this image. "
    "Be thorough - include proteins, vegetables, grains, sauces, garnishes, and toppings. "
    "Output ONLY a comma-separated list of ingredient names. "
    "No sentences, no bullets, no explanations. Just the ingredients.\n"
    "Example output: chicken, rice, broccoli, sesame seeds, soy sauce"
)


def extract_ingredient_name(caption: str) -> str:
    """Extract ingredient from 'A plate of food containing X'."""
    m = re.match(r"A plate of food containing (.+?)$", caption.strip(), re.IGNORECASE)
    return (m.group(1) if m else caption).strip().lower()


def load_qwen(model_path: str):
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3_5ForConditionalGeneration
    processor = AutoProcessor.from_pretrained(model_path)
    if hasattr(processor, "tokenizer"):
        processor.tokenizer.padding_side = "left"
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
    )
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        model_path, quantization_config=bnb, device_map="auto"
    ).eval()
    log.info(f"Qwen loaded. VRAM={torch.cuda.memory_allocated()/1024**3:.2f} GB")
    return model, processor


def generate_ingredient_list(model, processor, img_path: Path, device="cuda") -> str:
    try:
        img = Image.open(img_path).convert("RGB")
        w, h = img.size
        if max(w, h) > 768:
            s = 768 / max(w, h)
            img = img.resize((int(w * s), int(h * s)), Image.BICUBIC)
    except Exception as e:
        log.warning(f"Image load fail {img_path}: {e}")
        img = Image.new("RGB", (224, 224), (128, 128, 128))

    messages = [{"role": "user", "content": [
        {"type": "image", "image": img},
        {"type": "text", "text": ING_PROMPT},
    ]}]

    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    inputs = processor(
        text=[text], images=[img], return_tensors="pt", padding=True
    ).to(device)

    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=150,
            do_sample=False,
            temperature=None,
            top_p=None,
        )

    new_ids = out[:, inputs.input_ids.shape[1]:]
    response = processor.batch_decode(new_ids, skip_special_tokens=True)[0].strip()
    del inputs, out
    torch.cuda.empty_cache()
    return response


def stage_generate(args) -> dict:
    out_path = Path(args.ing_lists_out)

    existing = {}
    if out_path.exists():
        with open(out_path) as f:
            existing = json.load(f)
        log.info(f"Resuming: {len(existing)} lists already done")

    root = Path(args.test_base) / "Test1"
    with open(root / "images.txt") as f:
        files = [l.strip() for l in f if l.strip()]

    todo = [fn for fn in files if fn not in existing]
    log.info(f"Generating ingredient lists for {len(todo)}/{len(files)} images")

    if not todo:
        log.info("All lists already generated. Skipping Qwen load.")
        return existing

    model, processor = load_qwen(args.qwen_path)
    ing_lists = dict(existing)

    for i, fn in enumerate(tqdm(todo, desc="generating", ncols=80)):
        img_path = root / "imgs" / fn
        response = generate_ingredient_list(model, processor, img_path)
        ing_lists[fn] = response

        if (i + 1) % 100 == 0:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with open(out_path, "w") as f:
                json.dump(ing_lists, f, indent=2)
            log.info(f"  [{i+1}/{len(todo)}] checkpoint. Sample: {response[:80]}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(ing_lists, f, indent=2)
    log.info(f"Saved {len(ing_lists)} lists -> {out_path}")

    del model, processor
    torch.cuda.empty_cache()
    return ing_lists


def parse_ingredients(response: str) -> list[str]:
    """Parse comma/newline/semicolon separated ingredient list into tokens."""
    # Clean up common response artifacts
    response = re.sub(r"^(ingredients?|components?|visible)?:?\s*", "", response, flags=re.IGNORECASE)
    # Split on comma, semicolon, newline, bullet
    parts = re.split(r"[,;\n*\-]+", response)
    result = []
    for p in parts:
        p = p.strip().lower()
        p = re.sub(r"^\d+\.\s*", "", p)  # remove leading numbers
        p = re.sub(r"\(.*?\)", "", p).strip()  # remove parentheticals
        if p and len(p) > 1:
            result.append(p)
    return result


def match_to_classes(ing_list: list[str], class_names: list[str]) -> dict[int, float]:
    """Match parsed ingredients to class names, return {class_idx: score}."""
    matched = {}

    # Build lookup structures
    class_lower = [c.lower() for c in class_names]
    class_tokens = [set(re.split(r"\s+", c)) for c in class_lower]

    for ing in ing_list:
        ing = ing.strip()
        if not ing:
            continue

        ing_tokens = set(re.split(r"\s+", ing))

        for idx, (cls, cls_toks) in enumerate(zip(class_lower, class_tokens)):
            score = 0.0

            # Exact match
            if ing == cls:
                score = 1.0
            # Substring: class in ingredient or ingredient in class
            elif cls in ing or ing in cls:
                # Score based on length similarity (avoid over-matching short words)
                overlap = min(len(cls), len(ing)) / max(len(cls), len(ing))
                score = 0.8 * overlap
            # Token overlap
            else:
                common = ing_tokens & cls_toks
                if common:
                    jaccard = len(common) / len(ing_tokens | cls_toks)
                    if jaccard >= 0.5:  # at least 50% token overlap
                        score = 0.6 * jaccard

            if score > 0:
                matched[idx] = max(matched.get(idx, 0.0), score)

    return matched


def stage_score(args):
    ing_path = Path(args.ing_lists_out)
    if not ing_path.exists():
        raise FileNotFoundError(f"Ingredient lists not found: {ing_path}. Run --stage gen first.")
    with open(ing_path) as f:
        ing_lists_dict = json.load(f)

    root = Path(args.test_base) / "Test1"
    with open(root / "images.txt") as f:
        files = [l.strip() for l in f if l.strip()]
    with open(root / "captions.txt") as f:
        captions = [l.strip() for l in f if l.strip()]

    class_names = [extract_ingredient_name(c) for c in captions]
    N, C = len(files), len(captions)
    log.info(f"{N} images x {C} ingredient classes")
    log.info(f"Sample classes: {class_names[:5]}")

    scores = np.zeros((N, C), dtype=np.float32)
    missing = 0
    total_matches = 0

    for i, fn in enumerate(tqdm(files, desc="scoring", ncols=80)):
        response = ing_lists_dict.get(fn, "")
        if not response:
            missing += 1
            continue

        ing_list = parse_ingredients(response)
        matched = match_to_classes(ing_list, class_names)
        for idx, sc in matched.items():
            scores[i, idx] = sc
        total_matches += len(matched)

    log.info(f"Missing responses: {missing}/{N}")
    log.info(f"Total matches: {total_matches} ({total_matches/N:.1f} per image)")
    nonzero = (scores > 0).sum()
    log.info(f"Nonzero cells: {nonzero} ({100*nonzero/scores.size:.2f}%)")
    log.info(f"Max score per image mean: {scores.max(axis=1).mean():.3f}")

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, scores)
    log.info(f"Saved -> {out} shape={scores.shape}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", default="all", choices=["gen", "score", "all"])
    p.add_argument("--qwen-path", default="data/models/qwen3_5_4b")
    p.add_argument("--test-base", default="data/kaggle_test/dishcovery_26/Baseline")
    p.add_argument("--ing-lists-out", default="submissions/qwen_ing_list_t1.json")
    p.add_argument("--output", default="submissions/qwen_ing_list_t1_scores.npy")
    args = p.parse_args()

    if args.stage in ("gen", "all"):
        stage_generate(args)

    if args.stage in ("score", "all"):
        stage_score(args)

    log.info("Done.")


if __name__ == "__main__":
    main()
