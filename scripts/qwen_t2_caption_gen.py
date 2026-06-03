"""Generate one descriptive caption per Test2 image with a vision-language model.

Output: submissions/qwen_t2_generated_captions.json
        {<image_filename>: <one-sentence caption>, ...}

Consumed by:
  - scripts/slot_parse_t2.py
  - scripts/f4its_bidirectional_t2.py
  - scripts/f4its_llm2clip.py

The pipeline uses Qwen3.5-4B (image-text-to-text) at
4-bit (NF4) quantisation. Default --qwen-path points to data/models/qwen3_5_4b.

The script writes the JSON checkpoint every 50 images so a long Test2 run
can be resumed if it is interrupted.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import types
from pathlib import Path

import torch
from PIL import Image
from tqdm import tqdm

# Some older torch builds shipped without `torch.compiler`; the bnb-quantised
# Qwen3.5 modelling code imports it unconditionally. Polyfill defensively.
if not hasattr(torch, "compiler"):
    _c = types.ModuleType("torch.compiler")
    _c.disable = lambda *a, **k: (lambda fn: fn)
    torch.compiler = _c
    sys.modules["torch.compiler"] = _c

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("qwen_t2_caption")


# Prompt designed to match Test2 caption style:
#   "A [adj] [plate/bowl] featuring [ingredients], [sides/presentation]."
CAPTION_PROMPT = (
    "Describe this food image in exactly one sentence. "
    "Start with 'A [adjective] [plate/bowl/dish]', then mention the main ingredients "
    "with their textures, any sides, and presentation details. "
    "Be specific and concise. Do NOT list bullet points - just one sentence.\n"
    "Example: 'A vibrant bowl of ramen featuring a soft-boiled egg, chashu pork, "
    "nori sheets, and green onions floating in a rich golden broth.'"
)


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
    log.info(f"Qwen loaded. VRAM={torch.cuda.memory_allocated() / 1024**3:.2f} GB")
    return model, processor


def generate_caption(model, processor, img_path: Path, device: str = "cuda") -> str:
    try:
        img = Image.open(img_path).convert("RGB")
        w, h = img.size
        if max(w, h) > 768:
            s = 768 / max(w, h)
            img = img.resize((int(w * s), int(h * s)), Image.BICUBIC)
    except Exception as e:
        log.warning(f"Image load failed {img_path}: {e}")
        img = Image.new("RGB", (224, 224), (128, 128, 128))

    messages = [{"role": "user", "content": [
        {"type": "image", "image": img},
        {"type": "text", "text": CAPTION_PROMPT},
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
            max_new_tokens=120,
            do_sample=False,
            temperature=None,
            top_p=None,
        )

    new_ids = out[:, inputs.input_ids.shape[1]:]
    caption = processor.batch_decode(new_ids, skip_special_tokens=True)[0].strip()
    del inputs, out
    torch.cuda.empty_cache()
    return caption


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--qwen-path", default="data/models/qwen3_5_4b")
    p.add_argument("--test-base", default="data/kaggle_test/dishcovery_26/Baseline")
    p.add_argument("--split", default="Test2")
    p.add_argument("--captions-out", default="submissions/qwen_t2_generated_captions.json")
    p.add_argument("--checkpoint-every", type=int, default=50)
    args = p.parse_args()

    out_path = Path(args.captions_out)

    existing: dict[str, str] = {}
    if out_path.exists():
        with open(out_path) as f:
            existing = json.load(f)
        log.info(f"Resuming: {len(existing)} captions already on disk")

    root = Path(args.test_base) / args.split
    with open(root / "images.txt") as f:
        files = [l.strip() for l in f if l.strip()]
    log.info(f"{args.split}: {len(files)} images total")

    todo = [fn for fn in files if fn not in existing]
    log.info(f"Generating captions for {len(todo)}/{len(files)} images")

    if not todo:
        log.info("All captions already generated. Nothing to do.")
        return

    model, processor = load_qwen(args.qwen_path)

    captions = dict(existing)
    for i, fn in enumerate(tqdm(todo, desc="captioning", ncols=80)):
        img_path = root / "imgs" / fn
        captions[fn] = generate_caption(model, processor, img_path)

        if (i + 1) % args.checkpoint_every == 0:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with open(out_path, "w") as f:
                json.dump(captions, f, indent=2)
            log.info(f"  [{i + 1}/{len(todo)}] checkpoint saved. "
                     f"Sample: {captions[fn][:80]}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(captions, f, indent=2)
    log.info(f"Saved {len(captions)} captions -> {out_path}")


if __name__ == "__main__":
    main()
