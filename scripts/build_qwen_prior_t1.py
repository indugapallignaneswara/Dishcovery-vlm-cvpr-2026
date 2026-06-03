"""Build the (N_t1, 399) boolean prior matrix from a Qwen ingredient-list JSON.

The JSON is produced by scripts/qwen_ing_list_t1.py and maps test image filename
to a free-form ingredient string. This script parses each string against the
399 T1 vocab via word-boundary regex (with simple plural handling) and emits
a boolean (N_t1, 399) matrix to .npy.
"""
from __future__ import annotations
import argparse, json, logging, re
import numpy as np
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("qwen-prior")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qwen-list-json", required=True,
                    help="JSON dict {image_filename: ingredient_list_string}")
    ap.add_argument("--t1-images-txt",  required=True,
                    help="One image filename per line; defines row order")
    ap.add_argument("--t1-captions-txt", required=True,
                    help="399 ingredient captions, one per line")
    ap.add_argument("--output",         required=True,
                    help="Output .npy of shape (N_t1, 399), boolean as float32")
    args = ap.parse_args()

    qwen = json.load(open(args.qwen_list_json))
    with open(args.t1_images_txt) as f:
        files = [l.strip() for l in f if l.strip()]
    with open(args.t1_captions_txt) as f:
        raw_caps = [l.strip() for l in f if l.strip()]

    vocab = [re.sub(r"A plate of food containing ", "", c, flags=re.IGNORECASE).strip().lower()
             for c in raw_caps]
    log.info(f"Test1 images: {len(files)}; vocab size: {len(vocab)}")

    prior = np.zeros((len(files), len(vocab)), dtype=np.float32)
    for i, fn in enumerate(files):
        text = qwen.get(fn, "").lower()
        if not text:
            continue
        for j, v in enumerate(vocab):
            if not v:
                continue
            if re.search(r"\b" + re.escape(v) + r"s?\b", text):
                prior[i, j] = 1.0
    nz = (prior > 0).sum()
    log.info(f"Prior nonzero entries: {int(nz)}; avg ingredients per image: {prior.sum(1).mean():.2f}")

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, prior)
    log.info(f"Saved -> {args.output}")


if __name__ == "__main__":
    main()
