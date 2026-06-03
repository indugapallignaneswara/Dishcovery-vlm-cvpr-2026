"""Generate detailed Test2 image captions with InternVL2.5-8B-AWQ via lmdeploy.

Output: submissions/internvl_t2_captions.json
        {<image_filename>: <2-3 sentence caption>, ...}

Consumed by:
  - scripts/slot_parse_t2.py

The 8B AWQ model runs at int4 weights through the lmdeploy turbomind backend
(tp=1, cache_max_entry_count=0.5). Captions are checkpointed every 100 images
so a long run can resume after an interruption.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

from tqdm import tqdm

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("internvl_t2_caption")


CAPTION_PROMPT = (
    "Describe this food image in 2-3 detailed sentences. Include:\n"
    "1. The main dish and its key ingredients\n"
    "2. Textures, colors, and cooking method\n"
    "3. Any distinctive features (garnishes, sides, presentation)\n"
    "Write as one continuous paragraph, no bullet points."
)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-path", default="data/models/internvl2_5_8b_awq")
    p.add_argument("--test-base", default="data/kaggle_test/dishcovery_26/Baseline")
    p.add_argument("--split", default="Test2")
    p.add_argument("--output", default="submissions/internvl_t2_captions.json")
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args()

    from lmdeploy import GenerationConfig, TurbomindEngineConfig, pipeline
    from lmdeploy.vl import load_image

    log.info(f"Loading {args.model_path} via lmdeploy")
    pipe = pipeline(
        args.model_path,
        backend_config=TurbomindEngineConfig(
            model_format="awq", tp=1, cache_max_entry_count=0.5,
        ),
    )
    gen_cfg = GenerationConfig(max_new_tokens=200, do_sample=False, temperature=0.0)

    split_dir = Path(args.test_base) / args.split
    with open(split_dir / "images.txt") as f:
        files = [l.strip() for l in f if l.strip()]

    if args.limit:
        files = files[:args.limit]
    log.info(f"Generating captions for {len(files)} {args.split} images")

    out_path = Path(args.output)
    captions: dict[str, str] = {}
    if out_path.exists():
        with open(out_path) as f:
            captions = json.load(f)
        log.info(f"Resuming: {len(captions)} captions already on disk")

    todo = [fn for fn in files if fn not in captions]
    log.info(f"To generate: {len(todo)} images")
    if not todo:
        log.info("All InternVL captions already generated. Nothing to do.")
        return

    t0 = time.time()
    pbar = tqdm(todo, desc="captions", ncols=80)
    for i, fn in enumerate(pbar):
        img_path = split_dir / "imgs" / fn
        try:
            image = load_image(str(img_path))
        except Exception as e:
            log.warning(f"{fn}: {e}")
            captions[fn] = "A food dish on a plate."
            continue

        try:
            response = pipe((CAPTION_PROMPT, image), gen_config=gen_cfg)
            captions[fn] = response.text.strip()
        except Exception as e:
            log.warning(f"{fn}: {e}")
            captions[fn] = "A food dish on a plate."

        if (i + 1) % 100 == 0:
            rate = (i + 1) / max(time.time() - t0, 1)
            eta_min = (len(todo) - i) / rate / 60
            pbar.set_postfix(ips=f"{rate:.2f}", eta_min=f"{eta_min:.0f}")
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with open(out_path, "w") as f:
                json.dump(captions, f, indent=2)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(captions, f, indent=2)
    log.info(f"Saved {len(captions)} captions -> {out_path}")
    if captions:
        log.info(f"Sample: {next(iter(captions.values()))[:200]}")


if __name__ == "__main__":
    main()
