"""Slot-parse T2 captions into (cuisine, protein, starch, sauce, method, plating).

Per research: "Test2 is a slot-filling problem masquerading as retrieval."
Decompose each of 4650 pool captions into 6 slots + each image's Qwen caption
into same slots -> slot-wise similarity scoring.

CPU-only (regex + keyword matching, not LLM-parsed). Not as good as LLM
parsing, but fast (seconds) and gives us a proof-of-concept signal.
"""

from __future__ import annotations

import argparse
import json
import re
import numpy as np
from pathlib import Path


# Vocabularies (expandable)
CUISINE_KEYWORDS = {
    # Cuisine keywords - conflicts with other slots resolved:
    # - "pasta", "lasagna", "carbonara" -> italian only (removed from starch/sauce cuisine ambiguity)
    # - "risotto", "biryani" -> removed from cuisine (belong to starch slot only)
    # - "bolognese" -> removed (belongs to sauce slot only)
    # - "curry" -> removed (belongs to sauce slot only; thai/indian captured by other keywords)
    # - "bbq"/"barbecue" -> removed (belongs to sauce slot only)
    # - "salsa" -> removed from mexican (belongs to sauce slot only)
    # - "burrito" -> removed from mexican (also appears in plating; belongs to plating)
    # - "omelet"/"omelette" -> removed from breakfast (belongs to egg protein)
    "italian": ["italian", "pasta", "pizza", "lasagna", "tiramisu", "carbonara"],
    "asian": ["asian", "stir-fry", "stir fry", "ramen", "wok"],
    "chinese": ["chinese", "kung pao", "szechuan", "lo mein", "chow mein", "dim sum"],
    "japanese": ["japanese", "sushi", "teriyaki", "tempura", "udon", "miso", "sashimi"],
    "thai": ["thai", "pad thai", "tom yum"],
    "korean": ["korean", "kimchi", "bulgogi", "bibimbap", "gochujang"],
    "vietnamese": ["vietnamese", "pho", "banh mi"],
    "indian": ["indian", "naan", "tandoori", "masala", "saag", "samosa", "dal"],
    "mediterranean": ["mediterranean", "greek", "turkish", "lebanese", "hummus", "pita", "feta", "tzatziki", "falafel"],
    "mexican": ["mexican", "taco", "enchilada", "guacamole", "tortilla", "quesadilla"],
    "french": ["french", "bistro", "quiche", "ratatouille", "brie", "baguette", "croissant"],
    "american": ["american", "burger", "cheeseburger", "fries"],
    "breakfast": ["breakfast", "brunch", "pancake", "waffle", "cereal", "oatmeal"],
    "dessert": ["dessert", "cake", "pie", "cookie", "brownie", "cupcake", "mousse", "ice cream", "pudding"],
    "seafood": ["seafood", "lobster", "crab", "oyster", "mussel"],
    "salad": ["salad", "greens", "slaw"],
}

PROTEIN_KEYWORDS = {
    "chicken": ["chicken", "poultry"],
    "beef": ["beef", "steak", "brisket"],
    "pork": ["pork", "bacon", "ham", "sausage", "chorizo"],
    "fish": ["fish", "salmon", "tuna", "cod", "tilapia", "trout", "mackerel"],
    "shrimp": ["shrimp", "prawn"],
    "tofu": ["tofu"],
    "egg": ["egg", "eggs", "omelet", "omelette"],  # omelet moved from breakfast cuisine -> egg only
    "lamb": ["lamb", "mutton"],
    "turkey": ["turkey"],
    "duck": ["duck"],
    "seafood_other": ["lobster", "crab", "oyster", "mussel", "scallop", "clam", "calamari", "squid"],
    "plant": ["tempeh", "seitan"],
}

STARCH_KEYWORDS = {
    "rice": ["rice", "pilaf", "risotto", "biryani"],
    "pasta": ["pasta", "spaghetti", "linguine", "fettuccine", "penne", "macaroni", "ravioli", "lasagna"],
    "noodle": ["noodle", "ramen", "udon", "pho", "lo mein"],
    "potato": ["potato", "fries", "mashed", "french fries"],
    "bread": ["bread", "toast", "baguette", "roll", "bun", "pita", "tortilla", "naan"],
    "quinoa": ["quinoa"],
    "couscous": ["couscous"],
    "oats": ["oats", "oatmeal"],
}

METHOD_KEYWORDS = {
    "grilled": ["grilled", "charbroiled", "chargrilled"],
    "baked": ["baked", "oven-baked"],
    "roasted": ["roasted", "oven-roasted"],
    "fried": ["fried", "deep-fried", "pan-fried", "sauteed", "sautéed"],
    "raw": ["raw", "fresh", "uncooked"],
    "boiled": ["boiled", "poached", "simmered"],
    "steamed": ["steamed"],
    "braised": ["braised", "stewed", "slow-cooked"],
    "stir-fried": ["stir-fried", "stir fried", "wok-fried"],
    "smoked": ["smoked"],
}

SAUCE_KEYWORDS = {
    "tomato": ["tomato sauce", "marinara", "bolognese", "pomodoro"],
    "cream": ["cream sauce", "alfredo", "béchamel", "bechamel"],
    "pesto": ["pesto"],
    "soy": ["soy sauce", "teriyaki"],
    "gravy": ["gravy"],
    "aioli": ["aioli", "mayo", "mayonnaise"],
    "salsa": ["salsa"],
    "chimichurri": ["chimichurri"],
    "mustard": ["mustard", "dijon"],
    "hot": ["hot sauce", "sriracha", "tabasco", "chili sauce"],
    "bbq": ["bbq", "barbecue"],
    "curry_sauce": ["curry sauce", "masala", "tikka"],
    "olive_oil": ["olive oil"],
}

PLATING_KEYWORDS = {
    "plate": ["plate", "platter", "dish"],
    "bowl": ["bowl"],
    "cup": ["cup", "mug"],
    "board": ["board", "wood"],
    "skewer": ["skewer", "kebab"],
    "stack": ["stack", "tower", "tiered"],
    "wrap": ["wrap", "roll", "burrito"],  # burrito stays here as plating form (taco in cuisine)
}

ALL_VOCABS = {
    "cuisine": CUISINE_KEYWORDS,
    "protein": PROTEIN_KEYWORDS,
    "starch": STARCH_KEYWORDS,
    "method": METHOD_KEYWORDS,
    "sauce": SAUCE_KEYWORDS,
    "plating": PLATING_KEYWORDS,
}


def parse_text(text: str, vocab: dict[str, list[str]]) -> set[str]:
    """Return set of vocab keys present in text."""
    t = text.lower()
    matched = set()
    for key, keywords in vocab.items():
        for kw in keywords:
            if re.search(r"\b" + re.escape(kw) + r"\b", t):
                matched.add(key)
                break
    return matched


def slot_parse(text: str) -> dict[str, set[str]]:
    """Parse text into all 6 slots."""
    return {slot: parse_text(text, vocab) for slot, vocab in ALL_VOCABS.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--t2-captions-json", default="data/kaggle_test/dishcovery_26/Baseline/Test2/captions.json")
    p.add_argument("--t2-images-txt", default="data/kaggle_test/dishcovery_26/Baseline/Test2/images.txt")
    p.add_argument("--internvl-captions-json", default="submissions/internvl_t2_captions.json")
    p.add_argument("--qwen-captions-json", default="submissions/qwen_t2_generated_captions.json")
    p.add_argument("--t2-vlm-jsonl", default="submissions/vlm_captions/test2.jsonl")
    p.add_argument("--output-sim", default="submissions/slot_parse_t2_sim.npy")
    p.add_argument("--slot-weights", nargs=6, type=float,
                   default=[1.5, 2.0, 1.5, 1.0, 1.0, 0.5],
                   help="Weights for cuisine, protein, starch, method, sauce, plating")
    args = p.parse_args()

    # Load data
    with open(args.t2_captions_json) as f:
        pool_caps = json.load(f)
    with open(args.t2_images_txt) as f:
        files = [l.strip() for l in f if l.strip()]

    # Load multiple sources of image descriptions (richer slots if we combine)
    internvl_caps = {}
    if Path(args.internvl_captions_json).exists():
        with open(args.internvl_captions_json) as f:
            internvl_caps = json.load(f)
    qwen_caps = {}
    if Path(args.qwen_captions_json).exists():
        with open(args.qwen_captions_json) as f:
            qwen_caps = json.load(f)
    vlm_jsonl = {}
    if Path(args.t2_vlm_jsonl).exists():
        with open(args.t2_vlm_jsonl) as f:
            for line in f:
                d = json.loads(line)
                vlm_jsonl[d["filename"]] = d

    # Parse pool captions once
    print(f"Parsing {len(pool_caps)} pool captions into 6 slots...")
    pool_slots = [slot_parse(c) for c in pool_caps]

    # Diagnostic: how many pool captions have each slot
    for slot_name in ALL_VOCABS.keys():
        nonzero = sum(1 for ps in pool_slots if ps[slot_name])
        print(f"  {slot_name}: {nonzero}/{len(pool_caps)} captions have this slot")

    # Parse image descriptions
    print(f"\nParsing image descriptions...")
    image_slots = {}
    for fn in files:
        # Combine all descriptions per image for richer slots
        texts = []
        if fn in internvl_caps: texts.append(internvl_caps[fn])
        if fn in qwen_caps: texts.append(qwen_caps[fn])
        if fn in vlm_jsonl:
            d = vlm_jsonl[fn]
            # Also pull structured fields
            if d.get("description"): texts.append(d["description"])
            if d.get("dish"): texts.append(d["dish"])
            if d.get("cuisine"): texts.append(f"cuisine: {d['cuisine']}")
            if d.get("method"): texts.append(f"method: {d['method']}")
            if d.get("ingredients"): texts.append(", ".join(d["ingredients"]))
        combined = " ".join(texts)
        image_slots[fn] = slot_parse(combined)

    for slot_name in ALL_VOCABS.keys():
        nonzero = sum(1 for s in image_slots.values() if s[slot_name])
        print(f"  image {slot_name}: {nonzero}/{len(files)}")

    # Compute (N, C) sim via slot-wise Jaccard, weighted
    N, C = len(files), len(pool_caps)
    sim = np.zeros((N, C), dtype=np.float32)
    slot_names = ["cuisine", "protein", "starch", "method", "sauce", "plating"]
    weights = dict(zip(slot_names, args.slot_weights))

    for i, fn in enumerate(files):
        img = image_slots[fn]
        for j, pool_s in enumerate(pool_slots):
            score = 0.0
            for slot in slot_names:
                img_set = img[slot]
                pool_set = pool_s[slot]
                if img_set and pool_set:
                    # Jaccard similarity
                    jacc = len(img_set & pool_set) / len(img_set | pool_set)
                    score += weights[slot] * jacc
                elif not img_set and not pool_set:
                    # Neither knows this slot - neutral (small positive)
                    score += weights[slot] * 0.05
                # Else: one has it, the other doesn't -> 0 (penalty)
            sim[i, j] = score

    print(f"\nSim: {sim.shape} mean={sim.mean():.4f} std={sim.std():.4f}")
    print(f"Unique top-1: {len(set(sim.argmax(1).tolist()))}/{C}")

    out = Path(args.output_sim)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, sim)
    print(f"Saved -> {out}")


if __name__ == "__main__":
    main()
