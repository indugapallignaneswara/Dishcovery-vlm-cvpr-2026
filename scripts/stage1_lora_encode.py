"""Generate a prediction CSV from a trained Stage-1 LoRA checkpoint.

Matches the EXACT format used by dishcovery_26/Baseline/generate_preds_csv.py:

    row_id,Usage,class_ids,Task
    0,Public,42-156-289-312-388,multi
    ...
    6756,Public,1203,single
    ...

Test 1 (multi-label F1): top-5 caption indices, sorted ascending, joined by "-"
Test 2 (single-label accuracy): single argmax index
Row IDs: Test 1 first (0..N_test1-1), then Test 2 (N_test1..N_test1+N_test2-1)

Run:
    python scripts/submit.py --checkpoint checkpoints/stage1_best.pt \
        --test-dir data/kaggle_test/dishcovery_26/Baseline \
        --output submissions/stage1_sub.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from transformers import AutoProcessor

from src.inference.encoder import encode_images, encode_texts, load_checkpoint
from src.inference.predict import compute_similarity

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("submit")


def read_text_list(path: Path) -> list[str]:
    with open(path) as f:
        return [line.strip() for line in f if line.strip()]


def load_captions(test_dir: Path) -> list[str]:
    """Load captions — prefer .json if present (Test 2), else .txt (Test 1)."""
    json_path = test_dir / "captions.json"
    txt_path = test_dir / "captions.txt"
    if json_path.exists():
        with open(json_path) as f:
            return json.load(f)
    return read_text_list(txt_path)


def build_image_paths(test_dir: Path) -> tuple[list[Path], list[str]]:
    """Return (full_paths, filenames) in the order given by images.txt."""
    filenames = read_text_list(test_dir / "images.txt")
    imgs_dir = test_dir / "imgs"
    return [imgs_dir / f for f in filenames], filenames


def run_test(
    model,
    processor,
    test_dir: Path,
    test_name: str,
    device: str,
    batch_size: int,
    num_workers: int,
) -> tuple[np.ndarray, list[str], list[str]]:
    """Encode images + captions for one test set → (similarity, filenames, captions).

    The similarity rows are aligned with `filenames` (same order as images.txt).
    """
    log.info(f"=== {test_name} ===")
    captions = load_captions(test_dir)
    image_paths, filenames = build_image_paths(test_dir)
    log.info(f"  {len(image_paths)} images, {len(captions)} captions")

    t0 = datetime.now()
    img_embs, paths_ordered = encode_images(
        model, image_paths, device=device,
        batch_size=batch_size, num_workers=num_workers,
    )
    log.info(f"  Image embeddings: {img_embs.shape} in {datetime.now() - t0}")

    # Reorder img_embs to match the original images.txt order (since
    # encode_images returns paths in dataloader order which is the same,
    # but be safe).
    path_to_idx = {str(p): i for i, p in enumerate(image_paths)}
    order = np.array([path_to_idx[p] for p in paths_ordered])
    inverse = np.argsort(order)
    img_embs = img_embs[inverse]

    t0 = datetime.now()
    txt_embs = encode_texts(
        model, captions, processor, device=device, batch_size=256,
    )
    log.info(f"  Text embeddings: {txt_embs.shape} in {datetime.now() - t0}")

    sim = compute_similarity(img_embs, txt_embs)
    log.info(f"  Similarity matrix: {sim.shape}, "
             f"min={sim.min():.3f}, max={sim.max():.3f}, mean={sim.mean():.3f}")

    return sim, filenames, captions


def write_prediction_csv(
    output: Path,
    test1_filenames: list[str],
    test1_topk: np.ndarray,       # (N_test1, K) int
    test2_filenames: list[str],
    test2_top1: np.ndarray,        # (N_test2,) int
) -> None:
    """Write the prediction CSV in the benchmark's baseline format."""
    with open(output, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["row_id", "Usage", "class_ids", "Task"])

        # Test 1 rows: row_id 0..N-1
        n_test1 = len(test1_filenames)
        for i in range(n_test1):
            cols = np.sort(test1_topk[i]).tolist()
            class_ids = "-".join(str(int(c)) for c in cols)
            writer.writerow([i, "Public", class_ids, "multi"])

        # Test 2 rows: continue row_ids
        for j, cls in enumerate(test2_top1):
            writer.writerow([n_test1 + j, "Public", str(int(cls)), "single"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--emb-dir", type=str, default=None,
                        help="Directory for sim .npy outputs. Defaults to "
                             "<output_basename>_embeddings (legacy behaviour). "
                             "Pass an explicit path to override, e.g. "
                             "submissions/stage1_lora_embeddings.")
    parser.add_argument("--test-dir", type=str, required=True,
                        help="Base test directory containing Test1/ and Test2/")
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--top-k", type=int, default=5,
                        help="K for Test 1 multi-label top-k prediction (baseline uses 5)")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--save-embeddings", action="store_true")
    args = parser.parse_args()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # --- Load model ---
    model, cfg = load_checkpoint(args.checkpoint, device=args.device)
    processor = AutoProcessor.from_pretrained(cfg["model"]["name"])

    base = Path(args.test_dir)

    # --- Test 1 ---
    test1_sim, test1_files, test1_caps = run_test(
        model, processor, base / "Test1", "Test1",
        device=args.device, batch_size=args.batch_size, num_workers=args.num_workers,
    )
    # top-K per row
    test1_topk = np.argsort(-test1_sim, axis=1)[:, :args.top_k]
    log.info(f"Test1: top-{args.top_k} indices per image computed")

    # --- Test 2 ---
    test2_sim, test2_files, test2_caps = run_test(
        model, processor, base / "Test2", "Test2",
        device=args.device, batch_size=args.batch_size, num_workers=args.num_workers,
    )
    test2_top1 = test2_sim.argmax(axis=1)
    log.info(f"Test2: argmax predictions computed")

    # --- Save embeddings for ensemble later ---
    if args.save_embeddings:
        if args.emb_dir:
            emb_dir = Path(args.emb_dir)
        else:
            emb_dir = out_path.parent / f"{out_path.stem}_embeddings"
        emb_dir.mkdir(parents=True, exist_ok=True)
        np.save(emb_dir / "test1_sim.npy", test1_sim)
        np.save(emb_dir / "test2_sim.npy", test2_sim)
        with open(emb_dir / "meta.json", "w") as f:
            json.dump({
                "checkpoint": str(args.checkpoint),
                "test1_filenames": test1_files,
                "test1_captions": test1_caps,
                "test2_filenames": test2_files,
                "test2_captions": test2_caps,
            }, f, indent=2)
        log.info(f"Saved embeddings to {emb_dir}")

    # --- Write CSV ---
    write_prediction_csv(out_path, test1_files, test1_topk, test2_files, test2_top1)
    log.info(f"Saved {out_path}")

    # --- Verify format ---
    with open(out_path) as f:
        lines = f.readlines()
    log.info(f"CSV: {len(lines) - 1} data rows (header + rows)")
    log.info(f"First 3 lines:\n{''.join(lines[:3])}")
    log.info(f"Last 3 lines:\n{''.join(lines[-3:])}")

    # --- Summary ---
    log.info(f"\n=== SUBMISSION SUMMARY ===")
    log.info(f"  Checkpoint: {args.checkpoint}")
    log.info(f"  Test1: {len(test1_files)} images x 399 captions, top-{args.top_k}")
    log.info(f"  Test2: {len(test2_files)} images x {len(test2_caps)} captions, argmax")
    log.info(f"  Total rows: {len(test1_files) + len(test2_files)}")
    log.info(f"  Output: {out_path}")
    log.info(f"\nWrote: {out_path}")


if __name__ == "__main__":
    main()
