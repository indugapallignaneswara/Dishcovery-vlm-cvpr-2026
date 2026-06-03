"""Combine N similarity matrices into a z-row averaged ensemble.

Each input is a (N_imgs, N_caps) similarity matrix saved as .npy.
The script per-row z-scores each input and averages them.

Output: a single .npy of the same shape as the inputs.
"""
from __future__ import annotations
import argparse, logging
import numpy as np
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("ensemble")


def zrow(s: np.ndarray) -> np.ndarray:
    m = s.mean(axis=1, keepdims=True)
    sd = s.std(axis=1, keepdims=True) + 1e-6
    return (s - m) / sd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim-paths", nargs="+", required=True,
                    help="N similarity .npy files of shape (N_imgs, N_caps)")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    ens = None
    for p in args.sim_paths:
        s = np.load(p).astype(np.float32)
        log.info(f"  {p}: shape={s.shape} mean={s.mean():.4f} std={s.std():.4f}")
        if ens is None:
            ens = zrow(s)
        else:
            assert s.shape == ens.shape, f"Shape mismatch: {p} {s.shape} vs {ens.shape}"
            ens = ens + zrow(s)
    ens = ens / len(args.sim_paths)
    log.info(f"Ensemble of {len(args.sim_paths)}: shape={ens.shape} mean={ens.mean():.4f} std={ens.std():.4f}")

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, ens.astype(np.float32))
    log.info(f"Saved -> {args.output}")


if __name__ == "__main__":
    main()
