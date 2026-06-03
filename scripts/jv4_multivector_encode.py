"""jina-embeddings-v4 multi-vector encoding (ColPali-style late interaction).

Encodes T2 images and the 4650 pool captions in jv4 multi-vector mode.
Produces per-token/per-patch 128-dim embeddings for MaxSim scoring.

Strict GPU 0 inside container (which is physical GPU 1 via Docker --gpus device=1).
Run inside Docker for shared-infra GPU 1 isolation.

Output:
  submissions/jv4_mv_t2_img_emb.npy  — list of (patches_i, 128) arrays per image, saved as object array
  submissions/jv4_mv_t2_txt_emb.npy  — list of (tokens_j, 128) arrays per caption
  submissions/jv4_mv_t2_sim.npy      — (2892, 4650) MaxSim scores

MaxSim:
  S(i, j) = sum over q tokens in caption j of  max over k patches in image i of <q_k, d_q>
"""
from __future__ import annotations


import argparse
import gc
import json
import logging
import time
from pathlib import Path

import numpy as np
import torch

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("jv4mv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default="data/models/jina_embeddings_v4")
    ap.add_argument("--test-base",  default="data/kaggle_test/dishcovery_26/Baseline")
    ap.add_argument("--split",      default="Test2")
    ap.add_argument("--output-img", required=True)
    ap.add_argument("--output-txt", required=True)
    ap.add_argument("--output-sim", required=True)
    ap.add_argument("--img-batch",  type=int, default=2,   help="multi-vector is memory hungry")
    ap.add_argument("--txt-batch",  type=int, default=8)
    ap.add_argument("--chunk",      type=int, default=128, help="chunk size for image processing")
    args = ap.parse_args()

    from transformers import AutoModel
    log.info(f"Loading model {args.model_path}")
    model = AutoModel.from_pretrained(
        args.model_path, trust_remote_code=True, torch_dtype=torch.float16
    ).to("cuda").eval()
    log.info(f"Loaded. VRAM={torch.cuda.memory_allocated()/1024**3:.2f}GB")

    split_dir = Path(args.test_base) / args.split
    with open(split_dir / "images.txt") as f:
        files = [l.strip() for l in f if l.strip()]
    with open(split_dir / "captions.json") as f:
        caps = json.load(f)
    log.info(f"[{args.split}] {len(files)} imgs x {len(caps)} caps")

    # --- Multi-vector image encoding (chunked) ---
    img_paths = [str(split_dir / "imgs" / fn) for fn in files]
    all_img_mv = []  # list of (patches_i, 128)
    t0 = time.time()
    for chunk_start in range(0, len(img_paths), args.chunk):
        chunk = img_paths[chunk_start: chunk_start + args.chunk]
        log.info(f"  img chunk {chunk_start}/{len(img_paths)} ({len(chunk)} images)")
        try:
            out = model.encode_image(
                images=chunk,
                task="retrieval",
                batch_size=args.img_batch,
                return_multivector=True,
            )
            # out is a list of tensors of shape (patches_i, 128)
            for x in out:
                if torch.is_tensor(x):
                    all_img_mv.append(x.float().cpu().numpy().astype(np.float16))
                else:
                    all_img_mv.append(np.asarray(x, dtype=np.float16))
            del out
        except Exception as e:
            log.error(f"chunk {chunk_start} failed: {e}")
            for _ in chunk:
                all_img_mv.append(np.zeros((1, 128), dtype=np.float16))
        gc.collect(); torch.cuda.empty_cache()
        elapsed = time.time() - t0
        done = chunk_start + len(chunk)
        rate = done / elapsed
        eta = (len(img_paths) - done) / rate / 60
        log.info(f"    elapsed={elapsed:.0f}s rate={rate:.1f}/s ETA={eta:.1f}min "
                 f"VRAM={torch.cuda.memory_allocated()/1024**3:.1f}GB")

    log.info(f"Image MV encoded: {len(all_img_mv)} items, "
             f"avg patches={np.mean([x.shape[0] for x in all_img_mv]):.1f}, "
             f"emb_dim={all_img_mv[0].shape[1]}")

    # --- Multi-vector text encoding ---
    log.info("Encoding pool captions multi-vector...")
    t0 = time.time()
    txt_out = model.encode_text(
        texts=caps,
        task="retrieval",
        prompt_name="passage",
        batch_size=args.txt_batch,
        return_multivector=True,
    )
    all_txt_mv = []
    for x in txt_out:
        if torch.is_tensor(x):
            all_txt_mv.append(x.float().cpu().numpy().astype(np.float16))
        else:
            all_txt_mv.append(np.asarray(x, dtype=np.float16))
    log.info(f"Text MV encoded: {len(all_txt_mv)} items, "
             f"avg tokens={np.mean([x.shape[0] for x in all_txt_mv]):.1f}, "
             f"in {time.time()-t0:.0f}s")

    # Save raw multi-vectors as object arrays
    np.save(args.output_img, np.array(all_img_mv, dtype=object), allow_pickle=True)
    np.save(args.output_txt, np.array(all_txt_mv, dtype=object), allow_pickle=True)
    log.info(f"Saved img → {args.output_img}, txt → {args.output_txt}")

    # --- MaxSim: for each (image, caption) pair compute sum_q max_k <q_k, d_q> ---
    # This is O(N*C*P*Q*D); for 2892x4650x128x64x128 ~ 1.4e12 ops. Need batching.
    log.info("Computing MaxSim scores...")
    N, C = len(all_img_mv), len(all_txt_mv)

    # L2 normalize all vectors
    img_norm = []
    for x in all_img_mv:
        n = np.linalg.norm(x.astype(np.float32), axis=-1, keepdims=True) + 1e-8
        img_norm.append((x.astype(np.float32) / n).astype(np.float16))
    txt_norm = []
    for x in all_txt_mv:
        n = np.linalg.norm(x.astype(np.float32), axis=-1, keepdims=True) + 1e-8
        txt_norm.append((x.astype(np.float32) / n).astype(np.float16))

    sim = np.zeros((N, C), dtype=np.float32)
    t0 = time.time()
    # Use GPU for MaxSim
    for ci, t in enumerate(txt_norm):
        t_gpu = torch.from_numpy(t.astype(np.float16)).to("cuda")  # (Q, 128)
        # For each image, compute (P, Q) similarity, take max over P axis, sum over Q
        for ii in range(N):
            i_gpu = torch.from_numpy(img_norm[ii].astype(np.float16)).to("cuda")  # (P, 128)
            scores = i_gpu @ t_gpu.T  # (P, Q)
            maxs = scores.max(dim=0).values  # (Q,)
            sim[ii, ci] = float(maxs.sum().item())
        if (ci + 1) % 100 == 0:
            elapsed = time.time() - t0
            rate = (ci + 1) / elapsed
            eta = (C - ci - 1) / rate / 60
            log.info(f"  caption {ci+1}/{C} rate={rate:.1f}/s ETA={eta:.1f}min")

    log.info(f"MaxSim done in {(time.time()-t0)/60:.1f}min")
    log.info(f"Sim: {sim.shape} mean={sim.mean():.4f} std={sim.std():.4f}")
    np.save(args.output_sim, sim.astype(np.float32))
    log.info(f"Saved sim → {args.output_sim}")


if __name__ == "__main__":
    main()
