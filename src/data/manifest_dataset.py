"""Manifest-driven datasets for Dishcovery training.

These datasets consume pre-cleaned parquet manifests built by
`scripts/build_manifest.py` + `scripts/create_val_split.py`. Each manifest row
maps a `global_id` to a (source, source_idx, caption_clean) record. Images are
fetched at __getitem__ time from the underlying source (HF dataset for
synthetic, tar shard for web).

Why this design:
  - All filtering decisions (CLIP score, caption freq, dedup, val split) happen
    once offline. Training does NOT re-filter — it just reads what the manifest
    says to read.
  - Both stages share the same image sources, so we open them once per worker
    and reuse via a process-local cache.
  - global_id format:
        synth_<idx>             → HF dataset row idx
        web_<shard_stem>_<key>  → tar shard + key
"""

from __future__ import annotations

import io
import logging
import os
import re
import tarfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from transformers import AutoProcessor

logger = logging.getLogger(__name__)


# CRITICAL: HF datasets does an online metadata check by default. With multiple
# DataLoader workers, these checks contend and HANG indefinitely. Force offline
# mode here so each worker reads directly from the local cache.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


# global_id parsing
_SYNTH_RE = re.compile(r"^synth_(\d+)$")
_WEB_RE = re.compile(r"^web_(\d+)_(\d+)$")  # web_<shardnum>_<key>


def _parse_global_id(global_id: str) -> tuple[str, str | int, str | None]:
    """Parse a global_id into (source, source_idx_or_shard, key).

    Returns:
        synthetic: ("synthetic", int_idx, None)
        web:       ("web", shard_str, key_str)
    """
    m = _SYNTH_RE.match(global_id)
    if m:
        return "synthetic", int(m.group(1)), None
    m = _WEB_RE.match(global_id)
    if m:
        return "web", m.group(1), m.group(2)
    raise ValueError(f"Cannot parse global_id: {global_id}")


class _SourceCache:
    """Per-worker cache of dataset/tarfile handles, lazy-initialized."""

    def __init__(self, web_dir: str, hf_cache_dir: str, hf_dataset_name: str):
        self.web_dir = Path(web_dir)
        self.hf_cache_dir = hf_cache_dir
        self.hf_dataset_name = hf_dataset_name
        self._synthetic = None
        self._tars: dict[str, tarfile.TarFile] = {}

    @property
    def synthetic(self):
        if self._synthetic is None:
            from datasets import load_dataset
            self._synthetic = load_dataset(
                self.hf_dataset_name,
                split="train",
                cache_dir=self.hf_cache_dir,
            )
        return self._synthetic

    def get_tar(self, shard_str: str) -> tarfile.TarFile:
        if shard_str not in self._tars:
            shard_path = self.web_dir / f"{shard_str}.tar"
            self._tars[shard_str] = tarfile.open(shard_path, "r")
        return self._tars[shard_str]

    def fetch_image(self, source: str, source_idx, key: str | None) -> Image.Image:
        if source == "synthetic":
            return self.synthetic[int(source_idx)]["image"].convert("RGB")
        else:
            tar = self.get_tar(source_idx)
            with tar.extractfile(f"{key}.jpg") as f:
                return Image.open(io.BytesIO(f.read())).convert("RGB")


class ManifestDataset(Dataset):
    """Reads a parquet manifest of (global_id, caption_clean) and serves images.

    Args:
        manifest_path: Path to a manifest parquet (e.g. data/processed/manifest_stage1.parquet)
        processor: HF AutoProcessor (for tokenizing text)
        transform: Albumentations Compose for image augmentation
        web_dir: directory containing web tar shards
        hf_cache_dir: HuggingFace datasets cache dir
        hf_dataset_name: synthetic dataset HF name
        max_text_length: tokenizer max length
    """

    def __init__(
        self,
        manifest_path: str | Path,
        processor: AutoProcessor,
        transform=None,
        web_dir: str = "data/web_images",
        hf_cache_dir: str = "data/raw/synthetic",
        hf_dataset_name: str = "jesusmolrdv/MTF25-VLM-Challenge-Dataset-Synth",
        max_text_length: int = 64,
    ):
        self.manifest = pd.read_parquet(manifest_path)
        self.processor = processor
        self.transform = transform
        self.max_text_length = max_text_length

        self.web_dir = web_dir
        self.hf_cache_dir = hf_cache_dir
        self.hf_dataset_name = hf_dataset_name

        # Pre-parse global_ids for speed (parsed once, used many times)
        self._parsed = [
            _parse_global_id(gid) for gid in self.manifest["global_id"].values
        ]
        self._captions = self.manifest["caption_clean"].values.tolist()

        # Worker-local cache. Initialized lazily because torch DataLoader
        # forks/spawns workers and we want each to open its own handles.
        self._cache: _SourceCache | None = None

        logger.info(
            f"ManifestDataset({manifest_path}): {len(self.manifest):,} samples"
        )

    def _get_cache(self) -> _SourceCache:
        if self._cache is None:
            self._cache = _SourceCache(
                web_dir=self.web_dir,
                hf_cache_dir=self.hf_cache_dir,
                hf_dataset_name=self.hf_dataset_name,
            )
        return self._cache

    def __len__(self) -> int:
        return len(self.manifest)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        source, source_idx, key = self._parsed[idx]
        caption = self._captions[idx]

        cache = self._get_cache()
        try:
            img = cache.fetch_image(source, source_idx, key)
        except Exception as e:
            # If a single image fails, return a black square. Avoids killing
            # the whole epoch over one corrupt file.
            logger.warning(f"Failed to fetch {self.manifest.iloc[idx]['global_id']}: {e}")
            img = Image.new("RGB", (384, 384), color=(0, 0, 0))

        if self.transform is not None:
            img_np = np.array(img)
            transformed = self.transform(image=img_np)
            pixel_values = transformed["image"]
        else:
            processed = self.processor(images=img, return_tensors="pt")
            pixel_values = processed["pixel_values"].squeeze(0)

        text_inputs = self.processor(
            text=[caption],
            padding="max_length",
            truncation=True,
            max_length=self.max_text_length,
            return_tensors="pt",
        )

        out = {
            "pixel_values": pixel_values,
            "input_ids": text_inputs["input_ids"].squeeze(0),
        }
        if "attention_mask" in text_inputs:
            out["attention_mask"] = text_inputs["attention_mask"].squeeze(0)
        return out
