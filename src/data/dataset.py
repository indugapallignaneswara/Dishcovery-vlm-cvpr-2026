"""PyTorch datasets for Dishcovery food image-caption pairs."""

from __future__ import annotations

import io
import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from transformers import AutoProcessor

from src.data.cleaning import filter_caption

logger = logging.getLogger(__name__)


class FoodImageTextDataset(Dataset):
    """Dataset for food image-caption pairs.

    Loads from a HuggingFace datasets.Dataset object (already in memory)
    with 'image' and 'caption' columns.
    """

    def __init__(
        self,
        hf_dataset,
        processor: AutoProcessor,
        transform=None,
        cleaning_cfg: dict[str, Any] | None = None,
        synonym_map: dict[str, str] | None = None,
        max_text_length: int = 64,
    ):
        self.hf_dataset = hf_dataset
        self.processor = processor
        self.transform = transform
        self.cleaning_cfg = cleaning_cfg or {}
        self.synonym_map = synonym_map
        self.max_text_length = max_text_length

        # Pre-filter captions if cleaning config provided
        if cleaning_cfg:
            self._valid_indices = self._build_valid_indices()
        else:
            self._valid_indices = list(range(len(hf_dataset)))

        logger.info(
            f"Dataset: {len(self._valid_indices)}/{len(hf_dataset)} samples "
            f"after caption filtering"
        )

    def _build_valid_indices(self) -> list[int]:
        """Pre-scan captions and keep only valid indices."""
        valid = []
        for i in range(len(self.hf_dataset)):
            caption = self.hf_dataset[i].get("caption", "")
            cleaned = filter_caption(caption, self.cleaning_cfg, self.synonym_map)
            if cleaned is not None:
                valid.append(i)
        return valid

    def __len__(self) -> int:
        return len(self._valid_indices)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        real_idx = self._valid_indices[idx]
        item = self.hf_dataset[real_idx]

        # Load image
        image = item["image"]
        if not isinstance(image, Image.Image):
            image = Image.open(io.BytesIO(image)).convert("RGB")
        else:
            image = image.convert("RGB")

        # Apply albumentations transform
        if self.transform is not None:
            image_np = np.array(image)
            transformed = self.transform(image=image_np)
            pixel_values = transformed["image"]  # Already a tensor from ToTensorV2
        else:
            # Fallback to processor's image processing
            processed = self.processor(images=image, return_tensors="pt")
            pixel_values = processed["pixel_values"].squeeze(0)

        # Process caption
        caption = item.get("caption", "")
        cleaned = filter_caption(caption, self.cleaning_cfg, self.synonym_map)
        if cleaned is None:
            cleaned = caption  # Shouldn't happen due to pre-filtering, but safe

        text_inputs = self.processor(
            text=[cleaned],
            padding="max_length",
            truncation=True,
            max_length=self.max_text_length,
            return_tensors="pt",
        )

        out = {
            "pixel_values": pixel_values,
            "input_ids": text_inputs["input_ids"].squeeze(0),
        }
        # SigLIP tokenizer doesn't return attention_mask (fixed-length seqs).
        # Include it only if present (for compatibility with other tokenizers).
        if "attention_mask" in text_inputs:
            out["attention_mask"] = text_inputs["attention_mask"].squeeze(0)
        return out


class MixedDataset(Dataset):
    """Mixes synthetic and real datasets according to a target ratio.

    At each epoch, samples are drawn to approximate the target mix ratio.
    """

    def __init__(
        self,
        synthetic_dataset: Dataset,
        real_dataset: Dataset,
        synthetic_ratio: float = 0.7,
        seed: int = 42,
    ):
        self.synthetic = synthetic_dataset
        self.real = real_dataset
        self.synthetic_ratio = synthetic_ratio

        # Compute how many samples from each source per epoch
        total = len(synthetic_dataset) + len(real_dataset)
        n_synthetic = int(total * synthetic_ratio)
        n_real = total - n_synthetic

        # Cap to actual dataset sizes (with replacement if needed)
        self.n_synthetic = min(n_synthetic, len(synthetic_dataset))
        self.n_real = min(n_real, len(real_dataset))
        self.total = self.n_synthetic + self.n_real

        # Build index mapping
        rng = np.random.RandomState(seed)
        syn_indices = rng.choice(len(synthetic_dataset), self.n_synthetic, replace=False)
        real_indices = rng.choice(len(real_dataset), self.n_real, replace=False)

        # (source, idx) pairs, shuffled
        self.index_map: list[tuple[str, int]] = []
        self.index_map.extend(("synthetic", int(i)) for i in syn_indices)
        self.index_map.extend(("real", int(i)) for i in real_indices)
        rng.shuffle(self.index_map)

        logger.info(
            f"MixedDataset: {self.n_synthetic} synthetic + {self.n_real} real "
            f"= {self.total} total (ratio={synthetic_ratio:.0%} synthetic)"
        )

    def __len__(self) -> int:
        return self.total

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        source, real_idx = self.index_map[idx]
        if source == "synthetic":
            return self.synthetic[real_idx]
        return self.real[real_idx]


class HardNegativeDataset(Dataset):
    """Dataset for Stage 3 hard negative training.

    Each item returns 1 positive pair + K hard negative captions.
    """

    def __init__(
        self,
        base_dataset: Dataset,
        hard_negatives: dict[int, list[int]],
        negatives_per_sample: int = 7,
        processor: AutoProcessor = None,
        max_text_length: int = 64,
    ):
        self.base = base_dataset
        self.hard_negatives = hard_negatives
        self.k = negatives_per_sample
        self.processor = processor
        self.max_text_length = max_text_length

        # Only keep samples that have enough hard negatives
        self.valid_indices = [
            i for i in range(len(base_dataset))
            if i in hard_negatives and len(hard_negatives[i]) >= negatives_per_sample
        ]
        logger.info(
            f"HardNegativeDataset: {len(self.valid_indices)} samples with "
            f">={negatives_per_sample} hard negatives"
        )

    def __len__(self) -> int:
        return len(self.valid_indices)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        real_idx = self.valid_indices[idx]

        # Get positive sample
        positive = self.base[real_idx]

        # Get hard negative indices and fetch their captions
        neg_indices = self.hard_negatives[real_idx][: self.k]
        neg_items = [self.base[ni] for ni in neg_indices]

        # Stack: positive input_ids first, then negatives
        all_input_ids = torch.stack(
            [positive["input_ids"]] + [n["input_ids"] for n in neg_items]
        )
        all_attention_mask = torch.stack(
            [positive["attention_mask"]] + [n["attention_mask"] for n in neg_items]
        )

        return {
            "pixel_values": positive["pixel_values"],
            "input_ids": all_input_ids,          # (1+K, seq_len)
            "attention_mask": all_attention_mask,  # (1+K, seq_len)
        }
