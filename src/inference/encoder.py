"""Encode images and texts with our trained DishcoveryModel."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm
from transformers import AutoProcessor

from src.models.siglip_lora import DishcoveryModel

logger = logging.getLogger(__name__)


class ImageFolderDataset(Dataset):
    """Loads images from a list of file paths."""

    def __init__(self, image_paths: list[Path], image_size: int = 384):
        self.paths = image_paths
        # Match SigLIP preprocessing: anisotropic resize to (size, size)
        self.transform = transforms.Compose([
            transforms.Resize(
                (image_size, image_size),
                interpolation=transforms.InterpolationMode.BICUBIC,
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        path = self.paths[idx]
        try:
            img = Image.open(path).convert("RGB")
        except Exception as e:
            logger.warning(f"Failed to load {path}: {e}")
            img = Image.new("RGB", (384, 384), color=(0, 0, 0))
        return {"pixel_values": self.transform(img), "path": str(path)}


def _image_collate(batch):
    pixel_values = torch.stack([b["pixel_values"] for b in batch])
    paths = [b["path"] for b in batch]
    return {"pixel_values": pixel_values, "paths": paths}


@torch.no_grad()
def encode_images(
    model: DishcoveryModel,
    image_paths: list[Path],
    device: str = "cuda",
    batch_size: int = 64,
    num_workers: int = 2,
) -> tuple[np.ndarray, list[str]]:
    """Encode a list of image files → (N, proj_dim) normalized embeddings.

    Returns:
        (embeddings, ordered_paths): aligned — embeddings[i] corresponds to ordered_paths[i]
    """
    model.eval()
    ds = ImageFolderDataset(image_paths)
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
        collate_fn=_image_collate,
        multiprocessing_context="spawn" if num_workers > 0 else None,
    )

    all_embs = []
    all_paths = []
    for batch in tqdm(loader, desc="Encoding images"):
        pixel_values = batch["pixel_values"].to(device, non_blocking=True, dtype=torch.bfloat16)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            embs = model.encode_image(pixel_values)
        all_embs.append(embs.float().cpu().numpy())
        all_paths.extend(batch["paths"])

    return np.concatenate(all_embs, axis=0), all_paths


@torch.no_grad()
def encode_texts(
    model: DishcoveryModel,
    texts: list[str],
    processor: AutoProcessor,
    device: str = "cuda",
    batch_size: int = 128,
    max_length: int = 64,
) -> np.ndarray:
    """Encode a list of captions → (N, proj_dim) normalized embeddings."""
    model.eval()
    all_embs = []

    for i in tqdm(range(0, len(texts), batch_size), desc="Encoding texts"):
        chunk = texts[i:i + batch_size]
        text_inputs = processor(
            text=chunk,
            padding="max_length",
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        input_ids = text_inputs["input_ids"].to(device, non_blocking=True)
        attention_mask = None
        if "attention_mask" in text_inputs:
            attention_mask = text_inputs["attention_mask"].to(device, non_blocking=True)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            embs = model.encode_text(input_ids, attention_mask)
        all_embs.append(embs.float().cpu().numpy())

    return np.concatenate(all_embs, axis=0)


def load_checkpoint(
    checkpoint_path: str | Path,
    device: str = "cuda",
) -> DishcoveryModel:
    """Load DishcoveryModel from a Trainer checkpoint."""
    logger.info(f"Loading checkpoint: {checkpoint_path}")
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    cfg = state["config"]

    model = DishcoveryModel(cfg)
    missing, unexpected = model.load_state_dict(state["model"], strict=False)
    if missing:
        logger.warning(f"Missing keys: {len(missing)} (first 3: {missing[:3]})")
    if unexpected:
        logger.warning(f"Unexpected keys: {len(unexpected)} (first 3: {unexpected[:3]})")

    model = model.to(device).eval()
    logger.info(
        f"Loaded checkpoint from step={state.get('global_step', '?')}, "
        f"epoch={state.get('epoch', '?')}, val_loss={state.get('val_loss', '?')}"
    )
    return model, cfg
