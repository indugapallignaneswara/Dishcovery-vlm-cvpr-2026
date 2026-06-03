"""Food-specific image augmentation pipelines via Albumentations.

NOTE on interpolation: SigLIP's official preprocessor uses BICUBIC (cv2 code 2);
we match that exactly to avoid distribution drift between training augmentation
and inference preprocessing.
"""

from __future__ import annotations

from typing import Any

import albumentations as A
import cv2  # for INTER_CUBIC constant
import numpy as np
from albumentations.pytorch import ToTensorV2

# SigLIP preprocessor uses BICUBIC. cv2.INTER_CUBIC = 2.
SIGLIP_INTERPOLATION = cv2.INTER_CUBIC


def build_train_transform(cfg: dict[str, Any]) -> A.Compose:
    """Build training augmentation pipeline from config.

    Config keys (from data.yaml -> augmentation -> train):
        random_resized_crop: {size, scale, ratio}
        horizontal_flip: probability
        rotation: max degrees
        color_jitter: {brightness, contrast, saturation, hue}
        image_compression: [min_quality, max_quality]
        gauss_noise: [var_low, var_high]
    """
    aug_cfg = cfg.get("augmentation", {}).get("train", {})

    rrc = aug_cfg.get("random_resized_crop", {})
    size = rrc.get("size", 384)
    scale = tuple(rrc.get("scale", [0.7, 1.0]))
    ratio = tuple(rrc.get("ratio", [0.85, 1.15]))

    cj = aug_cfg.get("color_jitter", {})
    comp = aug_cfg.get("image_compression", [60, 100])
    noise = aug_cfg.get("gauss_noise", [5.0, 30.0])

    # Per-augmentation probability overrides (allows stage-specific control)
    rotation_p = aug_cfg.get("rotation_p", 0.3)
    color_p = aug_cfg.get("color_jitter_p", 0.8)
    compression_p = aug_cfg.get("image_compression_p", 0.3)
    noise_p = aug_cfg.get("gauss_noise_p", 0.2)

    transforms = [
        A.RandomResizedCrop(
            size=(size, size),
            scale=scale,
            ratio=ratio,
            interpolation=SIGLIP_INTERPOLATION,  # BICUBIC to match SigLIP processor
        ),
        A.HorizontalFlip(p=aug_cfg.get("horizontal_flip", 0.5)),
        A.Rotate(
            limit=aug_cfg.get("rotation", 10),
            border_mode=0,
            p=rotation_p,
        ),
        A.ColorJitter(
            brightness=cj.get("brightness", 0.3),
            contrast=cj.get("contrast", 0.2),
            saturation=cj.get("saturation", 0.3),
            hue=cj.get("hue", 0.05),
            p=color_p,
        ),
        # quality_lower/upper deprecated in Albumentations >= 1.4; quality_range supersedes
        A.ImageCompression(
            quality_range=(int(comp[0]), int(comp[1])),
            p=compression_p,
        ),
        A.GaussNoise(
            std_range=(noise[0] / 255.0, noise[1] / 255.0),
            p=noise_p,
        ),
        A.Normalize(
            mean=[0.5, 0.5, 0.5],
            std=[0.5, 0.5, 0.5],
        ),
        ToTensorV2(),
    ]

    return A.Compose(transforms)


def build_val_transform(cfg: dict[str, Any]) -> A.Compose:
    """Build validation/inference transform (deterministic resize + center crop)."""
    aug_cfg = cfg.get("augmentation", {}).get("val", {})
    size = aug_cfg.get("resize", 384)
    crop = aug_cfg.get("center_crop", 384)

    transforms = [
        A.SmallestMaxSize(max_size=size, interpolation=SIGLIP_INTERPOLATION),
        A.CenterCrop(height=crop, width=crop),
        A.Normalize(
            mean=[0.5, 0.5, 0.5],
            std=[0.5, 0.5, 0.5],
        ),
        ToTensorV2(),
    ]

    return A.Compose(transforms)
