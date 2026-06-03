"""Data loading orchestration: build manifest-driven dataloaders for training."""

from __future__ import annotations

import logging
import signal
from pathlib import Path
from typing import Any

from torch.utils.data import DataLoader
from transformers import AutoProcessor

from src.data.augmentation import build_train_transform, build_val_transform
from src.data.manifest_dataset import ManifestDataset

logger = logging.getLogger(__name__)


def _worker_init_fn(worker_id: int) -> None:
    """Reset signal handlers in DataLoader workers.

    PyTorch DataLoader workers inherit signal handlers from the parent process.
    If the parent installs custom SIGINT/SIGTERM handlers (which we do for
    graceful shutdown), the workers' inherited handlers can interfere with
    PyTorch's worker management and cause hangs.

    We restore default signal behavior in workers so they can be cleanly
    terminated by the parent.
    """
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    signal.signal(signal.SIGTERM, signal.SIG_DFL)


def build_dataloaders(
    cfg: dict[str, Any],
    stage: int = 1,
    processed_dir: str = "data/processed",
) -> tuple[DataLoader, DataLoader]:
    """Build train + val dataloaders from pre-cleaned manifests.

    Args:
        cfg: Merged config (data.yaml + stage config).
        stage: Training stage (1, 2, or 3).
        processed_dir: Where the manifests live.

    Returns:
        (train_loader, val_loader)
    """
    model_name = cfg["model"]["name"]
    processor = AutoProcessor.from_pretrained(model_name)

    train_transform = build_train_transform(cfg)
    val_transform = build_val_transform(cfg)

    proc = Path(processed_dir)
    if stage == 1:
        train_manifest = proc / "manifest_stage1.parquet"
    elif stage == 2:
        train_manifest = proc / "manifest_stage2.parquet"
    elif stage == 3:
        # Stage 3 uses the Stage 2 manifest as the base for hard negative mining
        train_manifest = proc / "manifest_stage2.parquet"
    else:
        raise ValueError(f"Unknown stage: {stage}")

    val_manifest = proc / "val_manifest.parquet"

    if not train_manifest.exists():
        raise FileNotFoundError(
            f"Training manifest missing: {train_manifest}. "
            f"Run scripts/build_manifest.py first."
        )
    if not val_manifest.exists():
        raise FileNotFoundError(
            f"Val manifest missing: {val_manifest}. "
            f"Run scripts/create_val_split.py first."
        )

    train_ds = ManifestDataset(
        manifest_path=train_manifest,
        processor=processor,
        transform=train_transform,
    )
    val_ds = ManifestDataset(
        manifest_path=val_manifest,
        processor=processor,
        transform=val_transform,
    )

    data_cfg = cfg.get("data", {})
    batch_size = cfg["training"]["batch_size"]
    num_workers = data_cfg.get("num_workers", 8)
    pin_memory = data_cfg.get("pin_memory", True)

    # multiprocessing_context="spawn" avoids forking the CUDA context from the
    # parent (which is already initialized because the model is on GPU). Without
    # spawn, workers inherit a half-initialized CUDA state and the trainer hangs.
    mp_ctx = "spawn" if num_workers > 0 else None

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True,
        persistent_workers=num_workers > 0,
        worker_init_fn=_worker_init_fn if num_workers > 0 else None,
        multiprocessing_context=mp_ctx,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
        persistent_workers=num_workers > 0,
        worker_init_fn=_worker_init_fn if num_workers > 0 else None,
        multiprocessing_context=mp_ctx,
    )

    logger.info(
        f"Stage {stage} loaders: "
        f"train={len(train_ds):,} samples / {len(train_loader)} batches, "
        f"val={len(val_ds):,} samples / {len(val_loader)} batches"
    )
    return train_loader, val_loader
