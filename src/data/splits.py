"""Validation split creation with K-means stratification."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


def create_stratified_split(
    embeddings: np.ndarray,
    n_clusters: int = 50,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Create stratified train/val split using K-means clustering on embeddings.

    Ensures each cluster is proportionally represented in both splits.

    Args:
        embeddings: (N, D) array of image embeddings.
        n_clusters: Number of K-means clusters for stratification.
        val_ratio: Fraction of data for validation.
        seed: Random seed.

    Returns:
        (train_indices, val_indices) as integer arrays.
    """
    from sklearn.cluster import MiniBatchKMeans

    logger.info(f"Clustering {len(embeddings)} samples into {n_clusters} clusters...")
    kmeans = MiniBatchKMeans(
        n_clusters=n_clusters,
        random_state=seed,
        batch_size=min(1024, len(embeddings)),
        n_init=3,
    )
    cluster_labels = kmeans.fit_predict(embeddings)

    rng = np.random.RandomState(seed)
    train_idx, val_idx = [], []

    for c in range(n_clusters):
        mask = np.where(cluster_labels == c)[0]
        rng.shuffle(mask)
        n_val = max(1, int(len(mask) * val_ratio))
        val_idx.extend(mask[:n_val].tolist())
        train_idx.extend(mask[n_val:].tolist())

    train_idx = np.array(train_idx, dtype=np.int64)
    val_idx = np.array(val_idx, dtype=np.int64)

    logger.info(f"Split: {len(train_idx)} train, {len(val_idx)} val")
    return train_idx, val_idx


def create_simple_split(
    n_samples: int,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Simple random split (fallback when embeddings aren't available yet)."""
    rng = np.random.RandomState(seed)
    indices = rng.permutation(n_samples)
    n_val = int(n_samples * val_ratio)
    return indices[n_val:], indices[:n_val]
