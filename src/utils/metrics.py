"""Evaluation metrics: multi-label F1, single-label accuracy, harmonic mean."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score


def harmonic_mean(a: float, b: float) -> float:
    """Harmonic mean of two values (the benchmark's final metric)."""
    if a + b == 0:
        return 0.0
    return 2 * a * b / (a + b)


def multilabel_f1(
    similarity: np.ndarray,
    labels: np.ndarray,
    threshold: float = 0.3,
) -> float:
    """Compute multi-label F1 from similarity matrix and binary label matrix.

    Args:
        similarity: (N, M) similarity scores between images and texts.
        labels: (N, M) binary ground truth.
        threshold: Score threshold for positive prediction.

    Returns:
        Sample-averaged F1 score.
    """
    preds = (similarity >= threshold).astype(int)
    return float(f1_score(labels, preds, average="samples", zero_division=0))


def singlelabel_accuracy(
    similarity: np.ndarray,
    labels: np.ndarray,
) -> float:
    """Compute single-label accuracy (argmax prediction).

    Args:
        similarity: (N, M) similarity scores.
        labels: (N,) integer ground truth indices.

    Returns:
        Top-1 accuracy.
    """
    preds = similarity.argmax(axis=1)
    return float((preds == labels).mean())


def optimal_threshold(
    similarity: np.ndarray,
    labels: np.ndarray,
    low: float = 0.10,
    high: float = 0.60,
    step: float = 0.005,
) -> tuple[float, float]:
    """Grid search for best F1 threshold.

    Returns:
        (best_threshold, best_f1)
    """
    best_t, best_f1 = low, 0.0
    for t in np.arange(low, high + step, step):
        f1 = multilabel_f1(similarity, labels, threshold=t)
        if f1 > best_f1:
            best_f1 = f1
            best_t = float(t)
    return best_t, best_f1


def compute_metrics(
    similarity: np.ndarray,
    multilabel_targets: np.ndarray | None = None,
    singlelabel_targets: np.ndarray | None = None,
    threshold: float = 0.3,
) -> dict[str, float]:
    """Compute all evaluation metrics.

    Returns dict with keys: multilabel_f1, singlelabel_acc, harmonic_mean,
    and optionally optimal_threshold / optimal_f1.
    """
    results: dict[str, float] = {}

    if multilabel_targets is not None:
        f1 = multilabel_f1(similarity, multilabel_targets, threshold)
        results["multilabel_f1"] = f1
        opt_t, opt_f1 = optimal_threshold(similarity, multilabel_targets)
        results["optimal_threshold"] = opt_t
        results["optimal_f1"] = opt_f1

    if singlelabel_targets is not None:
        acc = singlelabel_accuracy(similarity, singlelabel_targets)
        results["singlelabel_acc"] = acc

    if "multilabel_f1" in results and "singlelabel_acc" in results:
        results["harmonic_mean"] = harmonic_mean(
            results["multilabel_f1"], results["singlelabel_acc"]
        )

    return results
