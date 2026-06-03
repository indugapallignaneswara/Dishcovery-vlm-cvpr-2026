"""Turn image+text embeddings into prediction CSV rows."""

from __future__ import annotations

import logging

import numpy as np

logger = logging.getLogger(__name__)


def compute_similarity(
    image_embs: np.ndarray,
    text_embs: np.ndarray,
) -> np.ndarray:
    """Cosine similarity matrix (embeddings are already L2-normalized).

    Args:
        image_embs: (N_img, D)
        text_embs: (N_txt, D)

    Returns:
        sim: (N_img, N_txt)
    """
    return image_embs @ text_embs.T


def multi_label_predictions(
    sim: np.ndarray,
    threshold: float,
    top_k_fallback: int = 1,
) -> list[list[int]]:
    """For each image, return indices of texts whose similarity > threshold.

    If no text exceeds threshold for an image, fall back to top-K.

    Args:
        sim: (N_img, N_txt) similarity
        threshold: cutoff value
        top_k_fallback: if a row has 0 predictions, keep top-K instead

    Returns:
        List of length N_img, each element is a list of text indices.
    """
    preds = []
    for i in range(sim.shape[0]):
        scores = sim[i]
        idxs = np.where(scores >= threshold)[0]
        if len(idxs) == 0:
            idxs = np.argsort(-scores)[:top_k_fallback]
        # Sort by score descending for deterministic output
        idxs = idxs[np.argsort(-scores[idxs])]
        preds.append(idxs.tolist())
    return preds


def single_label_predictions(sim: np.ndarray) -> np.ndarray:
    """Argmax over texts for each image. Returns (N_img,) int array of text indices."""
    return sim.argmax(axis=1)


def sweep_threshold(
    sim: np.ndarray,
    ground_truth_labels: list[set[int]],
    low: float = 0.10,
    high: float = 0.80,
    step: float = 0.02,
    top_k_fallback: int = 1,
) -> tuple[float, float, list[tuple[float, float]]]:
    """Find threshold that maximizes sample-averaged F1 on val.

    Args:
        sim: (N, M) similarity matrix
        ground_truth_labels: list of N sets, each is the set of true text indices
        low, high, step: threshold search range
        top_k_fallback: fallback when 0 predictions exceed threshold

    Returns:
        (best_threshold, best_f1, [(threshold, f1), ...])
    """
    best_t, best_f1 = low, -1.0
    history = []
    t = low
    while t <= high + 1e-9:
        preds = multi_label_predictions(sim, threshold=t, top_k_fallback=top_k_fallback)
        f1s = []
        for pred_list, gt_set in zip(preds, ground_truth_labels):
            pred_set = set(pred_list)
            if not pred_set and not gt_set:
                f1s.append(1.0)
                continue
            if not pred_set or not gt_set:
                f1s.append(0.0)
                continue
            tp = len(pred_set & gt_set)
            prec = tp / len(pred_set)
            rec = tp / len(gt_set)
            f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
            f1s.append(f1)
        f1 = float(np.mean(f1s))
        history.append((round(t, 4), f1))
        if f1 > best_f1:
            best_f1 = f1
            best_t = round(t, 4)
        t += step

    logger.info(f"Best threshold: {best_t:.4f} → F1: {best_f1:.4f}")
    return best_t, best_f1, history
