"""Sigmoid contrastive loss (SigLIP-native loss function)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SigmoidContrastiveLoss(nn.Module):
    """Sigmoid contrastive loss as used in SigLIP.

    Unlike InfoNCE (softmax-based), this uses per-pair sigmoid binary cross-entropy.
    Each (image, text) pair is treated as an independent binary classification:
    positive pairs → label 1, negative pairs → label -1.

    This is better for multi-label scenarios because it doesn't assume
    mutual exclusivity between captions.

    Args:
        label_smoothing: Smoothing factor (0.0 = no smoothing).
    """

    def __init__(self, label_smoothing: float = 0.0):
        super().__init__()
        self.label_smoothing = label_smoothing

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        """Compute sigmoid contrastive loss.

        Args:
            logits: (B, B) similarity logits from model forward pass.
                    Diagonal entries are positive pairs.

        Returns:
            Scalar loss.
        """
        batch_size = logits.shape[0]

        # Labels: +1 on diagonal (positive pairs), -1 elsewhere (negative pairs)
        labels = 2 * torch.eye(batch_size, device=logits.device, dtype=logits.dtype) - 1

        # Apply label smoothing: smooth toward 0 (uncertain)
        if self.label_smoothing > 0:
            labels = labels * (1.0 - self.label_smoothing)

        # Sigmoid BCE: -log(sigmoid(label * logit))
        # = log(1 + exp(-label * logit))
        loss = -F.logsigmoid(labels * logits)

        return loss.mean()


class HardNegativeSigmoidLoss(nn.Module):
    """Sigmoid contrastive loss for hard negative batches.

    Each sample has 1 positive caption + K hard negative captions.
    """

    def __init__(self, label_smoothing: float = 0.0):
        super().__init__()
        self.label_smoothing = label_smoothing

    def forward(
        self,
        image_embeds: torch.Tensor,
        text_embeds: torch.Tensor,
        logit_scale: torch.Tensor,
        logit_bias: torch.Tensor,
    ) -> torch.Tensor:
        """Compute loss for hard negative batches.

        Args:
            image_embeds: (B, D) image embeddings.
            text_embeds: (B, 1+K, D) text embeddings (positive + negatives).
            logit_scale: Scalar logit scale.
            logit_bias: Scalar logit bias.

        Returns:
            Scalar loss.
        """
        B, NK, D = text_embeds.shape

        # Compute similarity: each image against its 1+K texts
        # (B, D) @ (B, D, 1+K) -> (B, 1+K)
        logits = torch.bmm(
            image_embeds.unsqueeze(1),  # (B, 1, D)
            text_embeds.transpose(1, 2),  # (B, D, 1+K)
        ).squeeze(1) * logit_scale + logit_bias  # (B, 1+K)

        # Labels: first is positive (+1), rest are negative (-1)
        labels = torch.ones_like(logits) * -1
        labels[:, 0] = 1.0

        if self.label_smoothing > 0:
            labels = labels * (1.0 - self.label_smoothing)

        loss = -F.logsigmoid(labels * logits)
        return loss.mean()
