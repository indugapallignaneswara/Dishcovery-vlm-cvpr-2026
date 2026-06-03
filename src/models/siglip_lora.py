"""SigLIP2-SO400M model with LoRA adapters and projection heads."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model, TaskType
from transformers import AutoModel, AutoProcessor

logger = logging.getLogger(__name__)


class ProjectionHead(nn.Module):
    """MLP projection head: embed_dim -> proj_dim with LayerNorm."""

    def __init__(self, embed_dim: int, proj_dim: int):
        super().__init__()
        self.linear = nn.Linear(embed_dim, proj_dim, bias=False)
        self.norm = nn.LayerNorm(proj_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(self.linear(x))


class DishcoveryModel(nn.Module):
    """SigLIP2 + LoRA + dual projection heads for food image-text matching.

    Components:
        - SigLIP2-SO400M backbone (frozen except LoRA adapters)
        - LoRA on q_proj/v_proj of vision and text transformers
        - Separate projection heads for image and text embeddings
        - Learnable logit scale (sigmoid contrastive loss)
    """

    def __init__(self, cfg: dict[str, Any]):
        super().__init__()
        model_name = cfg["model"]["name"]

        # Projection heads are OPTIONAL — set `model.use_projection: false` in
        # config to disable them. Our Stage 1 diagnostic showed that 1152→512
        # projections with random init collapsed the embedding space and
        # scored 0.303 on LB, while disabling them scored 0.406 on LB. The
        # raw 1152-d SigLIP2 embeddings preserve the pretrained geometry.
        self.use_projection = cfg["model"].get("use_projection", True)
        proj_dim = cfg["model"].get("proj_dim", 512)

        logger.info(f"Loading SigLIP2 backbone: {model_name}")
        self.backbone = AutoModel.from_pretrained(
            model_name,
            dtype=torch.bfloat16,
        )

        # Read actual hidden dim from the model config (don't trust YAML)
        backbone_config = self.backbone.config
        vision_dim = backbone_config.vision_config.hidden_size
        text_dim = backbone_config.text_config.hidden_size
        configured_dim = cfg["model"].get("embed_dim")
        if configured_dim is not None and configured_dim != vision_dim:
            logger.warning(
                f"Config embed_dim={configured_dim} doesn't match model "
                f"vision_dim={vision_dim}; using model value."
            )
        if self.use_projection:
            logger.info(f"Backbone dims: vision={vision_dim}, text={text_dim}, proj={proj_dim}")
        else:
            logger.info(f"Backbone dims: vision={vision_dim}, text={text_dim} (NO PROJECTION — raw pooled embeddings)")

        # CRITICAL: read SigLIP2's learned logit_scale and logit_bias BEFORE
        # wrapping with PEFT. SigLIP was trained with these calibrated against
        # batch=32K negatives. Initializing from random / log(10) destroys the
        # model's calibration. We init from the pretrained values.
        if hasattr(self.backbone, "logit_scale"):
            init_logit_scale = self.backbone.logit_scale.detach().clone().float()
            init_logit_bias = self.backbone.logit_bias.detach().clone().float()
            logger.info(
                f"SigLIP2 learned calibration: scale={init_logit_scale.item():.4f} "
                f"(exp={init_logit_scale.exp().item():.2f}), "
                f"bias={init_logit_bias.item():.4f}"
            )
        else:
            logger.warning("Backbone has no logit_scale/bias; using fallback init")
            init_logit_scale = torch.tensor(float(np.log(10.0)))
            init_logit_bias = torch.tensor(-10.0)

        # Apply LoRA
        lora_cfg = cfg.get("lora", {})
        if lora_cfg:
            self._apply_lora(lora_cfg)

        # Projection heads — created only when use_projection=True.
        if self.use_projection:
            self.image_proj = ProjectionHead(vision_dim, proj_dim)
            self.text_proj = ProjectionHead(text_dim, proj_dim)
        else:
            self.image_proj = None
            self.text_proj = None

        # Learnable logit scale + bias (initialized from SigLIP2's pretrained values)
        self.logit_scale = nn.Parameter(init_logit_scale)
        self.logit_bias = nn.Parameter(init_logit_bias)

        self._log_params()

    def _apply_lora(self, lora_cfg: dict[str, Any]) -> None:
        """Apply LoRA adapters to the backbone."""
        config = LoraConfig(
            r=lora_cfg.get("r", 16),
            lora_alpha=lora_cfg.get("alpha", 32),
            target_modules=lora_cfg.get("target_modules", ["q_proj", "v_proj"]),
            lora_dropout=lora_cfg.get("dropout", 0.05),
            bias="none",
        )
        self.backbone = get_peft_model(self.backbone, config)
        logger.info(f"LoRA applied: r={config.r}, alpha={config.lora_alpha}")

    def _log_params(self) -> None:
        """Log parameter counts."""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        logger.info(
            f"Parameters: {trainable:,} trainable / {total:,} total "
            f"({100 * trainable / total:.2f}%)"
        )

    @staticmethod
    def _to_pooled(outputs) -> torch.Tensor:
        """Extract pooled embedding tensor from a HuggingFace model output.

        SigLIP's get_image_features / get_text_features may return either a
        bare tensor (older HF) or a BaseModelOutputWithPooling (newer HF).
        """
        if isinstance(outputs, torch.Tensor):
            return outputs
        if hasattr(outputs, "pooler_output") and outputs.pooler_output is not None:
            return outputs.pooler_output
        if hasattr(outputs, "last_hidden_state"):
            # Fallback: mean-pool the last hidden state
            return outputs.last_hidden_state.mean(dim=1)
        raise TypeError(f"Cannot extract pooled embedding from {type(outputs)}")

    def encode_image(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """Encode images to normalized embeddings.

        Args:
            pixel_values: (B, 3, H, W) tensor.

        Returns:
            (B, D) L2-normalized embeddings where D=proj_dim if use_projection
            else D=vision_dim (1152 for SO400M).
        """
        outputs = self.backbone.get_image_features(pixel_values=pixel_values)
        pooled = self._to_pooled(outputs)
        if self.image_proj is not None:
            pooled = self.image_proj(pooled)
        return nn.functional.normalize(pooled, dim=-1)

    def encode_text(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode text to normalized embeddings (same dim rule as encode_image)."""
        kwargs = {"input_ids": input_ids}
        if attention_mask is not None:
            kwargs["attention_mask"] = attention_mask
        outputs = self.backbone.get_text_features(**kwargs)
        pooled = self._to_pooled(outputs)
        if self.text_proj is not None:
            pooled = self.text_proj(pooled)
        return nn.functional.normalize(pooled, dim=-1)

    def forward(
        self,
        pixel_values: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Forward pass: compute image/text embeddings and logits.

        Returns:
            Dict with keys: image_embeds, text_embeds, logits, logit_scale.
        """
        image_embeds = self.encode_image(pixel_values)
        text_embeds = self.encode_text(input_ids, attention_mask)

        # Sigmoid contrastive logits (SigLIP style)
        scale = self.logit_scale.exp()
        logits = image_embeds @ text_embeds.T * scale + self.logit_bias

        return {
            "image_embeds": image_embeds,
            "text_embeds": text_embeds,
            "logits": logits,
            "logit_scale": scale,
        }


def build_model(cfg: dict[str, Any], device: str = "cuda") -> DishcoveryModel:
    """Build model from config, optionally loading a checkpoint.

    Args:
        cfg: Full stage config.
        device: Target device.

    Returns:
        DishcoveryModel on device.
    """
    model = DishcoveryModel(cfg)

    # Load checkpoint if specified (Stage 2/3 resume)
    load_from = cfg.get("model", {}).get("load_from")
    if load_from:
        logger.info(f"Loading checkpoint: {load_from}")
        state = torch.load(load_from, map_location="cpu", weights_only=True)
        missing, unexpected = model.load_state_dict(state["model"], strict=False)
        if missing:
            logger.warning(f"Missing keys: {missing[:5]}...")
        if unexpected:
            logger.warning(f"Unexpected keys: {unexpected[:5]}...")
        logger.info("Checkpoint loaded successfully")

    model = model.to(device)

    # Gradient checkpointing
    # Note: with PEFT/LoRA, we must enable input grads so checkpointing
    # actually saves activations. Otherwise the forward pass still keeps
    # all intermediate tensors and OOMs.
    if cfg.get("training", {}).get("gradient_checkpointing", False):
        # PEFT helper if available, otherwise call on the base model
        if hasattr(model.backbone, "enable_input_require_grads"):
            model.backbone.enable_input_require_grads()
        # Use non-reentrant for PEFT compatibility (reentrant breaks with adapters)
        model.backbone.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        # Also disable use_cache (incompatible with checkpointing)
        if hasattr(model.backbone, "config"):
            model.backbone.config.use_cache = False
        logger.info("Gradient checkpointing enabled (non-reentrant, with input grads)")

    return model
