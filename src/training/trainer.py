"""Main training loop for all 3 stages.

Includes resilient checkpoint/resume:
- Saves stage{N}_latest.pt every epoch and every N optimizer steps
- Saves stage{N}_best.pt when val improves
- Restores epoch counter, best_val_loss, RNG state on resume
- Handles SIGTERM/SIGINT to save state before exiting
"""

from __future__ import annotations

import logging
import random
import signal
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import math
import os

from torch.amp import autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.training.ema import ModelEMA
from src.training.loss import SigmoidContrastiveLoss

logger = logging.getLogger(__name__)


def build_optimizer(model: nn.Module, cfg: dict[str, Any]) -> AdamW:
    """Build AdamW optimizer with per-module learning rates."""
    opt_cfg = cfg["optimizer"]
    lr_backbone = opt_cfg["lr_backbone"]
    lr_proj = opt_cfg["lr_projection"]
    wd = opt_cfg.get("weight_decay", 0.05)

    backbone_params = []
    proj_params = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "image_proj" in name or "text_proj" in name or "logit" in name:
            proj_params.append(param)
        else:
            backbone_params.append(param)

    param_groups = [
        {"params": backbone_params, "lr": lr_backbone, "weight_decay": wd},
        {"params": proj_params, "lr": lr_proj, "weight_decay": 0.0},
    ]

    logger.info(
        f"Optimizer: {len(backbone_params)} backbone params (lr={lr_backbone}), "
        f"{len(proj_params)} projection params (lr={lr_proj})"
    )
    return AdamW(param_groups)


def build_scheduler(
    optimizer: AdamW,
    cfg: dict[str, Any],
    total_steps: int,
):
    """Build a combined warmup + cosine scheduler.

    Uses LambdaLR with a closure that computes the LR multiplier each step
    from scratch based on `base_lrs`. This avoids PyTorch's CosineAnnealingLR
    relative-update trap where get_lr() reads pg["lr"] instead of base_lrs.

    Returns:
        (scheduler, warmup_steps)
    """
    sched_cfg = cfg["scheduler"]
    name = sched_cfg["name"]
    warmup_ratio = sched_cfg.get("warmup_ratio", 0.1)
    warmup_steps = max(1, int(total_steps * warmup_ratio))
    decay_steps = max(1, total_steps - warmup_steps)
    num_restarts = sched_cfg.get("num_restarts", 0) if name == "cosine_with_restarts" else 0

    def lr_lambda(step: int) -> float:
        """Returns multiplier in [0, 1] for the base LR at this step."""
        # Linear warmup
        if step < warmup_steps:
            return (step + 1) / warmup_steps

        # Cosine decay (optionally with restarts)
        progress = (step - warmup_steps) / decay_steps  # in [0, 1]
        if num_restarts > 0:
            cycle_len = 1.0 / (num_restarts + 1)
            progress = (progress % cycle_len) / cycle_len
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = LambdaLR(optimizer, lr_lambda=lr_lambda)
    return scheduler, warmup_steps


def _gather_rng_state() -> dict:
    """Snapshot all RNG state for exact reproducibility on resume."""
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def _restore_rng_state(state: dict) -> None:
    """Restore RNG state from a saved snapshot."""
    if state is None:
        return
    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "torch" in state:
        torch.set_rng_state(state["torch"])
    if state.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


class Trainer:
    """Resilient training loop for one stage.

    Features:
        - bf16 mixed precision, gradient accumulation, gradient clipping
        - Warmup + cosine scheduling
        - EMA tracking (Stage 3)
        - Resilient checkpointing: latest + best + mid-epoch + signal handler
        - Wandb logging with timestamped run name
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        cfg: dict[str, Any],
        stage: int = 1,
        device: str = "cuda",
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.cfg = cfg
        self.stage = stage
        self.device = device

        train_cfg = cfg["training"]
        self.epochs = train_cfg["epochs"]
        self.grad_accum = train_cfg["gradient_accumulation_steps"]
        self.max_grad_norm = cfg["optimizer"].get("max_grad_norm", 1.0)
        self.precision = train_cfg.get("precision", "bf16")

        # How often (in optimizer steps) to checkpoint mid-epoch
        self.mid_epoch_save_every = train_cfg.get("mid_epoch_save_every", 500)

        # Loss
        loss_cfg = cfg.get("loss", {})
        self.criterion = SigmoidContrastiveLoss(
            label_smoothing=loss_cfg.get("label_smoothing", 0.0)
        )

        # Optimizer + scheduler (LambdaLR handles warmup + cosine in one call)
        total_steps = max(1, len(train_loader) * self.epochs // self.grad_accum)
        self.optimizer = build_optimizer(model, cfg)
        self.scheduler, self.warmup_steps = build_scheduler(
            self.optimizer, cfg, total_steps
        )
        logger.info(
            f"Schedule: total_optim_steps={total_steps}, "
            f"warmup_steps={self.warmup_steps} "
            f"({100 * self.warmup_steps / total_steps:.1f}%), "
            f"lr_backbone={cfg['optimizer']['lr_backbone']}, "
            f"lr_projection={cfg['optimizer']['lr_projection']}, "
            f"weight_decay={cfg['optimizer'].get('weight_decay', 0.05)}"
        )

        # EMA (Stage 3)
        ema_cfg = cfg.get("ema", {})
        self.ema = None
        if ema_cfg.get("enabled", False):
            self.ema = ModelEMA(model, decay=ema_cfg.get("decay", 0.999))

        # Checkpointing
        self.checkpoint_dir = Path("checkpoints")
        self.checkpoint_dir.mkdir(exist_ok=True)
        self.best_val_loss = float("inf")

        # Tracking
        self.global_step = 0
        self.start_epoch = 0
        self.wandb_run = None
        self._stop_requested = False

        # Install signal handlers for graceful shutdown
        self._install_signal_handlers()

    # -------- signal handling --------

    def _install_signal_handlers(self) -> None:
        """Catch SIGTERM/SIGINT in the MAIN process so we can save state.

        We use os.getpid() to verify we're not in a forked DataLoader worker;
        installing signal handlers in workers breaks PyTorch's worker management
        and causes the train loop to hang.
        """
        self._main_pid = os.getpid()

        def handler(signum, frame):
            # Only act in the main process — workers should ignore these
            if os.getpid() != self._main_pid:
                return
            sig = signal.Signals(signum).name
            logger.warning(
                f"Received {sig} — will save checkpoint and stop after this step."
            )
            self._stop_requested = True

        signal.signal(signal.SIGINT, handler)
        signal.signal(signal.SIGTERM, handler)

    # -------- wandb --------

    def _init_wandb(self, resume_id: str | None = None) -> None:
        """Initialize wandb logging with a unique timestamped run name."""
        try:
            import wandb
            run_name = (
                resume_id
                or f"stage{self.stage}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            )
            self.wandb_run = wandb.init(
                project="dishcovery-mission-ii",
                name=run_name,
                id=run_name,
                config=self.cfg,
                resume="allow",
            )
        except Exception as e:
            logger.warning(f"Failed to init wandb: {e}. Continuing without logging.")

    def _log(self, metrics: dict[str, float], step: int) -> None:
        if self.wandb_run:
            import wandb
            wandb.log(metrics, step=step)

    # -------- LR warmup --------
    # Now handled by LambdaLR (combined warmup + cosine in build_scheduler).
    # Just call self.scheduler.step() after every optimizer.step().

    # -------- checkpointing --------

    def _build_state(
        self,
        epoch: int,
        val_loss: float | None = None,
    ) -> dict:
        """Snapshot full training state for resume."""
        state = {
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "global_step": self.global_step,
            "epoch": epoch,
            "best_val_loss": self.best_val_loss,
            "stage": self.stage,
            "config": self.cfg,
            "rng_state": _gather_rng_state(),
            "wandb_run_name": (
                self.wandb_run.name if self.wandb_run else None
            ),
        }
        if val_loss is not None:
            state["val_loss"] = val_loss
        if self.ema is not None:
            state["ema"] = self.ema.state_dict()
        return state

    def _save_checkpoint(
        self,
        name: str,
        epoch: int,
        val_loss: float | None = None,
    ) -> None:
        """Atomically save a checkpoint (write to .tmp, then rename)."""
        state = self._build_state(epoch, val_loss)
        path = self.checkpoint_dir / name
        tmp = path.with_suffix(path.suffix + ".tmp")
        torch.save(state, tmp)
        tmp.replace(path)
        logger.info(f"Saved checkpoint: {path}")

    def load_checkpoint(self, name: str = None) -> str | None:
        """Load checkpoint state. Returns wandb_run_name if present.

        Defaults to loading stage{N}_latest.pt — the most recent state,
        not the best (use _best.pt only for inference).
        """
        if name is None:
            name = f"stage{self.stage}_latest.pt"
        path = self.checkpoint_dir / name
        if not path.exists():
            logger.warning(f"No checkpoint found at {path}")
            return None

        logger.info(f"Loading checkpoint: {path}")
        state = torch.load(path, map_location="cpu", weights_only=False)

        # Model — strict=False to allow LoRA/projection adapter changes
        missing, unexpected = self.model.load_state_dict(state["model"], strict=False)
        if missing:
            logger.warning(f"Missing keys: {len(missing)} (first: {missing[:3]})")
        if unexpected:
            logger.warning(f"Unexpected keys: {len(unexpected)} (first: {unexpected[:3]})")

        # Optimizer + scheduler
        self.optimizer.load_state_dict(state["optimizer"])
        self.scheduler.load_state_dict(state["scheduler"])

        # Counters
        self.global_step = state.get("global_step", 0)
        self.start_epoch = state.get("epoch", 0)
        self.best_val_loss = state.get("best_val_loss", float("inf"))

        # EMA
        if self.ema is not None and "ema" in state:
            self.ema.load_state_dict(state["ema"])

        # RNG
        _restore_rng_state(state.get("rng_state"))

        logger.info(
            f"Resumed at epoch={self.start_epoch}, step={self.global_step}, "
            f"best_val={self.best_val_loss:.4f}"
        )
        return state.get("wandb_run_name")

    # -------- validation --------

    @torch.no_grad()
    def validate(self) -> float:
        """Run validation and return average loss."""
        self.model.eval()
        total_loss = 0.0
        n_batches = 0

        for batch in self.val_loader:
            pixel_values = batch["pixel_values"].to(self.device)
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch.get("attention_mask")
            if attention_mask is not None:
                attention_mask = attention_mask.to(self.device)

            with autocast("cuda", dtype=torch.bfloat16):
                outputs = self.model(pixel_values, input_ids, attention_mask)
                loss = self.criterion(outputs["logits"])

            total_loss += loss.item()
            n_batches += 1

        self.model.train()
        return total_loss / max(1, n_batches)

    # -------- training --------

    def train(self, resume_run_name: str | None = None) -> None:
        """Run the full training loop, optionally resuming from start_epoch."""
        self._init_wandb(resume_id=resume_run_name)
        self.model.train()

        logger.info(
            f"=== Stage {self.stage} Training ===\n"
            f"Epochs: {self.start_epoch} -> {self.epochs}, "
            f"Batch: {self.cfg['training']['batch_size']}, "
            f"Grad accum: {self.grad_accum}, "
            f"Effective batch: {self.cfg['training']['batch_size'] * self.grad_accum}, "
            f"Mid-epoch save every: {self.mid_epoch_save_every} steps"
        )

        for epoch in range(self.start_epoch, self.epochs):
            epoch_loss = 0.0
            epoch_start = time.time()
            self.optimizer.zero_grad()

            pbar = tqdm(
                enumerate(self.train_loader),
                total=len(self.train_loader),
                desc=f"Epoch {epoch+1}/{self.epochs}",
                unit="batch",
                dynamic_ncols=True,
            )
            for batch_idx, batch in pbar:
                if self._stop_requested:
                    break

                pixel_values = batch["pixel_values"].to(self.device)
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch.get("attention_mask")
                if attention_mask is not None:
                    attention_mask = attention_mask.to(self.device)

                with autocast("cuda", dtype=torch.bfloat16):
                    outputs = self.model(pixel_values, input_ids, attention_mask)
                    loss = self.criterion(outputs["logits"])
                    loss = loss / self.grad_accum

                loss.backward()
                cur_loss = loss.item() * self.grad_accum
                epoch_loss += cur_loss

                # Update progress bar with current loss + LR
                pbar.set_postfix(
                    loss=f"{cur_loss:.4f}",
                    lr=f"{self.optimizer.param_groups[0]['lr']:.2e}",
                    scale=f"{outputs['logit_scale'].item():.1f}",
                )

                # Optimizer step at accumulation boundary
                if (batch_idx + 1) % self.grad_accum == 0:
                    nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.max_grad_norm
                    )
                    self.optimizer.step()
                    self.optimizer.zero_grad()

                    # LambdaLR handles both warmup and cosine — step every time
                    self.scheduler.step()

                    if self.ema is not None:
                        self.ema.update(self.model)

                    self.global_step += 1

                    # Periodic logging (also print to console at log boundary)
                    if self.global_step % 10 == 0:
                        lr_lora = self.optimizer.param_groups[0]["lr"]
                        lr_proj = self.optimizer.param_groups[1]["lr"]
                        scale = outputs["logit_scale"].item()
                        cur_loss = loss.item() * self.grad_accum
                        if self.global_step % 50 == 0:
                            logger.info(
                                f"step {self.global_step:>6} | epoch {epoch+1} | "
                                f"loss {cur_loss:.4f} | "
                                f"lr_lora {lr_lora:.2e} | lr_proj {lr_proj:.2e} | "
                                f"logit_scale {scale:.2f}"
                            )
                        self._log(
                            {
                                "train/loss": cur_loss,
                                "train/lr_lora": lr_lora,
                                "train/lr_proj": lr_proj,
                                "train/logit_scale": scale,
                                "train/epoch": epoch + batch_idx / len(self.train_loader),
                            },
                            self.global_step,
                        )

                    # Mid-epoch checkpoint
                    if (
                        self.mid_epoch_save_every > 0
                        and self.global_step % self.mid_epoch_save_every == 0
                    ):
                        self._save_checkpoint(
                            f"stage{self.stage}_latest.pt",
                            epoch=epoch,  # still in this epoch — restart will rerun it
                        )

            # If stopped mid-epoch, save latest and exit
            if self._stop_requested:
                logger.warning("Stop requested — saving latest checkpoint and exiting.")
                self._save_checkpoint(
                    f"stage{self.stage}_latest.pt", epoch=epoch
                )
                break

            # Epoch summary
            epoch_time = time.time() - epoch_start
            avg_train_loss = epoch_loss / len(self.train_loader)
            val_loss = self.validate()

            logger.info(
                f"Epoch {epoch + 1}/{self.epochs} | "
                f"Train loss: {avg_train_loss:.4f} | "
                f"Val loss: {val_loss:.4f} | "
                f"Time: {epoch_time:.0f}s"
            )
            self._log(
                {
                    "epoch/train_loss": avg_train_loss,
                    "epoch/val_loss": val_loss,
                    "epoch/time_s": epoch_time,
                },
                self.global_step,
            )

            # Save best
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self._save_checkpoint(
                    f"stage{self.stage}_best.pt", epoch=epoch + 1, val_loss=val_loss
                )

            # Save latest (epoch+1 means "next epoch to run on resume")
            self._save_checkpoint(
                f"stage{self.stage}_latest.pt", epoch=epoch + 1, val_loss=val_loss
            )

        # Save final EMA model
        if self.ema is not None and not self._stop_requested:
            ema_state = self._build_state(epoch=self.epochs, val_loss=None)
            ema_state["model"] = self.ema.state_dict()
            path = self.checkpoint_dir / f"stage{self.stage}_ema.pt"
            tmp = path.with_suffix(path.suffix + ".tmp")
            torch.save(ema_state, tmp)
            tmp.replace(path)
            logger.info(f"Saved EMA checkpoint: {path}")

        logger.info(
            f"=== Stage {self.stage} {'Stopped' if self._stop_requested else 'Complete'} ===\n"
            f"Best val loss: {self.best_val_loss:.4f}"
        )

        if self.wandb_run:
            import wandb
            wandb.finish()
