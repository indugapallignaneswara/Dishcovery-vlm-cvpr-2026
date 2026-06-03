"""CLI entry point for training: python -m src.training.train --config ... --stage ..."""

from __future__ import annotations

import argparse
import logging

import torch

from src.utils.config import load_stage_config
from src.utils.seed import set_seed
from src.models.siglip_lora import build_model
from src.data.loader import build_dataloaders
from src.training.trainer import Trainer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Dishcovery model")
    parser.add_argument("--config", type=str, required=True, help="Stage config path")
    parser.add_argument("--stage", type=int, required=True, choices=[1, 2, 3])
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from stage{N}_latest.pt (most recent state, not best)",
    )
    parser.add_argument(
        "--resume-from",
        type=str,
        default=None,
        help="Resume from a specific checkpoint path under checkpoints/",
    )
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    cfg = load_stage_config(args.stage)
    seed = cfg.get("seed", 42)
    set_seed(seed)

    logger.info(f"Starting Stage {args.stage} training")
    logger.info(f"Device: {args.device}, CUDA: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        logger.info(f"GPU: {torch.cuda.get_device_name()}")
        props = torch.cuda.get_device_properties(0)
        logger.info(f"VRAM: {props.total_memory / 1e9:.1f} GB")

    # Performance settings
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("medium")

    # Build components
    model = build_model(cfg, args.device)

    if cfg.get("training", {}).get("compile", False):
        logger.info("Compiling model with torch.compile...")
        model = torch.compile(model, mode="reduce-overhead")

    train_loader, val_loader = build_dataloaders(cfg, stage=args.stage)

    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        cfg=cfg,
        stage=args.stage,
        device=args.device,
    )

    # Resume if requested. The trainer is responsible for restoring everything.
    resume_run_name = None
    if args.resume or args.resume_from:
        ckpt_name = args.resume_from or f"stage{args.stage}_latest.pt"
        resume_run_name = trainer.load_checkpoint(name=ckpt_name)

    trainer.train(resume_run_name=resume_run_name)


if __name__ == "__main__":
    main()
