"""Config loading and merging utilities."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML config file and return as a nested dict."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config not found: {path}")
    with open(path) as f:
        cfg = yaml.safe_load(f)
    return cfg or {}


def merge_configs(base: dict, override: dict) -> dict:
    """Deep-merge override into base (override wins)."""
    result = copy.deepcopy(base)
    for k, v in override.items():
        if k in result and isinstance(result[k], dict) and isinstance(v, dict):
            result[k] = merge_configs(result[k], v)
        else:
            result[k] = copy.deepcopy(v)
    return result


def load_stage_config(stage: int, config_dir: str = "configs") -> dict[str, Any]:
    """Load a stage config merged with the base data config."""
    data_cfg = load_config(Path(config_dir) / "data.yaml")
    stage_cfg = load_config(Path(config_dir) / f"stage{stage}.yaml")
    return merge_configs(data_cfg, stage_cfg)
