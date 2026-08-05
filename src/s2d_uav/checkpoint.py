from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn

from .config import ProjectConfig
from .utils import atomic_torch_save


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    config: ProjectConfig,
    *,
    epoch: int,
    global_step: int,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any = None,
    metrics: dict[str, float] | None = None,
) -> None:
    payload: dict[str, Any] = {
        "format_version": 1,
        "model": model.state_dict(),
        "config": config.to_dict(),
        "epoch": epoch,
        "global_step": global_step,
        "metrics": metrics or {},
        "torch_version": torch.__version__,
    }
    if optimizer is not None:
        payload["optimizer"] = optimizer.state_dict()
    if scheduler is not None:
        payload["scheduler"] = scheduler.state_dict()
    atomic_torch_save(payload, path)


def load_checkpoint(
    path: str | Path,
    model: nn.Module,
    *,
    map_location: str | torch.device = "cpu",
    strict: bool = True,
) -> dict[str, Any]:
    payload = torch.load(path, map_location=map_location, weights_only=False)
    if payload.get("format_version") != 1:
        raise ValueError(f"Unsupported checkpoint format: {payload.get('format_version')}")
    model.load_state_dict(payload["model"], strict=strict)
    return payload
