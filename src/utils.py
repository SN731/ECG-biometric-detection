"""Shared utilities for seeding, CPU threading, YAML config, and checkpointing."""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
import yaml


def set_seed(seed: int = 42) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device: str = "cpu") -> torch.device:
    """Resolve PyTorch execution device (`cpu`, `cuda`, or `auto`)."""
    req = str(device).strip().lower()
    if req == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if req.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested (--device cuda) but CUDA is unavailable.")
        return torch.device(req)
    return torch.device("cpu")


def configure_cpu(num_threads: int = 4) -> int:
    """Configure sensible PyTorch CPU threads for an Intel i5-1235U laptop."""
    max_cpus = os.cpu_count() or 4
    threads = max(1, min(int(num_threads), max_cpus))
    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        # Interop threads can only be set once before parallel work starts.
        pass
    return threads


def load_config(config_path: str | Path) -> Dict[str, Any]:
    """Load YAML experiment configuration."""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def count_parameters(model: torch.nn.Module) -> Dict[str, int]:
    """Return total and trainable parameter counts for a PyTorch model."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": int(total), "trainable": int(trainable)}


def save_checkpoint(
    path: Path,
    epoch: int,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[Any],
    best_metric: float,
    history: list[dict],
    config: Dict[str, Any],
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    """Save training state to disk so interrupted CPU runs can resume cleanly."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "epoch": int(epoch),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "best_metric": float(best_metric),
        "history": history,
        "config": config,
        "extra": extra or {},
    }
    torch.save(payload, str(path))


def load_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    map_location: str | torch.device = "cpu",
) -> Dict[str, Any]:
    """Restore model and optional optimizer/scheduler state from a checkpoint."""
    ckpt = torch.load(str(path), map_location=map_location, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    if optimizer is not None and ckpt.get("optimizer_state_dict") is not None:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    if scheduler is not None and ckpt.get("scheduler_state_dict") is not None:
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
    return ckpt
