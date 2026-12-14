"""Optimizer construction and learning-rate schedules.

Parameters are grouped by (kind, layer), for example ("mlp", 3). Every group is
homogeneous: norm groups hold only 1-D weights (no weight decay); all other groups hold
only matrices (weight decay). The grouping also makes optimizer state easy to inspect
per component when analysing molts.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import torch

from molting.config import TrainConfig
from molting.model import GPT, ParamInfo


def build_optimizer(
    model: GPT,
    cfg: TrainConfig,
    device_type: str,
    include: Callable[[ParamInfo], bool] | None = None,
) -> torch.optim.AdamW:
    """AdamW with one param group per (kind, layer).

    ``include`` filters parameters (used by transplanting to leave frozen parts out of
    the optimizer). Parameters with ``requires_grad=False`` are always left out.
    """
    groups: dict[tuple[str, int | None], dict] = {}
    for info, p in model.param_infos():
        if not p.requires_grad or (include is not None and not include(info)):
            continue
        key = (info.kind, info.layer)
        if key not in groups:
            groups[key] = {
                "params": [],
                "kind": info.kind,
                "layer": info.layer,
                "weight_decay": 0.0 if info.kind == "norm" else cfg.weight_decay,
                "lr": cfg.lr,
            }
        groups[key]["params"].append(p)
    if not groups:
        raise ValueError("no trainable parameters were selected")
    return torch.optim.AdamW(
        list(groups.values()),
        lr=cfg.lr,
        betas=(cfg.beta1, cfg.beta2),
        fused=(device_type == "cuda"),
    )


def lr_at(step: int, total_steps: int, cfg: TrainConfig) -> float:
    """Base learning rate at ``step``.

    "wsd": linear warmup, constant, then linear decay over the final ``decay_frac`` of
    steps. The decay window lines up with the molting grow-out phase by default, so the
    model's final knowledge is regrown while the LR anneals.
    "cosine": linear warmup, then cosine decay to ``min_lr_frac * lr``.
    """
    min_lr = cfg.lr * cfg.min_lr_frac
    if step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / cfg.warmup_steps
    if cfg.schedule == "cosine":
        progress = (step - cfg.warmup_steps) / max(1, total_steps - cfg.warmup_steps)
        return min_lr + 0.5 * (cfg.lr - min_lr) * (1.0 + math.cos(math.pi * min(1.0, progress)))
    if cfg.schedule == "wsd":
        decay_start = int((1.0 - cfg.decay_frac) * total_steps)
        if step < decay_start:
            return cfg.lr
        progress = (step - decay_start) / max(1, total_steps - decay_start)
        return min_lr + (cfg.lr - min_lr) * (1.0 - min(1.0, progress))
    raise ValueError(f"unknown schedule {cfg.schedule!r}")


def set_lr(optimizer: torch.optim.Optimizer, lr: float) -> None:
    """Set every group's LR. Post-molt rewarm is applied per entry by the Molter, not
    through group LRs, so all groups always share the schedule's LR."""
    for group in optimizer.param_groups:
        group["lr"] = lr
