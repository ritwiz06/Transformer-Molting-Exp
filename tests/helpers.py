"""Shared builders for tests. Everything here runs on the CPU in well under a second."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from molting.config import PRESETS, ModelConfig, MoltConfig, TrainConfig
from molting.model import GPT
from molting.molt import Molter
from molting.optim import build_optimizer

TINY_VOCAB = PRESETS["tiny"]["vocab_size"]


def tiny_model(seed: int = 0, **overrides) -> GPT:
    torch.manual_seed(seed)
    return GPT(ModelConfig(**{**PRESETS["tiny"], **overrides}))


def random_tokens(batch: int = 2, seq: int = 16, seed: int = 0) -> torch.Tensor:
    g = torch.Generator()
    g.manual_seed(seed)
    return torch.randint(0, TINY_VOCAB, (batch, seq), generator=g)


def model_opt_molter(target: str = "mlp", total_steps: int = 100, **molt_kw):
    """A tiny model after one optimizer step (so AdamW has state to clear) and a Molter."""
    model = tiny_model()
    opt = build_optimizer(model, TrainConfig(), "cpu")
    x = random_tokens()
    _, loss = model(x, x)
    loss.backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
    cfg = MoltConfig(target=target, every=10, **molt_kw)
    return model, opt, Molter(model, opt, cfg, total_steps=total_steps, seed=0)


def snapshot(model: GPT) -> dict[str, torch.Tensor]:
    return {name: p.detach().clone() for name, p in model.named_parameters()}


def write_shards(
    path: Path, train_lengths: tuple[int, ...] = (3000, 5000, 4000), val_length: int = 4000
) -> Path:
    """Tiny train and val shards plus meta.json, in the format molting.prepare_data writes.
    Shards of different lengths make the length-weighted shard choice matter."""
    path.mkdir(parents=True)
    rng = np.random.default_rng(0)
    for i, n in enumerate(train_lengths):
        rng.integers(0, TINY_VOCAB, size=n, dtype=np.uint16).tofile(path / f"train_{i:04d}.bin")
    rng.integers(0, TINY_VOCAB, size=val_length, dtype=np.uint16).tofile(path / "val_0000.bin")
    meta = {
        "vocab_size": TINY_VOCAB,
        "train_tokens": sum(train_lengths),
        "val_tokens": val_length,
        "train_shards": len(train_lengths),
    }
    (path / "meta.json").write_text(json.dumps(meta))
    return path
