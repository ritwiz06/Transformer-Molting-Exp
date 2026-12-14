"""Device, precision and seeding helpers shared by every entry point."""

from __future__ import annotations

import contextlib
import random
import zlib

import numpy as np
import torch


def resolve_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def autocast_context(
    device: torch.device, dtype: str = "auto"
) -> contextlib.AbstractContextManager:
    """bf16 autocast on CUDA by default; full fp32 elsewhere (MPS bf16 support varies)."""
    use_bf16 = dtype == "bf16" or (dtype == "auto" and device.type == "cuda")
    if dtype not in ("auto", "bf16", "fp32"):
        raise ValueError(f"unknown dtype {dtype!r}")
    if use_bf16:
        return torch.autocast(device_type=device.type, dtype=torch.bfloat16)
    return contextlib.nullcontext()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def seeded_generator(seed: int) -> torch.Generator:
    g = torch.Generator()
    g.manual_seed(seed)
    return g


def derived_generator(seed: int, purpose: str, index: int = 0) -> torch.Generator:
    """A CPU generator for one named use of randomness.

    Mixing (seed, purpose, index) through NumPy's SeedSequence gives unrelated streams for
    different purposes. Simple arithmetic such as ``seed + 7`` can collide: with seed 0, a
    transplant's re-initialization would have reproduced exactly the MLP weights of the
    7th molt, which the molted core had already trained against.
    """
    entropy = [seed, zlib.crc32(purpose.encode("utf-8")), index]
    state = np.random.SeedSequence(entropy).generate_state(1, dtype=np.uint64)[0]
    g = torch.Generator()
    g.manual_seed(int(state))
    return g


def configure_backends(device: torch.device) -> None:
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
