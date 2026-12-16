"""Token streams.

``ShardStream`` reads tokenized shards written by ``molting.prepare_data``: flat uint16
files named ``{split}_{index:04d}.bin`` plus a ``meta.json``. Each batch is a set of
random fixed-length windows (sampling with replacement, weighted by shard length). This
keeps the loader simple, seedable and resumable. The price is that some text is seen more
than once: drawing 2.5B tokens from the 10B-token pool covers roughly 1 - e^(-0.25) = 22%
of the pool, and about 12% of the draws land on text already seen. Every arm sees the
same draws (same seed), so the comparison between arms is unaffected; a larger pool
lowers the repeat rate (docs/DECISIONS.md, D-014).

``SyntheticStream`` produces tokens from a fixed random Markov chain with copied spans, so
both in-weights statistics and in-context copying are learnable. It exists for tests and
CPU smoke runs and needs no downloads.
"""

from __future__ import annotations

import functools
import json
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import torch

from molting.config import DataConfig


class TokenStream(Protocol):
    vocab_size: int

    def next_batch(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]: ...
    def state_dict(self) -> dict[str, Any]: ...
    def load_state_dict(self, state: dict[str, Any]) -> None: ...


def _rng_state(rng: np.random.Generator) -> str:
    # Stored as JSON text: the 128-bit PCG64 state is a Python int, and a plain string
    # round-trips through torch.load(weights_only=True) without special handling.
    return json.dumps(rng.bit_generator.state)


def _set_rng_state(rng: np.random.Generator, state: str) -> None:
    rng.bit_generator.state = json.loads(state)


def read_meta(path: str | Path) -> dict[str, Any]:
    meta_path = Path(path) / "meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"{meta_path} not found; run `python -m molting.prepare_data`")
    return json.loads(meta_path.read_text())


@functools.cache
def _load_shard(file: Path) -> np.ndarray:
    """A whole shard read into RAM, once per process, so every stream over the same files
    shares one read-only copy (the training stream and the dormant probe stream, D-038)."""
    shard = np.fromfile(file, dtype=np.uint16)
    shard.setflags(write=False)
    return shard


class ShardStream:
    def __init__(
        self, path: str | Path, split: str, seq_len: int, seed: int, in_memory: bool = False
    ) -> None:
        files = sorted(Path(path).glob(f"{split}_*.bin"))
        if not files:
            raise FileNotFoundError(f"no {split}_*.bin shards in {path}")
        self.vocab_size = int(read_meta(path)["vocab_size"])
        self.seq_len = seq_len
        if in_memory:
            shards = [_load_shard(f.resolve()) for f in files]
        else:
            shards = [np.memmap(f, dtype=np.uint16, mode="r") for f in files]
        self.shards = [s for s in shards if len(s) > seq_len + 1]
        if not self.shards:
            raise ValueError(f"all {split} shards in {path} are shorter than seq_len + 1")
        self.max_start = np.array([len(s) - seq_len - 1 for s in self.shards], dtype=np.int64)
        self.weights = self.max_start / self.max_start.sum()
        self.rng = np.random.default_rng(seed)

    def next_batch(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        shard_ids = self.rng.choice(len(self.shards), size=batch_size, p=self.weights)
        rows = []
        for sid in shard_ids:
            start = int(self.rng.integers(0, self.max_start[sid] + 1))
            rows.append(self.shards[sid][start : start + self.seq_len + 1])
        buf = torch.from_numpy(np.stack(rows).astype(np.int64))
        return buf[:, :-1], buf[:, 1:]

    def state_dict(self) -> dict[str, Any]:
        return {"rng": _rng_state(self.rng)}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        _set_rng_state(self.rng, state["rng"])


class SyntheticStream:
    CHAIN_SEED = 1234  # the chain is shared by every split and run seed

    def __init__(self, vocab_size: int, seq_len: int, seed: int, branching: int = 4) -> None:
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        chain_rng = np.random.default_rng(self.CHAIN_SEED)
        self.next_tokens = chain_rng.integers(0, vocab_size, size=(vocab_size, branching))
        self.branching = branching
        self.rng = np.random.default_rng(seed)

    def next_batch(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        n = self.seq_len + 1
        seqs = np.empty((batch_size, n), dtype=np.int64)
        cur = self.rng.integers(0, self.vocab_size, size=batch_size)
        for t in range(n):
            seqs[:, t] = cur
            choice = self.rng.integers(0, self.branching, size=batch_size)
            cur = self.next_tokens[cur, choice]
        # Every other row repeats its first half, so induction (copying) pays off.
        half = n // 2
        seqs[::2, half : 2 * half] = seqs[::2, :half]
        buf = torch.from_numpy(seqs)
        return buf[:, :-1], buf[:, 1:]

    def state_dict(self) -> dict[str, Any]:
        return {"rng": _rng_state(self.rng)}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        _set_rng_state(self.rng, state["rng"])


def build_stream(cfg: DataConfig, split: str, seed: int) -> TokenStream:
    if cfg.source == "shards":
        return ShardStream(cfg.path, split, cfg.seq_len, seed, cfg.in_memory)
    if cfg.source == "synthetic":
        # Different seeds per split keep train and val samples distinct.
        offset = {"train": 0, "val": 10_000}[split]
        return SyntheticStream(cfg.synthetic_vocab, cfg.seq_len, seed + offset)
    raise ValueError(f"unknown data source {cfg.source!r}")


def fixed_batches(
    cfg: DataConfig, split: str, n_batches: int, batch_size: int, seed: int = 0
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """A fixed list of batches, identical across runs that share ``seed``. Used for
    validation so every arm is scored on exactly the same tokens."""
    stream = build_stream(cfg, split, seed=seed)
    return [stream.next_batch(batch_size) for _ in range(max(1, n_batches))]
