"""The in-memory shard reader must give exactly the batches the file reader gives, for the
training stream and for the dormant control's probe stream (D-038). The kill test rests on
every arm seeing the same tokens in the same order (D-016)."""

import numpy as np
import torch

from molting.config import DataConfig
from molting.data import build_stream
from molting.train import PROBE_STREAM_SEED_OFFSET
from tests.helpers import write_shards

SEQ, MICRO = 64, 8
TRAIN_SEED = 0
N_DRAWS = 600
PROBE_EVERY = 50  # a probe draw between training draws, as at a dormant molt


def _draws(cfg: DataConfig) -> list[tuple[torch.Tensor, torch.Tensor]]:
    train = build_stream(cfg, "train", seed=TRAIN_SEED)
    probe = build_stream(cfg, "train", seed=TRAIN_SEED + PROBE_STREAM_SEED_OFFSET)
    draws = []
    for i in range(N_DRAWS):
        draws.append(train.next_batch(MICRO))
        if i % PROBE_EVERY == 0:
            draws.append(probe.next_batch(MICRO))
    return draws


def test_in_memory_reader_gives_the_file_readers_batches(tmp_path):
    path = str(write_shards(tmp_path / "data"))
    from_files = _draws(DataConfig(path=path, seq_len=SEQ, in_memory=False))
    from_memory = _draws(DataConfig(path=path, seq_len=SEQ, in_memory=True))
    assert len(from_files) == N_DRAWS + N_DRAWS // PROBE_EVERY
    for (xf, yf), (xm, ym) in zip(from_files, from_memory, strict=True):
        assert torch.equal(xf, xm) and torch.equal(yf, ym)
    # Not vacuous: the draws differ from one another.
    assert len({x[0, 0].item() for x, _ in from_files}) > 1


def test_in_memory_streams_share_one_copy_and_the_file_reader_maps_files(tmp_path):
    path = str(write_shards(tmp_path / "data"))
    memory = DataConfig(path=path, seq_len=SEQ, in_memory=True)
    a, b = build_stream(memory, "train", seed=0), build_stream(memory, "train", seed=1)
    assert not any(isinstance(s, np.memmap) for s in a.shards)
    assert all(sa is sb for sa, sb in zip(a.shards, b.shards, strict=True))
    files = build_stream(DataConfig(path=path, seq_len=SEQ), "train", seed=0)
    assert all(isinstance(s, np.memmap) for s in files.shards)
