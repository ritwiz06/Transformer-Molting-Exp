"""The data step must end on its own, once its files are written or after an error
(D-030, D-034).

With pyarrow 26, a process that stops reading a streamed dataset before its end can hang
forever in Arrow's thread-pool destructor at interpreter exit. ``prepare_data`` always
stops early (at ``--max_tokens``), and smoke run attempts 1 and 2 both hung this way.
The test runs the real entry point, ``python -m molting.prepare_data``, on a local
parquet file. ``datasets.load_dataset`` is pointed at that file and the tokenizer is
replaced by a byte-level one, so the test needs no network.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")
pytest.importorskip("datasets")
pytest.importorskip("tiktoken")

# Small row groups and an early stop made 9 of 10 unfixed runs hang in the reproduction,
# so three runs miss the hang only about once in a thousand.
ROW_GROUPS, ROWS_PER_GROUP, RUNS = 8, 1000, 3
EXIT_TIMEOUT_S = 30
MAX_TOKENS = VAL_TOKENS = 1000  # a few documents each, far short of the 8,000 in the file
INDUCED_FAILURE = "induced failure in the data step"
FAIL_AT_BATCH = 3  # one document per batch, so the stream is already running

DRIVER = f"""
import runpy
import sys

import datasets
import tiktoken

parquet, fail_at = sys.argv.pop(1), int(sys.argv.pop(1))


class ByteEncoding:
    eot_token, n_vocab = 0, 256

    def __init__(self):
        self.calls = 0

    def encode_ordinary_batch(self, texts, num_threads):
        self.calls += 1
        if self.calls == fail_at:
            raise RuntimeError({INDUCED_FAILURE!r})
        return [list(text.encode()) for text in texts]


load = datasets.load_dataset
datasets.load_dataset = lambda *args, **kwargs: load(
    "parquet", data_files=parquet, split="train", streaming=True
)
tiktoken.get_encoding = lambda name: ByteEncoding()
runpy.run_module("molting.prepare_data", run_name="__main__", alter_sys=True)
"""


def _write_parquet(path: Path) -> None:
    text = "mot hai ba bon nam sau bay tam chin muoi " * 20
    schema = pa.schema([("text", pa.string())])
    with pq.ParquetWriter(path, schema) as writer:
        for group in range(ROW_GROUPS):
            rows = [f"{group}-{i} {text}" for i in range(ROWS_PER_GROUP)]
            writer.write_table(pa.table({"text": rows}, schema=schema))


def _run_data_step(
    parquet: Path, out: Path, hf_home: Path, fail_at: int = 0
) -> subprocess.CompletedProcess[str]:
    """Run the data step as a program; fail the test if it does not exit in time.
    ``fail_at`` makes the tokenizer raise on that batch (0: never)."""
    args = [sys.executable, "-c", DRIVER, str(parquet), str(fail_at), "--preset", "fineweb2-vie"]
    args += ["--out", str(out), "--max_tokens", str(MAX_TOKENS)]
    args += ["--val_tokens", str(VAL_TOKENS), "--docs_per_batch", "1"]
    env = {**os.environ, "HF_HOME": str(hf_home), "HF_HUB_OFFLINE": "1"}
    env["HF_DATASETS_OFFLINE"] = "1"
    try:
        return subprocess.run(args, env=env, capture_output=True, text=True, timeout=EXIT_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        pytest.fail(f"the data step did not exit within {EXIT_TIMEOUT_S} s after stopping early")


def test_data_step_exits_on_its_own_and_leaves_complete_files(tmp_path: Path) -> None:
    parquet = tmp_path / "docs.parquet"
    _write_parquet(parquet)
    for run in range(RUNS):
        out = tmp_path / f"out_{run}"
        result = _run_data_step(parquet, out, tmp_path / "hf")
        assert result.returncode == 0, result.stderr
        assert f"wrote {out}" in result.stdout

        meta = json.loads((out / "meta.json").read_text())
        val = np.fromfile(out / "val_0000.bin", dtype=np.uint16)
        assert len(val) == meta["val_tokens"] >= VAL_TOKENS
        assert val[0] == meta["eot_token"]
        train = sorted(out.glob("train_*.bin"))
        assert len(train) == meta["train_shards"]
        assert sum(f.stat().st_size for f in train) == 2 * meta["train_tokens"]
        assert meta["train_tokens"] >= MAX_TOKENS


def test_a_failing_data_step_still_exits_and_reports_the_error(tmp_path: Path) -> None:
    """On Sol, a failed data step that hangs would burn walltime and look like a different
    problem, so the error path must end the process as promptly as the success path."""
    parquet = tmp_path / "docs.parquet"
    _write_parquet(parquet)
    for run in range(RUNS):
        out = tmp_path / f"out_{run}"
        result = _run_data_step(parquet, out, tmp_path / "hf", fail_at=FAIL_AT_BATCH)
        assert result.returncode != 0
        assert f"RuntimeError: {INDUCED_FAILURE}" in result.stderr
        assert not (out / "meta.json").exists()
