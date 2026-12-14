"""Download and tokenize a public dataset into uint16 shards.

    python -m molting.prepare_data --preset fineweb-edu                  # up to 10B tokens
    python -m molting.prepare_data --preset fineweb2-vie --max_tokens 300000000

Output in ``data/<preset>/``: ``val_0000.bin`` (the first ``--val_tokens`` tokens of the
stream), ``train_XXXX.bin`` shards, and ``meta.json``. Tokenizer: GPT-2 BPE via tiktoken,
with the end-of-text token between documents.

Only public datasets with known licences are listed (docs/DECISIONS.md, D-007). Gated
datasets need ``huggingface-cli login`` and acceptance of their terms first.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
from pathlib import Path
from types import TracebackType

import numpy as np

PRESETS: dict[str, dict[str, str | None]] = {
    # Pretraining corpus. ODC-By 1.0.
    "fineweb-edu": dict(
        hf_path="HuggingFaceFW/fineweb-edu", name="sample-10BT", data_dir=None, text_field="text"
    ),
    # New-domain transplant target: Vietnamese web text (FineWeb-2). ODC-By 1.0.
    # Matches the held-out language used to measure plasticity loss in GPT-style models
    # by Hernandez-Garcia et al. (arXiv 2606.24752).
    "fineweb2-vie": dict(
        hf_path="HuggingFaceFW/fineweb-2", name="vie_Latn", data_dir=None, text_field="text"
    ),
    # New-domain transplant target: permissively licensed Python. Gated: accept the
    # terms on the Hugging Face page first.
    "stack-python": dict(
        hf_path="bigcode/the-stack-dedup", name=None, data_dir="data/python", text_field="content"
    ),
}


class ShardWriter:
    def __init__(self, out_dir: Path, split: str, shard_tokens: int) -> None:
        self.out_dir, self.split, self.shard_tokens = out_dir, split, shard_tokens
        self.buf: list[np.ndarray] = []
        self.n_buf = 0
        self.n_shards = 0
        self.n_total = 0

    def add(self, tokens: np.ndarray) -> None:
        self.buf.append(tokens)
        self.n_buf += len(tokens)
        self.n_total += len(tokens)
        if self.n_buf >= self.shard_tokens:
            self.flush()

    def flush(self) -> None:
        if not self.buf:
            return
        arr = np.concatenate(self.buf).astype(np.uint16)
        arr.tofile(self.out_dir / f"{self.split}_{self.n_shards:04d}.bin")
        self.n_shards += 1
        self.buf, self.n_buf = [], 0


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Tokenize a dataset into uint16 shards.")
    parser.add_argument("--preset", required=True, choices=sorted(PRESETS))
    parser.add_argument("--out", type=Path, default=None, help="default: data/<preset>")
    # 10B (the whole FineWeb-Edu sample) keeps repeats low when a run draws 2.5B tokens.
    parser.add_argument("--max_tokens", type=int, default=10_000_000_000)
    parser.add_argument("--val_tokens", type=int, default=20_000_000)
    parser.add_argument("--shard_tokens", type=int, default=100_000_000)
    parser.add_argument("--docs_per_batch", type=int, default=1024)
    args = parser.parse_args(argv)

    import tiktoken
    from datasets import load_dataset

    spec = PRESETS[args.preset]
    out_dir = args.out or Path("data") / args.preset
    out_dir.mkdir(parents=True, exist_ok=True)
    enc = tiktoken.get_encoding("gpt2")
    eot = enc.eot_token

    ds = load_dataset(
        spec["hf_path"], name=spec["name"], data_dir=spec["data_dir"], split="train", streaming=True
    )
    val = ShardWriter(out_dir, "val", shard_tokens=args.val_tokens + 1)
    train = ShardWriter(out_dir, "train", shard_tokens=args.shard_tokens)
    threads = os.cpu_count() or 1

    def write_batch(texts: list[str]) -> None:
        for ids in enc.encode_ordinary_batch(texts, num_threads=threads):
            tokens = np.array([eot, *ids], dtype=np.uint32)
            (val if val.n_total < args.val_tokens else train).add(tokens)

    docs: list[str] = []
    n_docs = 0
    for row in ds:
        docs.append(row[spec["text_field"]])
        if len(docs) == args.docs_per_batch:
            write_batch(docs)
            n_docs += len(docs)
            docs = []
            print(
                f"\r{n_docs:,} docs | val {val.n_total:,} | train {train.n_total:,} tokens",
                end="",
                flush=True,
            )
            if train.n_total >= args.max_tokens:
                break
    if docs:
        write_batch(docs)
    val.flush()
    train.flush()
    print()

    meta = {
        "preset": args.preset,
        **spec,
        "tokenizer": "gpt2",
        "vocab_size": enc.n_vocab,
        "eot_token": eot,
        "val_tokens": val.n_total,
        "train_tokens": train.n_total,
        "train_shards": train.n_shards,
        "created": dt.datetime.now().isoformat(timespec="seconds"),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"wrote {out_dir}: {meta['train_tokens']:,} train / {meta['val_tokens']:,} val tokens")


def _end_process(code: int) -> None:
    """End the process at once, without running C++ static destructors.

    pyarrow 26 can hang forever in a thread-pool destructor at interpreter exit after a
    streamed dataset is left unfinished, as it always is here, at --max_tokens or after an
    error (D-030, D-034). os._exit also skips flushing, so flush first.
    """
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)


def _report_and_end(
    exc_type: type[BaseException], exc: BaseException, tb: TracebackType | None
) -> None:
    """Print an uncaught error as Python normally does, then end the process with code 1,
    the code Python uses for an uncaught error."""
    sys.__excepthook__(exc_type, exc, tb)
    _end_process(1)


if __name__ == "__main__":
    # Success ends here once every shard and meta.json is written and closed; an uncaught
    # error ends in _report_and_end. Neither path reaches the exit that can hang.
    sys.excepthook = _report_and_end
    main()
    _end_process(0)
