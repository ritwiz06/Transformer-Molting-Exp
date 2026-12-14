"""Run the in-context learning probes on one or more checkpoints.

Example:
    python -m molting.probe runs/standard_s0/final.pt runs/molt_mlp_k500_s0/final.pt \
        --data_path data/fineweb-edu

Writes ``probes.json`` next to each checkpoint and prints a comparison table.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from molting.config import DataConfig, ModelConfig
from molting.data import fixed_batches, read_meta
from molting.model import GPT
from molting.probes import run_all
from molting.runlog import load_checkpoint
from molting.runtime import autocast_context, resolve_device


def data_vocab_of(run_config: dict[str, Any]) -> int:
    """Real vocabulary size of the data a model was trained on. The model's own vocab is
    padded to a multiple of 64; padded ids were never seen in training, so probes must not
    sample them. Raises if the training data's meta.json cannot be found."""
    data = run_config["data"]
    if data["source"] == "synthetic":
        return int(data["synthetic_vocab"])
    return int(read_meta(data["path"])["vocab_size"])


def main(argv: list[str] | None = None) -> dict[str, dict[str, float]]:
    parser = argparse.ArgumentParser(description="Run in-context learning probes.")
    parser.add_argument("checkpoints", nargs="+", help="final.pt files from pretraining runs")
    parser.add_argument("--data_path", default="", help="natural-text shards for text probes")
    parser.add_argument("--data_source", default="shards", choices=["shards", "synthetic"])
    parser.add_argument("--seq_len", type=int, default=1024)
    parser.add_argument("--n_batches", type=int, default=16)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", default="auto")
    args = parser.parse_args(argv)

    device = resolve_device(args.device)
    ctx = autocast_context(device, args.dtype)
    results: dict[str, dict[str, float]] = {}
    for ckpt_path in args.checkpoints:
        state = load_checkpoint(ckpt_path)
        mcfg = ModelConfig(**state["config"]["model"])
        model = GPT(mcfg)
        model.load_state_dict(state["model"])
        model.to(device)
        vocab = data_vocab_of(state["config"])

        text_batches = None
        seq_len = min(args.seq_len, mcfg.max_seq_len)
        if args.data_source == "synthetic":
            dcfg = DataConfig(source="synthetic", seq_len=seq_len, synthetic_vocab=vocab)
            text_batches = fixed_batches(dcfg, "val", args.n_batches, args.batch_size)
        elif args.data_path:
            dcfg = DataConfig(source="shards", path=args.data_path, seq_len=seq_len)
            text_batches = fixed_batches(dcfg, "val", args.n_batches, args.batch_size)

        scores = run_all(model, device, vocab, text_batches, ctx=ctx)
        results[ckpt_path] = scores
        Path(ckpt_path).with_name("probes.json").write_text(json.dumps(scores, indent=2) + "\n")

    names = sorted({k for r in results.values() for k in r})
    print(f"{'probe':>24} | " + " | ".join(Path(c).parent.name for c in args.checkpoints))
    for name in names:
        cells = [f"{results[c].get(name, float('nan')):.4f}" for c in args.checkpoints]
        print(f"{name:>24} | " + " | ".join(cells))
    return results


if __name__ == "__main__":
    main()
