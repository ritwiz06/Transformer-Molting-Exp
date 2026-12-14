"""Figures from run logs.

    python -m molting.plot transplant runs/tx_vie_* --out figures/fig1_transplant_vie.png
    python -m molting.plot training runs/standard_s0 runs/molt_mlp_k500_s0 \
        --out figures/training_curves.png

``transplant``: new-domain validation loss against tokens (log x axis). Runs that share a
``label`` are averaged; the band shows the min and max over seeds.
``training``: training loss EMA against step, with a dotted line at every molt.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from molting.runlog import dedupe_events, read_jsonl


def last_row_per_step(rows: list[dict], split: str) -> list[dict]:
    """Keep the last row for each step (a restarted run may have logged a step twice)."""
    by_step = {r["step"]: r for r in rows if r.get("split") == split}
    return [by_step[s] for s in sorted(by_step)]


def plot_transplant(run_dirs: list[Path], out: Path) -> None:
    import matplotlib.pyplot as plt

    curves: dict[str, list[tuple[np.ndarray, np.ndarray]]] = defaultdict(list)
    for run in run_dirs:
        cfg = json.loads((run / "config.json").read_text())
        rows = last_row_per_step(read_jsonl(run / "metrics.jsonl"), "val")
        rows = [r for r in rows if r["tokens"] > 0]
        if not rows:
            continue
        label = cfg.get("label") or run.name
        curves[label].append(
            (np.array([r["tokens"] for r in rows]), np.array([r["loss"] for r in rows]))
        )

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for label, runs in sorted(curves.items()):
        n = min(len(x) for x, _ in runs)
        x = runs[0][0][:n]
        ys = np.stack([y[:n] for _, y in runs])
        ax.plot(x, ys.mean(0), label=f"{label} (n={len(runs)})")
        if len(runs) > 1:
            ax.fill_between(x, ys.min(0), ys.max(0), alpha=0.2)
    ax.set_xscale("log")
    ax.set_xlabel("new-domain training tokens")
    ax.set_ylabel("new-domain validation loss")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160)
    print(f"wrote {out}")


def plot_training(run_dirs: list[Path], out: Path) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, run in enumerate(run_dirs):
        rows = last_row_per_step(read_jsonl(run / "metrics.jsonl"), "train")
        if not rows:
            continue
        color = f"C{i % 10}"
        ax.plot(
            [r["step"] for r in rows], [r["loss_ema"] for r in rows], color=color, label=run.name
        )
        for e in dedupe_events(read_jsonl(run / "events.jsonl")):
            if e["event"] == "molt":
                ax.axvline(e["step"], color=color, ls=":", alpha=0.4)
    ax.set_xlabel("step")
    ax.set_ylabel("training loss (EMA)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160)
    print(f"wrote {out}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Plot run logs.")
    parser.add_argument("kind", choices=["transplant", "training"])
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    runs = [r for r in args.runs if (r / "metrics.jsonl").exists()]
    if args.kind == "transplant":
        plot_transplant(runs, args.out)
    else:
        plot_training(runs, args.out)


if __name__ == "__main__":
    main()
