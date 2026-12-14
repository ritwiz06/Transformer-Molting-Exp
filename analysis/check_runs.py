"""Read-only sanity checks on finished runs (the Rung 0 smoke run and later runs).

    python -m analysis.check_runs runs/mac_standard runs/mac_molt_mlp \
        runs/tx_vie_mac_standard runs/tx_vie_mac_molt_mlp

Pretraining runs: a finished event and no nonfinite events, falling training loss, molts
exactly at the steps the config plans and none in grow-out, the validation-loss spike and
recovery steps of each molt, and the median throughput. Transplants: a finished event,
falling validation loss, and attention and norm tensors identical to the source core.
Then each pretraining run's final validation loss against the standard run's.

A run folder without config.json (a run that never started) is a failed check, and the
report goes on to the other runs. Nothing is written. The exit code is 1 if any check fails.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from molting.config import MoltConfig
from molting.model import classify_param
from molting.molt import growout_start, molt_steps
from molting.plot import last_row_per_step
from molting.runlog import dedupe_events, load_checkpoint, read_jsonl
from molting.transplant import parse_kinds

# What a transplant keeps from its core, unless its config re-initializes or trains them.
FROZEN_KINDS = frozenset({"attn", "norm"})


@dataclass
class Run:
    """One run directory, read once."""

    path: Path
    config: dict[str, Any]
    metrics: list[dict[str, Any]]
    events: list[dict[str, Any]]  # replayed events already removed (runlog.dedupe_events)

    @property
    def name(self) -> str:
        return self.path.name

    @property
    def is_transplant(self) -> bool:
        return self.config.get("kind") == "transplant"


@dataclass
class Check:
    """One pass or fail line of the report."""

    name: str
    ok: bool
    detail: str


@dataclass
class MoltRow:
    """What one molt did to the loss."""

    step: int
    spike: float | None  # val loss right after the molt minus right before; None if no eval
    recovery_steps: int | None  # None if the loss EMA had not recovered before the next molt


def load_run(path: str | Path) -> Run:
    """Read a run directory's config, metrics and de-duplicated events."""
    path = Path(path)
    return Run(
        path=path,
        config=json.loads((path / "config.json").read_text()),
        metrics=read_jsonl(path / "metrics.jsonl"),
        events=dedupe_events(read_jsonl(path / "events.jsonl")),
    )


def _events(run: Run, kind: str) -> list[dict[str, Any]]:
    return [e for e in run.events if e["event"] == kind]


def check_finished(run: Run) -> Check:
    """The run logged a finished event and no nonfinite events."""
    n_finished = len(_events(run, "finished"))
    n_nonfinite = len(_events(run, "nonfinite"))
    status = "finished event present" if n_finished else "no finished event"
    detail = f"{status}; {n_nonfinite} nonfinite event(s)"
    return Check("finished", n_finished > 0 and n_nonfinite == 0, detail)


def check_loss_falls(run: Run) -> Check:
    """The last logged loss is below the first. Pretraining runs use the training loss;
    transplants use the validation loss, which is their learning curve (their training
    rows are sparse)."""
    split = "val" if run.is_transplant else "train"
    rows = last_row_per_step(run.metrics, split)
    if len(rows) < 2:
        return Check("loss falls", False, f"fewer than two {split} rows")
    first, last = rows[0], rows[-1]
    detail = (
        f"{split} loss {first['loss']:.4f} at step {first['step']}, "
        f"{last['loss']:.4f} at step {last['step']}"
    )
    return Check("loss falls", last["loss"] < first["loss"], detail)


def planned_molts(run: Run) -> tuple[list[int], int]:
    """The molt steps a pretraining run's config plans, and the first grow-out step, from
    the schedule functions training itself uses (molting.molt, D-026)."""
    train = run.config["train"]
    total_steps = train["total_tokens"] // train["batch_tokens"]
    cfg = MoltConfig(**run.config["molt"])
    return molt_steps(cfg, total_steps), growout_start(cfg, total_steps)


def check_molt_schedule(run: Run) -> Check:
    """Molts happened exactly at the planned steps, and none in grow-out."""
    planned, growout_start = planned_molts(run)
    actual = [e["step"] for e in _events(run, "molt")]
    if actual == planned:
        detail = f"{len(actual)} molt(s) at the planned steps; none from step {growout_start}"
        return Check("molt schedule", True, detail + " (grow-out)")
    in_growout = [s for s in actual if s >= growout_start]
    missing = sorted(set(planned) - set(actual))
    unexpected = sorted(set(actual) - set(planned) - set(in_growout))
    detail = f"missing {missing}, unexpected {unexpected}, in grow-out {in_growout}"
    return Check("molt schedule", False, detail)


def molt_dynamics(run: Run) -> list[MoltRow]:
    """For each molt: the validation-loss spike (the eval right after the molt minus the
    regular eval at the same step, just before it) and the steps until the training-loss
    EMA returned to its pre-molt value."""
    before = {r["step"]: r["loss"] for r in last_row_per_step(run.metrics, "val")}
    after = {r["step"]: r["loss"] for r in last_row_per_step(run.metrics, "val_post_molt")}
    recovered = {e["molt_step"]: e["steps_to_recover"] for e in _events(run, "recovered")}
    rows = []
    for e in _events(run, "molt"):
        step = e["step"]
        spike = after[step] - before[step] if step in after and step in before else None
        rows.append(MoltRow(step, spike, recovered.get(step)))
    return rows


def final_val_losses(runs: list[Run]) -> dict[str, float]:
    """Final validation loss of each finished pretraining run, by run name."""
    return {
        run.name: _events(run, "finished")[-1]["final_val_loss"]
        for run in runs
        if not run.is_transplant and _events(run, "finished")
    }


def check_transplant_frozen(run: Run) -> Check:
    """Attention and norm tensors that the transplant neither re-initialized nor trained are
    identical to the source core's. A relative core path is read from the current folder,
    as when the transplant ran. A missing checkpoint (an unfinished transplant, or a core
    that has moved) fails the check instead of stopping the report."""
    cfg = run.config
    if cfg["core"] == "random":
        return Check("frozen tensors", True, "random core: nothing to compare")
    kept = FROZEN_KINDS - parse_kinds(cfg["reinit"]) - parse_kinds(cfg["train"])
    if not kept:
        return Check("frozen tensors", True, "attention and norms were not kept: not applicable")
    core_path, final_path = Path(cfg["core"]), run.path / "final.pt"
    missing = [str(p) for p in (core_path, final_path) if not p.exists()]
    if missing:
        return Check("frozen tensors", False, f"checkpoint not found: {', '.join(missing)}")
    core = load_checkpoint(core_path)["model"]
    after = load_checkpoint(final_path)["model"]
    names = [n for n in core if classify_param(n).kind in kept]
    changed = [n for n in names if not torch.equal(core[n], after[n])]
    detail = (
        f"{len(names) - len(changed)} of {len(names)} {'+'.join(sorted(kept))} tensors "
        "identical to the core"
    )
    if changed:
        detail += f"; changed: {', '.join(changed)}"
    return Check("frozen tensors", not changed, detail)


def median_tok_per_s(run: Run) -> float | None:
    """Median training throughput in tokens per second; None if none was logged."""
    values = [r["tok_per_s"] for r in last_row_per_step(run.metrics, "train") if "tok_per_s" in r]
    return statistics.median(values) if values else None


def _check_line(check: Check) -> str:
    return f"{'PASS' if check.ok else 'FAIL'} {check.name}: {check.detail}"


def _molt_line(row: MoltRow) -> str:
    spike = "n/a (no regular eval at this step)" if row.spike is None else f"{row.spike:+.4f}"
    recovery = "not recovered" if row.recovery_steps is None else f"{row.recovery_steps} step(s)"
    return f"  molt at step {row.step}: val spike {spike}, recovery {recovery}"


def report(runs: list[Run], missing: list[Path]) -> tuple[list[str], bool]:
    """The report lines, and whether every check passed. ``missing`` are run folders with no
    config.json; each is one failed check."""
    lines: list[str] = []
    checks: list[Check] = []
    for path in missing:
        check = Check("run folder", False, f"no config.json in {path}")
        lines += [f"== {path.name}", _check_line(check)]
        checks.append(check)
    for run in runs:
        if run.is_transplant:
            lines.append(f"== {run.name} (transplant of {run.config['core']})")
            run_checks = [check_finished(run), check_loss_falls(run), check_transplant_frozen(run)]
            lines += [_check_line(c) for c in run_checks]
        else:
            lines.append(f"== {run.name} (pretraining, molt target {run.config['molt']['target']})")
            run_checks = [check_finished(run), check_loss_falls(run), check_molt_schedule(run)]
            lines += [_check_line(c) for c in run_checks]
            rows = molt_dynamics(run)
            lines += [_molt_line(row) for row in rows]
            no_spike = sum(row.spike is None for row in rows)
            if no_spike:
                lines.append(
                    f"  note: {no_spike} of {len(rows)} molt(s) have no spike because no regular "
                    f"eval ran at their step (eval every {run.config['train']['eval_every']} "
                    f"steps, molt every {run.config['molt']['every']}). This is a gap in the "
                    "data, not a failed check."
                )
            tok = median_tok_per_s(run)
            lines.append(
                "median tok/s: none logged" if tok is None else f"median tok/s: {tok:,.0f}"
            )
        checks += run_checks

    finals = final_val_losses(runs)
    standard = [r.name for r in runs if r.name in finals and r.config["molt"]["target"] == "none"]
    if finals:
        lines.append("== final validation loss (pretraining runs)")
        base = finals[standard[0]] if len(standard) == 1 else None
        for name, loss in finals.items():
            line = f"{name}: {loss:.4f}"
            if base is not None and name != standard[0]:
                line += f" ({(loss - base) / base:+.1%} vs standard)"
            lines.append(line)

    failed = sum(not c.ok for c in checks)
    lines.append("all checks passed" if failed == 0 else f"{failed} check(s) failed")
    return lines, failed == 0


def main(argv: list[str] | None = None) -> int:
    """Print the report for the given run directories; return 1 if any check failed."""
    parser = argparse.ArgumentParser(description="Read-only sanity checks on finished runs.")
    parser.add_argument(
        "runs", nargs="+", type=Path, help="run directories, e.g. runs/mac_standard"
    )
    args = parser.parse_args(argv)
    missing = [path for path in args.runs if not (path / "config.json").exists()]
    runs = [load_run(path) for path in args.runs if path not in missing]
    lines, ok = report(runs, missing)
    print("\n".join(lines))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
