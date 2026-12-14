"""Run directories, structured logs and checkpoints.

Each run lives in ``runs/<run_name>/``:

    config.json      the resolved config (written once, checked on resume)
    sessions.jsonl   one line per process start: host, git commit, versions, Slurm job id
    train.log        human-readable log (also echoed to stdout)
    metrics.jsonl    one JSON object per logged step (split = "train" or "val")
    events.jsonl     molts, recoveries, checkpoints, resumes
    ckpt_last.pt     latest full training state (for resuming)
    final.pt         final weights + config (input to transplant and probe)
    SUMMARY.md       short human-readable summary written at the end

JSONL is used so a crashed run still leaves every line written before the crash.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import os
import platform
import socket
import subprocess
import sys
from pathlib import Path
from typing import Any

import torch


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(["git", *args], capture_output=True, text=True, check=True, timeout=5)
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def environment_info() -> dict[str, Any]:
    status = _git("status", "--porcelain")
    return {
        "started": dt.datetime.now().isoformat(timespec="seconds"),
        "host": socket.gethostname(),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(status) if status is not None else None,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "argv": sys.argv,
    }


class RunLogger:
    def __init__(self, run_dir: str | Path) -> None:
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self._metrics = open(self.run_dir / "metrics.jsonl", "a", buffering=1)  # noqa: SIM115
        self._events = open(self.run_dir / "events.jsonl", "a", buffering=1)  # noqa: SIM115

        self.logger = logging.getLogger(f"molting.{self.run_dir.name}")
        self.logger.setLevel(logging.INFO)
        self.logger.propagate = False
        self.logger.handlers.clear()
        fmt = logging.Formatter("%(asctime)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
        for handler in (
            logging.FileHandler(self.run_dir / "train.log"),
            logging.StreamHandler(sys.stdout),
        ):
            handler.setFormatter(fmt)
            self.logger.addHandler(handler)

        with open(self.run_dir / "sessions.jsonl", "a") as f:
            f.write(json.dumps(environment_info()) + "\n")

    def info(self, msg: str) -> None:
        self.logger.info(msg)

    def metric(self, **row: Any) -> None:
        row["time"] = round(dt.datetime.now().timestamp(), 3)
        self._metrics.write(json.dumps(row) + "\n")

    def event(self, kind: str, **data: Any) -> None:
        data = {"event": kind, "time": round(dt.datetime.now().timestamp(), 3), **data}
        self._events.write(json.dumps(data) + "\n")

    def close(self) -> None:
        self._metrics.close()
        self._events.close()
        for handler in self.logger.handlers:
            handler.close()
        self.logger.handlers.clear()


def write_json(path: str | Path, obj: Any) -> None:
    Path(path).write_text(json.dumps(obj, indent=2) + "\n")


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def dedupe_events(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drop events that a resume replayed.

    A run resumed from a checkpoint at step s repeats every step from s on, so events
    logged before the resume with step >= s (molts, recoveries, ...) appear twice. Keep
    the replayed copy. Checkpoint and resume events themselves are always kept.
    """
    kept: list[dict[str, Any]] = []
    for e in events:
        if e["event"] == "resume":
            s = e["step"]
            kept = [
                k for k in kept if k["event"] in ("checkpoint", "resume") or k.get("step", -1) < s
            ]
        kept.append(e)
    return kept


def save_checkpoint(path: str | Path, state: dict[str, Any]) -> None:
    """Write to a temp file, then rename, so a job killed mid-save never leaves a
    truncated checkpoint behind."""
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def load_checkpoint(path: str | Path, map_location: str | torch.device = "cpu") -> dict[str, Any]:
    return torch.load(path, map_location=map_location, weights_only=True)


def write_summary(run_dir: str | Path, title: str, rows: dict[str, Any], notes: str = "") -> None:
    lines = [f"# {title}", ""]
    if notes:
        lines += [notes, ""]
    lines += ["| key | value |", "|:-|:-|"]
    lines += [f"| {k} | {v} |" for k, v in rows.items()]
    (Path(run_dir) / "SUMMARY.md").write_text("\n".join(lines) + "\n")
