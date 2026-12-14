"""Tests for analysis/check_runs.py, the read-only checker for finished runs. The fixtures
are real run directories from the pipeline on synthetic tokens (as in test_end_to_end.py);
failure cases edit private copies of them."""

from __future__ import annotations

import json
import shutil
import statistics
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch

import molting.train as train_mod
from analysis import check_runs
from molting import transplant
from molting.runlog import read_jsonl
from tests.test_end_to_end import MICRO, MOLT, SEQ, train_flags

# Evaluate at every molt step (8, 16, 24), so each molt has a validation loss just before it.
EVAL_AT_MOLTS = ("--train.eval_every", "8")
GROWOUT_START = 32  # 0.8 x 40 steps


@pytest.fixture(scope="module")
def runs(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """A standard core, a molting core and a transplant of the molting core."""
    root = tmp_path_factory.mktemp("runs")
    train_mod.main(train_flags(root, "standard", *EVAL_AT_MOLTS))
    train_mod.main(train_flags(root, "molt", *MOLT, *EVAL_AT_MOLTS))
    transplant.main(
        [
            "--core",
            str(root / "molt" / "final.pt"),
            "--run_name",
            "tx",
            "--label",
            "molt",
            "--data_source",
            "synthetic",
            "--seq_len",
            str(SEQ),
            "--tokens",
            str(SEQ * MICRO * 20),
            "--micro_batch",
            str(MICRO),
            "--batch_tokens",
            str(SEQ * MICRO),
            "--n_evals",
            "5",
            "--eval_tokens",
            "1024",
            "--warmup_steps",
            "2",
            "--runs_dir",
            str(root),
            "--device",
            "cpu",
        ]
    )
    return {name: root / name for name in ("standard", "molt", "tx")}


def _copy(run: Path, tmp_path: Path) -> Path:
    """A private copy of a run directory that a test may edit."""
    return Path(shutil.copytree(run, tmp_path / run.name))


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def _append_event(run: Path, **event: Any) -> None:
    _write_jsonl(run / "events.jsonl", [*read_jsonl(run / "events.jsonl"), event])


def _keep_events(run: Path, keep: Callable[[dict[str, Any]], bool]) -> None:
    _write_jsonl(run / "events.jsonl", [e for e in read_jsonl(run / "events.jsonl") if keep(e)])


def _finished(run: Path) -> dict[str, Any]:
    return next(e for e in read_jsonl(run / "events.jsonl") if e["event"] == "finished")


def _file_stamps(runs: dict[str, Path]) -> dict[Path, tuple[int, int]]:
    """Size and modification time of every file in the runs, to show nothing changed."""
    return {
        f: (f.stat().st_size, f.stat().st_mtime_ns)
        for run in runs.values()
        for f in sorted(run.rglob("*"))
        if f.is_file()
    }


def test_finished_runs_pass_the_finished_check(runs: dict[str, Path]) -> None:
    for run in runs.values():
        check = check_runs.check_finished(check_runs.load_run(run))
        assert check.ok, check.detail


def test_a_nonfinite_event_fails_the_finished_check(runs: dict[str, Path], tmp_path: Path) -> None:
    run = _copy(runs["standard"], tmp_path)
    _append_event(run, event="nonfinite", step=3, loss=float("nan"), grad_norm=1.0)
    check = check_runs.check_finished(check_runs.load_run(run))
    assert not check.ok
    assert "1 nonfinite" in check.detail


def test_a_run_without_a_finished_event_fails(runs: dict[str, Path], tmp_path: Path) -> None:
    run = _copy(runs["standard"], tmp_path)
    _keep_events(run, lambda e: e["event"] != "finished")
    check = check_runs.check_finished(check_runs.load_run(run))
    assert not check.ok
    assert "no finished event" in check.detail


def test_loss_falls_in_real_runs(runs: dict[str, Path]) -> None:
    for run in runs.values():
        check = check_runs.check_loss_falls(check_runs.load_run(run))
        assert check.ok, check.detail


def test_rising_training_loss_fails(runs: dict[str, Path], tmp_path: Path) -> None:
    run = _copy(runs["standard"], tmp_path)
    rows = read_jsonl(run / "metrics.jsonl")
    for i, row in enumerate(r for r in rows if r["split"] == "train"):
        row["loss"] = 1.0 + i
    _write_jsonl(run / "metrics.jsonl", rows)
    assert not check_runs.check_loss_falls(check_runs.load_run(run)).ok


def test_molt_schedule_matches_the_config(runs: dict[str, Path]) -> None:
    for name in ("standard", "molt"):
        check = check_runs.check_molt_schedule(check_runs.load_run(runs[name]))
        assert check.ok, check.detail


def test_a_molt_in_growout_fails_the_schedule_check(runs: dict[str, Path], tmp_path: Path) -> None:
    run = _copy(runs["molt"], tmp_path)
    _append_event(run, event="molt", step=GROWOUT_START, index=3)
    check = check_runs.check_molt_schedule(check_runs.load_run(run))
    assert not check.ok
    assert f"in grow-out [{GROWOUT_START}]" in check.detail


def test_a_missing_molt_fails_the_schedule_check(runs: dict[str, Path], tmp_path: Path) -> None:
    run = _copy(runs["molt"], tmp_path)
    _keep_events(run, lambda e: not (e["event"] == "molt" and e["step"] == 16))
    check = check_runs.check_molt_schedule(check_runs.load_run(run))
    assert not check.ok
    assert "missing [16]" in check.detail


def test_spike_is_the_validation_jump_across_each_molt(runs: dict[str, Path]) -> None:
    metrics = read_jsonl(runs["molt"] / "metrics.jsonl")
    before = {r["step"]: r["loss"] for r in metrics if r["split"] == "val"}
    after = {r["step"]: r["loss"] for r in metrics if r["split"] == "val_post_molt"}
    rows = check_runs.molt_dynamics(check_runs.load_run(runs["molt"]))
    assert [row.step for row in rows] == [8, 16, 24]
    for row in rows:
        assert row.spike == pytest.approx(after[row.step] - before[row.step])


def test_recovery_steps_come_from_deduplicated_events(
    runs: dict[str, Path], tmp_path: Path
) -> None:
    run = _copy(runs["molt"], tmp_path)
    # A resume from the step-5 checkpoint replays steps 5 and later, so the first copies of
    # the step-8 molt and its recovery are stale and only the replayed copies count.
    _write_jsonl(
        run / "events.jsonl",
        [
            {"event": "checkpoint", "step": 5},
            {"event": "molt", "step": 8, "index": 0},
            {"event": "recovered", "step": 11, "molt_step": 8, "steps_to_recover": 3},
            {"event": "resume", "step": 5},
            {"event": "molt", "step": 8, "index": 0},
            {"event": "recovered", "step": 12, "molt_step": 8, "steps_to_recover": 4},
            {"event": "molt", "step": 16, "index": 1},
            {"event": "not_recovered", "step": 24, "molt_step": 16},
            {"event": "molt", "step": 24, "index": 2},
            _finished(runs["molt"]),
        ],
    )
    rows = check_runs.molt_dynamics(check_runs.load_run(run))
    assert [(row.step, row.recovery_steps) for row in rows] == [(8, 4), (16, None), (24, None)]


def test_final_val_losses_cover_pretraining_runs_only(runs: dict[str, Path]) -> None:
    loaded = [check_runs.load_run(run) for run in runs.values()]
    assert check_runs.final_val_losses(loaded) == {
        name: _finished(runs[name])["final_val_loss"] for name in ("standard", "molt")
    }


def test_transplant_keeps_attention_and_norms_identical(runs: dict[str, Path]) -> None:
    check = check_runs.check_transplant_frozen(check_runs.load_run(runs["tx"]))
    assert check.ok, check.detail


def test_a_changed_attention_tensor_fails_the_frozen_check(
    runs: dict[str, Path], tmp_path: Path
) -> None:
    run = _copy(runs["tx"], tmp_path)
    state = torch.load(run / "final.pt", weights_only=True)
    name = next(n for n in state["model"] if ".attn." in n)
    state["model"][name] += 1.0
    torch.save(state, run / "final.pt")
    check = check_runs.check_transplant_frozen(check_runs.load_run(run))
    assert not check.ok
    assert name in check.detail


def test_median_tok_per_s_is_the_median_of_the_train_rows(runs: dict[str, Path]) -> None:
    rows = [r for r in read_jsonl(runs["standard"] / "metrics.jsonl") if r["split"] == "train"]
    expected = statistics.median(r["tok_per_s"] for r in rows)
    assert check_runs.median_tok_per_s(check_runs.load_run(runs["standard"])) == expected


def test_main_reports_every_run_and_changes_nothing(
    runs: dict[str, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    before = _file_stamps(runs)
    code = check_runs.main([str(run) for run in runs.values()])
    out = capsys.readouterr().out
    assert code == 0, out
    for name in runs:
        assert f"== {name} " in out
    assert "median tok/s" in out
    assert "vs standard" in out
    assert _file_stamps(runs) == before


def test_main_exits_nonzero_when_a_check_fails(
    runs: dict[str, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run = _copy(runs["standard"], tmp_path)
    _append_event(run, event="nonfinite", step=3, loss=1.0, grad_norm=float("inf"))
    assert check_runs.main([str(run)]) == 1
    assert "FAIL" in capsys.readouterr().out


def _set_config(run: Path, **changes: Any) -> None:
    config = json.loads((run / "config.json").read_text())
    (run / "config.json").write_text(json.dumps({**config, **changes}))


def _drop_val_row(run: Path, step: int) -> None:
    """Remove the regular eval at ``step``, as when eval_every does not divide the step."""
    rows = read_jsonl(run / "metrics.jsonl")
    _write_jsonl(
        run / "metrics.jsonl", [r for r in rows if not (r["split"] == "val" and r["step"] == step)]
    )


def test_spike_is_none_without_an_eval_at_the_molt_step(
    runs: dict[str, Path], tmp_path: Path
) -> None:
    run = _copy(runs["molt"], tmp_path)
    _drop_val_row(run, 16)
    spikes = {row.step: row.spike for row in check_runs.molt_dynamics(check_runs.load_run(run))}
    assert spikes[16] is None
    assert spikes[8] is not None


def test_molts_without_a_spike_get_a_note_and_no_failure(
    runs: dict[str, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run = _copy(runs["molt"], tmp_path)
    _drop_val_row(run, 16)
    assert check_runs.main([str(run)]) == 0
    out = capsys.readouterr().out
    assert "molt at step 16: val spike n/a (no regular eval at this step)" in out
    assert "note: 1 of 3 molt(s) have no spike because no regular eval ran at their step" in out
    assert "not a failed check" in out


def test_too_few_loss_rows_fail_the_loss_check(runs: dict[str, Path], tmp_path: Path) -> None:
    run = _copy(runs["standard"], tmp_path)
    rows = read_jsonl(run / "metrics.jsonl")
    train_rows = [r for r in rows if r["split"] == "train"]
    _write_jsonl(run / "metrics.jsonl", [r for r in rows if r["split"] != "train"] + train_rows[:1])
    check = check_runs.check_loss_falls(check_runs.load_run(run))
    assert not check.ok
    assert "fewer than two train rows" in check.detail


def test_a_random_core_transplant_has_nothing_to_compare(
    runs: dict[str, Path], tmp_path: Path
) -> None:
    run = _copy(runs["tx"], tmp_path)
    _set_config(run, core="random")
    check = check_runs.check_transplant_frozen(check_runs.load_run(run))
    assert check.ok
    assert "random core" in check.detail


def test_a_transplant_that_trains_attention_skips_the_frozen_check(
    runs: dict[str, Path], tmp_path: Path
) -> None:
    run = _copy(runs["tx"], tmp_path)
    _set_config(run, train="all")
    check = check_runs.check_transplant_frozen(check_runs.load_run(run))
    assert check.ok
    assert "not applicable" in check.detail


def test_no_gap_is_reported_without_a_standard_run(
    runs: dict[str, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    assert check_runs.main([str(runs["molt"])]) == 0
    out = capsys.readouterr().out
    assert "molt: " in out
    assert "vs standard" not in out


@pytest.mark.parametrize("missing", ["final.pt", "core"])
def test_a_missing_checkpoint_fails_and_the_other_runs_are_still_reported(
    runs: dict[str, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str], missing: str
) -> None:
    run = _copy(runs["tx"], tmp_path)
    if missing == "final.pt":
        (run / "final.pt").unlink()  # as when a transplant stops before it finishes
    else:
        _set_config(run, core=str(tmp_path / "moved" / "final.pt"))
    code = check_runs.main([str(run), str(runs["standard"])])
    out = capsys.readouterr().out
    assert code == 1
    assert "FAIL frozen tensors: checkpoint not found" in out
    assert "== standard " in out


def test_a_missing_run_folder_fails_and_the_other_runs_are_still_reported(
    runs: dict[str, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    missing = tmp_path / "never_started"
    code = check_runs.main([str(missing), str(runs["standard"])])
    out = capsys.readouterr().out
    assert code == 1
    assert f"FAIL run folder: no config.json in {missing}" in out
    assert "== standard " in out
    assert "1 check(s) failed" in out
