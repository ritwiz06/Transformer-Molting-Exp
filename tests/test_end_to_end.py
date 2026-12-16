"""End-to-end runs on synthetic tokens: pretrain (baseline and molting), resume after a
simulated preemption, transplant, and probe. About 20 seconds on a laptop CPU."""

import json
import math
from pathlib import Path

import pytest
import torch

import molting.train as train_mod
from molting import probe, transplant
from molting.runlog import dedupe_events, read_jsonl
from tests.helpers import write_shards

SEQ, MICRO = 64, 8
STEPS = 40


def train_flags(tmp_path, run_name, *extra):
    return [
        "--preset",
        "tiny",
        "--run_name",
        run_name,
        "--runs_dir",
        str(tmp_path),
        "--data.source",
        "synthetic",
        "--data.seq_len",
        str(SEQ),
        "--train.micro_batch",
        str(MICRO),
        "--train.batch_tokens",
        str(SEQ * MICRO),
        "--train.total_tokens",
        str(SEQ * MICRO * STEPS),
        "--train.lr",
        "3e-3",
        "--train.warmup_steps",
        "5",
        "--train.eval_every",
        "10",
        "--train.eval_tokens",
        "1024",
        "--train.log_every",
        "5",
        "--train.ckpt_every",
        "20",
        "--train.device",
        "cpu",
        *extra,
    ]


MOLT = ("--molt.target", "mlp", "--molt.every", "8")


def shard_flags(path: Path, in_memory: bool) -> tuple[str, ...]:
    return (
        "--data.source",
        "shards",
        "--data.path",
        str(path),
        "--data.in_memory",
        str(in_memory).lower(),
    )


def transplant_flags(tmp_path, *extra):
    return [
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
        str(tmp_path),
        "--device",
        "cpu",
        *extra,
    ]


def test_baseline_learns_and_molting_runs_on_schedule(tmp_path):
    base = train_mod.main(train_flags(tmp_path, "base"))
    val = [
        r["loss"] for r in read_jsonl(tmp_path / "base" / "metrics.jsonl") if r["split"] == "val"
    ]
    assert math.isfinite(base["final_val_loss"])
    assert val[-1] < val[0]

    molt = train_mod.main(train_flags(tmp_path, "molt", *MOLT))
    events = read_jsonl(tmp_path / "molt" / "events.jsonl")
    molt_steps = [e["step"] for e in events if e["event"] == "molt"]
    assert molt_steps == [8, 16, 24]  # grow-out starts at step 32 = 0.8 * 40
    assert molt["molt_events"] == 3
    assert (tmp_path / "molt" / "SUMMARY.md").exists()


@pytest.mark.parametrize("data", ["synthetic", "shards_in_memory"])
@pytest.mark.parametrize(
    "molt_flags",
    [
        MOLT,
        ("--molt.target", "random", "--molt.every", "8"),
        # tau = 1 guarantees dormant units (some unit is always at or below its layer's
        # mean), so the checkpoint carries dormant rewarm masks.
        ("--molt.target", "dormant", "--molt.every", "8", "--molt.dormant_tau", "1.0"),
    ],
    ids=["mlp", "random", "dormant"],
)
def test_resume_after_preemption_matches_uninterrupted_run(tmp_path, monkeypatch, molt_flags, data):
    # The checkpoint at step 10 falls inside the rewarm window of the step-8 molt
    # (steps 8-13), so resuming from it needs the saved rewarm state; the later molts at
    # 16 and 24 need the saved probe stream (dormant) and the rebuilt masks (random).
    flags = (*molt_flags, "--molt.rewarm_steps", "6", "--train.ckpt_every", "10")
    if data == "shards_in_memory":
        # A resumed job reloads the shards into memory and must continue identically (D-038).
        flags = (*flags, *shard_flags(write_shards(tmp_path / "data"), in_memory=True))
    train_mod.main(train_flags(tmp_path, "straight", *flags))
    events = read_jsonl(tmp_path / "straight" / "events.jsonl")
    first_molt = next(e for e in events if e["event"] == "molt")
    assert first_molt["step"] == 8 and first_molt["n_params_reset"] > 0

    original_lr_at = train_mod.lr_at

    def preempt_at_step_12(step, total, cfg):
        if step == 12:
            raise RuntimeError("simulated preemption")
        return original_lr_at(step, total, cfg)

    monkeypatch.setattr(train_mod, "lr_at", preempt_at_step_12)
    with pytest.raises(RuntimeError, match="simulated preemption"):
        train_mod.main(train_flags(tmp_path, "resumed", *flags))
    monkeypatch.setattr(train_mod, "lr_at", original_lr_at)
    train_mod.main(train_flags(tmp_path, "resumed", *flags))

    a = torch.load(tmp_path / "straight" / "final.pt", weights_only=True)["model"]
    b = torch.load(tmp_path / "resumed" / "final.pt", weights_only=True)["model"]
    for name in a:
        assert torch.equal(a[name], b[name]), name
    events = read_jsonl(tmp_path / "resumed" / "events.jsonl")
    assert any(e["event"] == "resume" and e["step"] == 10 for e in events)
    molts = [e["step"] for e in dedupe_events(events) if e["event"] == "molt"]
    assert molts == [8, 16, 24]


def test_in_memory_reader_trains_exactly_like_the_file_reader(tmp_path):
    # Several hundred steps with the dormant target, which also draws from the probe stream
    # at every molt. Every arm must see the same tokens in the same order whichever reader
    # is used, so the weights must match bit for bit (D-016, D-038).
    steps = 300
    data = write_shards(tmp_path / "data")
    flags = (
        "--molt.target",
        "dormant",
        "--molt.every",
        "50",
        "--molt.dormant_tau",
        "1.0",
        "--molt.rewarm_steps",
        "20",
        "--train.total_tokens",
        str(SEQ * MICRO * steps),
        "--train.eval_every",
        "100",
    )
    for run, in_memory in (("files", False), ("memory", True)):
        train_mod.main(train_flags(tmp_path, run, *flags, *shard_flags(data, in_memory)))
        saved = json.loads((tmp_path / run / "config.json").read_text())
        assert saved["data"]["in_memory"] is in_memory
    a = torch.load(tmp_path / "files" / "final.pt", weights_only=True)["model"]
    b = torch.load(tmp_path / "memory" / "final.pt", weights_only=True)["model"]
    for name in a:
        assert torch.equal(a[name], b[name]), name
    events = read_jsonl(tmp_path / "memory" / "events.jsonl")
    assert [e["step"] for e in events if e["event"] == "molt"] == [50, 100, 150, 200]


def test_resume_with_different_config_is_refused(tmp_path):
    train_mod.main(train_flags(tmp_path, "run"))
    with pytest.raises(ValueError):
        train_mod.main(train_flags(tmp_path, "run", *MOLT))


def test_transplant_freezes_attention_and_regrows_mlps(tmp_path):
    train_mod.main(train_flags(tmp_path, "core", *MOLT))
    core_path = tmp_path / "core" / "final.pt"
    summary = transplant.main(
        transplant_flags(tmp_path, "--core", str(core_path), "--run_name", "tx", "--label", "molt")
    )
    assert math.isfinite(summary["final_val_loss"])

    core = torch.load(core_path, weights_only=True)["model"]
    after = torch.load(tmp_path / "tx" / "final.pt", weights_only=True)["model"]
    for name, value in core.items():
        if ".attn." in name or "norm" in name:
            assert torch.equal(value, after[name]), f"{name} should be frozen"
        if ".mlp." in name:
            assert not torch.equal(value, after[name]), f"{name} should be re-grown"

    val_rows = [r for r in read_jsonl(tmp_path / "tx" / "metrics.jsonl") if r["split"] == "val"]
    assert val_rows[0]["step"] == 0 and val_rows[-1]["step"] == 20

    rand = transplant.main(
        transplant_flags(
            tmp_path,
            "--core",
            "random",
            "--like",
            str(core_path),
            "--run_name",
            "tx_rand",
            "--label",
            "random",
        )
    )
    assert rand["core"] == "random"


def test_transplant_reads_shards_from_memory_exactly_like_from_files(tmp_path):
    train_mod.main(train_flags(tmp_path, "core"))
    data = write_shards(tmp_path / "data")
    core = ("--core", str(tmp_path / "core" / "final.pt"))
    shards = ("--data_source", "shards", "--data_path", str(data))
    for run, flag, in_memory in (
        ("tx_files", "--no-data_in_memory", False),
        ("tx_memory", "--data_in_memory", True),
    ):
        transplant.main(transplant_flags(tmp_path, *core, *shards, "--run_name", run, flag))
        saved = json.loads((tmp_path / run / "config.json").read_text())
        assert saved["data_in_memory"] is in_memory
    a = torch.load(tmp_path / "tx_files" / "final.pt", weights_only=True)["model"]
    b = torch.load(tmp_path / "tx_memory" / "final.pt", weights_only=True)["model"]
    for name in a:
        assert torch.equal(a[name], b[name]), name


def test_probes_produce_all_scores(tmp_path):
    train_mod.main(train_flags(tmp_path, "core"))
    results = probe.main(
        [
            str(tmp_path / "core" / "final.pt"),
            "--data_source",
            "synthetic",
            "--seq_len",
            str(SEQ),
            "--n_batches",
            "2",
            "--batch_size",
            "4",
            "--device",
            "cpu",
        ]
    )
    scores = next(iter(results.values()))
    for key in ("induction_gain", "assoc_recall_acc", "icl_score", "cipher_icl_score"):
        assert key in scores and math.isfinite(scores[key]), key
    assert (tmp_path / "core" / "probes.json").exists()
