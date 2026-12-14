"""End-to-end runs on synthetic tokens: pretrain (baseline and molting), resume after a
simulated preemption, transplant, and probe. About 20 seconds on a laptop CPU."""

import math

import pytest
import torch

import molting.train as train_mod
from molting import probe, transplant
from molting.runlog import dedupe_events, read_jsonl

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
def test_resume_after_preemption_matches_uninterrupted_run(tmp_path, monkeypatch, molt_flags):
    # The checkpoint at step 10 falls inside the rewarm window of the step-8 molt
    # (steps 8-13), so resuming from it needs the saved rewarm state; the later molts at
    # 16 and 24 need the saved probe stream (dormant) and the rebuilt masks (random).
    flags = (*molt_flags, "--molt.rewarm_steps", "6", "--train.ckpt_every", "10")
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


def test_resume_with_different_config_is_refused(tmp_path):
    train_mod.main(train_flags(tmp_path, "run"))
    with pytest.raises(ValueError):
        train_mod.main(train_flags(tmp_path, "run", *MOLT))


def test_transplant_freezes_attention_and_regrows_mlps(tmp_path):
    train_mod.main(train_flags(tmp_path, "core", *MOLT))
    core_path = tmp_path / "core" / "final.pt"
    common = [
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
    ]
    summary = transplant.main(
        ["--core", str(core_path), "--run_name", "tx", "--label", "molt", *common]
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
        [
            "--core",
            "random",
            "--like",
            str(core_path),
            "--run_name",
            "tx_rand",
            "--label",
            "random",
            *common,
        ]
    )
    assert rand["core"] == "random"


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
