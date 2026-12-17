import pytest

from molting.config import (
    MoltConfig,
    RunConfig,
    TrainConfig,
    build_run_parser,
    resolve_run_config,
)
from molting.optim import build_optimizer, lr_at
from tests.helpers import tiny_model


def test_param_groups_are_homogeneous():
    opt = build_optimizer(tiny_model(), TrainConfig(weight_decay=0.1), "cpu")
    for group in opt.param_groups:
        if group["kind"] == "norm":
            assert group["weight_decay"] == 0.0
            assert all(p.dim() == 1 for p in group["params"])
        else:
            assert group["weight_decay"] == 0.1
            assert all(p.dim() == 2 for p in group["params"])


def test_include_filter_leaves_parameters_out():
    opt = build_optimizer(tiny_model(), TrainConfig(), "cpu", include=lambda i: i.kind == "mlp")
    assert {g["kind"] for g in opt.param_groups} == {"mlp"}


def test_wsd_schedule():
    cfg = TrainConfig(lr=1.0, warmup_steps=10, schedule="wsd", decay_frac=0.2, min_lr_frac=0.0)
    assert lr_at(0, 100, cfg) == pytest.approx(0.1)
    assert lr_at(9, 100, cfg) == pytest.approx(1.0)
    assert lr_at(50, 100, cfg) == pytest.approx(1.0)
    assert lr_at(80, 100, cfg) == pytest.approx(1.0)
    assert lr_at(90, 100, cfg) == pytest.approx(0.5)
    assert lr_at(100, 100, cfg) == pytest.approx(0.0)


def test_cosine_schedule_endpoints():
    cfg = TrainConfig(lr=1.0, warmup_steps=10, schedule="cosine", min_lr_frac=0.1)
    assert lr_at(10, 110, cfg) == pytest.approx(1.0)
    assert lr_at(110, 110, cfg) == pytest.approx(0.1)


def _parse(*flags):
    return resolve_run_config(build_run_parser("test").parse_args(list(flags)))


def test_cli_precedence_defaults_then_preset_then_flags():
    cfg = _parse(
        "--preset",
        "tiny",
        "--model.n_layer",
        "3",
        "--molt.target",
        "mlp",
        "--molt.every",
        "5",
        "--data.seq_len",
        "64",
        "--train.batch_tokens",
        "1024",
        "--train.compile",
        "false",
    )
    assert cfg.model.n_layer == 3  # flag beats preset
    assert cfg.model.d_model == 64  # from preset
    assert cfg.molt.target == "mlp" and cfg.molt.every == 5
    assert cfg.train.compile is False


def test_config_roundtrip():
    cfg = _parse("--preset", "tiny", "--data.seq_len", "64", "--train.batch_tokens", "1024")
    assert RunConfig.from_dict(cfg.to_dict()) == cfg


@pytest.mark.parametrize(
    "flags",
    [
        ("--preset", "tiny"),  # default seq_len 1024 exceeds tiny max_seq_len 128
        ("--preset", "tiny", "--data.seq_len", "64", "--train.batch_tokens", "1000"),
        (
            "--preset",
            "tiny",
            "--data.seq_len",
            "64",
            "--train.batch_tokens",
            "1024",
            "--molt.target",
            "mlp",
        ),  # molt target without molt.every
        (
            "--preset",
            "tiny",
            "--data.seq_len",
            "64",
            "--train.batch_tokens",
            "1024",
            "--molt.shrink",
            "1.5",
        ),
        (
            "--preset",
            "tiny",
            "--data.seq_len",
            "64",
            "--train.batch_tokens",
            "1024",
            "--molt.dormant_share",
            "1.0",
        ),  # would reset every unit
    ],
)
def test_invalid_configs_are_rejected(flags):
    with pytest.raises(ValueError):
        _parse(*flags)


def test_unknown_molt_kind_is_rejected():
    with pytest.raises(ValueError):
        MoltConfig(target="mlp+router").kinds()
