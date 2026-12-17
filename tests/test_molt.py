import json
import subprocess
from pathlib import Path

import pytest
import torch

import molting.train as train_mod
from molting.config import MoltConfig, build_run_parser, resolve_run_config
from molting.molt import Molter, growout_start, molt_steps
from molting.runlog import read_jsonl
from tests.helpers import model_opt_molter, random_tokens, snapshot
from tests.test_end_to_end import MOLT, train_flags

REPO = Path(__file__).resolve().parents[1]


def moments_zero(opt, p, mask=None) -> bool:
    state = opt.state[p]
    sel = (lambda t: t) if mask is None else (lambda t: t[mask])
    return all((sel(state[k]) == 0).all() for k in ("exp_avg", "exp_avg_sq"))


def test_mlp_molt_touches_only_mlp_parameters_and_their_optimizer_moments():
    model, opt, molter = model_opt_molter("mlp")
    before = snapshot(model)
    event = molter.molt(step=10)
    for info, p in model.param_infos():
        is_mlp = info.kind == "mlp"
        assert (not torch.equal(p, before[info.name])) == is_mlp, info.name
        assert moments_zero(opt, p) == is_mlp, info.name
    assert event.layers == [0, 1]
    assert event.tensors == sorted(n for n in before if ".mlp." in n)
    assert 0.0 < event.frac_params_reset < 1.0


def test_full_molt_draws_from_the_models_initializer():
    model, _, molter = model_opt_molter("mlp")
    molter.molt(step=10)
    gen = molter._generator(0)
    for info, p in model.params_of({"mlp"}, {0, 1}):
        assert torch.equal(p, model.fresh_value(info.name, p.shape, gen)), info.name


def test_shrink_interpolates_between_old_and_fresh_values():
    model, _, molter = model_opt_molter("mlp", shrink=0.25)
    before = snapshot(model)
    molter.molt(step=10)
    gen = molter._generator(0)
    for info, p in model.params_of({"mlp"}, {0, 1}):
        fresh = model.fresh_value(info.name, p.shape, gen)
        expected = 0.25 * before[info.name] + 0.75 * fresh
        assert torch.allclose(p, expected, atol=1e-6), info.name


def test_attention_control_touches_only_attention():
    model, _, molter = model_opt_molter("attn")
    before = snapshot(model)
    molter.molt(step=10)
    for info, p in model.param_infos():
        assert (not torch.equal(p, before[info.name])) == (info.kind == "attn"), info.name


def test_roundrobin_and_skip_layers():
    _, _, molter = model_opt_molter("mlp", layers="roundrobin:2")
    assert [molter.layers_for_event(i) for i in range(3)] == [[0], [1], [0]]
    _, _, molter = model_opt_molter("mlp", skip_layers="0")
    assert molter.layers_for_event(0) == [1]


def test_schedule_respects_start_and_growout():
    _, _, molter = model_opt_molter("mlp", start=20, growout_frac=0.2, total_steps=100)
    assert molter.molt_end == 80
    assert molter.planned_steps() == [20, 30, 40, 50, 60, 70]


def test_no_molts_for_baseline():
    _, _, molter = model_opt_molter("none")
    assert molter.planned_steps() == []


def test_molt_steps_matches_the_molts_of_a_real_run(tmp_path):
    # Molting from step 10 skips step 8, and grow-out from step 32 (0.8 x 40) ends it, so
    # the run molts at 16 and 24 only.
    train_mod.main(train_flags(tmp_path, "molt", *MOLT, "--molt.start", "10"))
    run = tmp_path / "molt"
    config = json.loads((run / "config.json").read_text())
    total_steps = config["train"]["total_tokens"] // config["train"]["batch_tokens"]
    actual = [e["step"] for e in read_jsonl(run / "events.jsonl") if e["event"] == "molt"]
    cfg = MoltConfig(**config["molt"])
    assert actual == [16, 24]
    assert molt_steps(cfg, total_steps) == actual
    assert growout_start(cfg, total_steps) == 32


def _fake_update(model, step_size: float = 1.0) -> dict[str, torch.Tensor]:
    """Stand-in for optimizer.step(): add ``step_size`` to every parameter."""
    before = snapshot(model)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(step_size)
    return before


def test_rewarm_keeps_a_growing_fraction_of_the_update_for_molted_tensors():
    model, _, molter = model_opt_molter("mlp", rewarm_steps=4)
    molter.molt(step=10)
    for step, expected in ((10, 0.25), (11, 0.5), (12, 0.75), (13, 1.0)):
        molter.before_optimizer_step(step)
        before = _fake_update(model)
        molter.after_optimizer_step()
        for info, p in model.param_infos():
            want = expected if info.kind == "mlp" else 1.0
            assert torch.allclose(p - before[info.name], torch.full_like(p, want)), (step, info)
    assert molter.rewarming() == []


def test_rewarm_is_entrywise_for_partial_resets():
    model, _, molter = model_opt_molter("random", random_frac=0.5, rewarm_steps=4)
    molter.molt(step=10)
    molter.before_optimizer_step(10)
    before = _fake_update(model)
    molter.after_optimizer_step()
    for info, p in model.params_of({"attn", "mlp"}):
        mask = molter._random_masks[info.name]
        delta = p - before[info.name]
        assert torch.allclose(delta[mask], torch.full_like(delta[mask], 0.25))
        assert torch.allclose(delta[~mask], torch.full_like(delta[~mask], 1.0))


def test_random_control_resets_masked_entries_only():
    model, opt, molter = model_opt_molter("random", random_frac=0.5)
    before = snapshot(model)
    event = molter.molt(step=10)
    masks = molter._random_masks
    total = 0
    for info, p in model.param_infos():
        if info.kind in ("attn", "mlp"):
            mask = masks[info.name]
            assert not ((p != before[info.name]) & ~mask).any(), info.name
            assert moments_zero(opt, p, mask), info.name
            assert not moments_zero(opt, p, ~mask), info.name
            total += p.numel()
        else:
            assert torch.equal(p, before[info.name]), info.name
    assert event.n_params_reset / total == pytest.approx(0.5, abs=0.05)


def test_dormant_control_resets_dead_units_only():
    model, _, molter = model_opt_molter("dormant", dormant_tau=1e-3)
    fc0 = model.blocks[0].mlp.fc.weight
    with torch.no_grad():
        fc0[:5].zero_()  # GELU(0) = 0, so these five units are exactly dormant
    before = snapshot(model)
    event = molter.molt(step=10, batch=random_tokens(4, 16))
    proj0 = model.blocks[0].mlp.proj.weight
    assert event.n_dormant_units == 5
    assert (fc0[:5] != 0).any(dim=1).all()
    assert torch.equal(fc0[5:], before["blocks.0.mlp.fc.weight"][5:])
    assert (proj0[:, :5] == 0).all()
    assert torch.equal(proj0[:, 5:], before["blocks.0.mlp.proj.weight"][:, 5:])
    assert not model.blocks[0].mlp.track_activations
    assert molter.rewarming() == ["blocks.0.mlp.fc.weight", "blocks.0.mlp.proj.weight"]


def test_dormant_control_requires_a_batch():
    _, _, molter = model_opt_molter("dormant")
    with pytest.raises(ValueError):
        molter.molt(step=10)


def _unit_activity(model, batch: torch.Tensor) -> list[torch.Tensor]:
    """Each layer's mean |activation| per MLP unit on ``batch``, in eval mode."""
    for block in model.blocks:
        block.mlp.track_activations = True
    model.eval()
    with torch.no_grad():
        model(batch)
    model.train()
    acts = []
    for block in model.blocks:
        block.mlp.track_activations = False
        acts.append(block.mlp.last_act_absmean)
        block.mlp.last_act_absmean = None
    return acts


def _reset_units(model, layer: int) -> torch.Tensor:
    """Units whose outgoing weights are all zero: the ones a dormant molt reset."""
    return (model.blocks[layer].mlp.proj.weight == 0).all(dim=0)


def test_dormant_share_resets_the_least_active_units_of_every_layer():
    model, _, molter = model_opt_molter("dormant", dormant_share=0.02)  # 5 of 256 units
    batch = random_tokens(4, 16)
    with torch.no_grad():
        model.blocks[0].mlp.fc.weight[:5].zero_()  # exactly silent, so the least active
    acts = _unit_activity(model, batch)
    event = molter.molt(step=10, batch=batch)
    assert event.n_dormant_units == 5 * len(model.blocks)
    assert _reset_units(model, 0)[:5].all()
    for i, act in enumerate(acts):
        reset = _reset_units(model, i)
        assert int(reset.sum()) == 5
        assert act[reset].max() <= act[~reset].min()


def test_dormant_share_breaks_ties_by_unit_index():
    model, _, molter = model_opt_molter("dormant", dormant_share=0.02)
    with torch.no_grad():
        model.blocks[0].mlp.fc.weight[:8].zero_()  # eight equally silent units, five reset
    molter.molt(step=10, batch=random_tokens(4, 16))
    assert _reset_units(model, 0).nonzero().flatten().tolist() == [0, 1, 2, 3, 4]


def test_killtest_dormant_arm_resets_a_fixed_share_of_units():
    """The Rung 1 dormant control resets each layer's least-active 1% of MLP units (D-046)."""
    script = (
        "source experiments/killtest_common.sh; "
        'for i in "${!ARM_NAMES[@]}"; do [[ "${ARM_NAMES[$i]}" == ctrl_dormant ]] '
        '&& echo "${PRETRAIN_COMMON[*]} ${ARM_FLAGS[$i]}"; done'
    )
    out = subprocess.run(["bash", "-c", script], cwd=REPO, capture_output=True, text=True)
    cfg = resolve_run_config(build_run_parser("test").parse_args(out.stdout.split()))
    assert cfg.molt.target == "dormant"
    assert cfg.molt.dormant_share == pytest.approx(0.01)


@pytest.mark.parametrize("target", ["mlp", "random"])
def test_state_dict_roundtrip(target):
    model, opt, molter = model_opt_molter(target, rewarm_steps=4)
    molter.molt(step=10)
    restored = Molter(model, opt, molter.cfg, molter.total_steps, seed=0)
    restored.load_state_dict(molter.state_dict())
    assert restored.events_done == 1
    assert restored.rewarming() == molter.rewarming()
    for name in molter.rewarming():
        a, b = molter._rewarm[name], restored._rewarm[name]
        assert a.molt_step == b.molt_step
        assert (a.mask is None and b.mask is None) or torch.equal(a.mask, b.mask)
