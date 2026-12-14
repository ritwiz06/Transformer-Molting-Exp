import pytest
import torch

from molting.model import KINDS, classify_param
from molting.runtime import seeded_generator
from tests.helpers import TINY_VOCAB, random_tokens, tiny_model


def test_every_parameter_is_classified_exactly_once():
    model = tiny_model()
    infos = [info for info, _ in model.param_infos()]
    names = [i.name for i in infos]
    assert len(names) == len(set(names))
    assert {i.kind for i in infos} == set(KINDS)
    counted = sum(p.numel() for _, p in model.param_infos())
    assert counted == sum(p.numel() for p in model.parameters())


@pytest.mark.parametrize(
    "name, kind, layer",
    [
        ("wte.weight", "embed", None),
        ("lm_head.weight", "head", None),
        ("final_norm.weight", "norm", None),
        ("blocks.3.attn.qkv.weight", "attn", 3),
        ("blocks.0.attn_norm.weight", "norm", 0),
        ("blocks.11.mlp.proj.weight", "mlp", 11),
        ("blocks.2.mlp_norm.weight", "norm", 2),
    ],
)
def test_classify_param(name, kind, layer):
    info = classify_param(name)
    assert (info.kind, info.layer) == (kind, layer)


def test_classify_unknown_parameter_raises():
    with pytest.raises(ValueError):
        classify_param("blocks.0.router.weight")


def test_forward_shapes():
    model = tiny_model()
    x = random_tokens(2, 16)
    logits, loss = model(x, x)
    assert logits.shape == (2, 16, TINY_VOCAB)
    assert loss.ndim == 0
    _, per_token = model(x, x, reduction="none")
    assert per_token.shape == (2, 16)


def test_model_is_causal():
    model = tiny_model()
    x = random_tokens(2, 16)
    x2 = x.clone()
    x2[:, -1] = (x2[:, -1] + 1) % TINY_VOCAB
    logits1, _ = model(x)
    logits2, _ = model(x2)
    assert torch.allclose(logits1[:, :-1], logits2[:, :-1], atol=1e-5)
    assert not torch.allclose(logits1[:, -1], logits2[:, -1])


def test_seeded_init_is_reproducible():
    a, b = tiny_model(seed=1), tiny_model(seed=2)
    a.reset_all_parameters(seeded_generator(7))
    b.reset_all_parameters(seeded_generator(7))
    for (na, pa), (_, pb) in zip(a.named_parameters(), b.named_parameters(), strict=True):
        assert torch.equal(pa, pb), na


def test_residual_projections_use_scaled_init():
    model = tiny_model()
    base = model.cfg.init_std
    assert model.init_std("blocks.0.mlp.fc.weight") == base
    assert model.init_std("blocks.0.mlp.proj.weight") < base
    assert model.init_std("blocks.0.attn.proj.weight") < base
    assert model.init_std("blocks.0.attn_norm.weight") is None
