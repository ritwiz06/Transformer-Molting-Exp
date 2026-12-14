import torch

from molting.runlog import dedupe_events
from molting.runtime import derived_generator


def _draw(g: torch.Generator) -> torch.Tensor:
    return torch.rand(8, generator=g)


def test_derived_generators_are_reproducible_and_separate():
    first, again = derived_generator(0, "molt", 6), derived_generator(0, "molt", 6)
    assert torch.equal(_draw(first), _draw(again))
    streams = [
        derived_generator(0, "molt", 6),
        derived_generator(0, "transplant_reinit"),
        derived_generator(0, "molt", 7),
        derived_generator(1, "molt", 6),
        derived_generator(0, "init"),
    ]
    draws = [_draw(g) for g in streams]
    for i in range(len(draws)):
        for j in range(i + 1, len(draws)):
            assert not torch.equal(draws[i], draws[j]), (i, j)


def test_dedupe_events_drops_events_replayed_after_resume():
    events = [
        {"event": "molt", "step": 8},
        {"event": "checkpoint", "step": 10},
        {"event": "recovered", "step": 11, "molt_step": 8},
        {"event": "resume", "step": 10},
        {"event": "recovered", "step": 11, "molt_step": 8},
        {"event": "molt", "step": 16},
    ]
    kept = dedupe_events(events)
    assert [(e["event"], e["step"]) for e in kept] == [
        ("molt", 8),
        ("checkpoint", 10),
        ("resume", 10),
        ("recovered", 11),
        ("molt", 16),
    ]
