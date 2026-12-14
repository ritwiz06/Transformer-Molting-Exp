"""In-context learning probes.

Each probe scores a frozen model; none trains anything. They measure skills that should
live in a reusable attention core rather than in stored knowledge:

    induction_copy      repeat a random token sequence; how much better is the second copy
                        predicted than the first? (Olsson et al., 2022)
    associative_recall  random key/value token pairs, then queries; accuracy of recalling
                        the value bound to each queried key
    icl_score           on natural text: loss at an early position minus loss at a late
                        position (Olsson et al., 2022). Larger = more use of context
    cipher_icl          icl_score on text whose tokens are passed through a random
                        one-to-one substitution, so stored token knowledge is useless and
                        only in-context structure helps (lexinvariant-style)

Random tokens are drawn from ``token_range`` (default: all real vocabulary ids).
"""

from __future__ import annotations

import contextlib

import torch

from molting.model import GPT

Batch = tuple[torch.Tensor, torch.Tensor]


def _gen(seed: int) -> torch.Generator:
    g = torch.Generator()
    g.manual_seed(seed)
    return g


@torch.no_grad()
def induction_copy(
    model: GPT,
    device: torch.device,
    token_range: tuple[int, int],
    half: int = 64,
    batch: int = 16,
    seed: int = 0,
    ctx: contextlib.AbstractContextManager | None = None,
) -> dict[str, float]:
    lo, hi = token_range
    r = torch.randint(lo, hi, (batch, half), generator=_gen(seed))
    seq = torch.cat([r, r], dim=1).to(device)
    x, y = seq[:, :-1], seq[:, 1:]
    with ctx or contextlib.nullcontext():
        logits, loss = model(x, y, reduction="none")
    # Targets y[:, t] for t >= half are inside the second copy and predictable by copying;
    # y[:, half - 1] (start of the second copy) is not, so it is excluded from both parts.
    first = loss[:, : half - 1].mean().item()
    second = loss[:, half:].mean().item()
    acc = (logits[:, half:].argmax(-1) == y[:, half:]).float().mean().item()
    return {
        "induction_loss_first": first,
        "induction_loss_second": second,
        "induction_gain": first - second,
        "induction_copy_acc": acc,
    }


@torch.no_grad()
def associative_recall(
    model: GPT,
    device: torch.device,
    token_range: tuple[int, int],
    n_pairs: int = 16,
    n_queries: int = 8,
    batch: int = 16,
    seed: int = 1,
    ctx: contextlib.AbstractContextManager | None = None,
) -> dict[str, float]:
    lo, hi = token_range
    g = _gen(seed)
    keys = torch.stack([torch.randperm(hi - lo, generator=g)[:n_pairs] + lo for _ in range(batch)])
    values = torch.randint(lo, hi, (batch, n_pairs), generator=g)
    q = torch.randint(0, n_pairs, (batch, n_queries), generator=g)
    q_keys, q_vals = keys.gather(1, q), values.gather(1, q)
    context = torch.stack([keys, values], dim=2).reshape(batch, 2 * n_pairs)
    queries = torch.stack([q_keys, q_vals], dim=2).reshape(batch, 2 * n_queries)
    seq = torch.cat([context, queries], dim=1).to(device)
    x, y = seq[:, :-1], seq[:, 1:]
    with ctx or contextlib.nullcontext():
        logits, _ = model(x)
    # The value of query j sits at sequence index 2n + 2j + 1, i.e. target index 2n + 2j.
    pos = torch.tensor([2 * n_pairs + 2 * j for j in range(n_queries)], device=device)
    pred = logits[:, pos].argmax(-1)
    acc = (pred == y[:, pos]).float().mean().item()
    return {"assoc_recall_acc": acc, "assoc_recall_chance": 1.0 / n_pairs}


def _position_loss(
    model: GPT, batches: list[Batch], device: torch.device, ctx, transform=None
) -> torch.Tensor:
    """Mean loss at each position over ``batches``; ``transform`` maps token ids."""
    total, count = None, 0
    for x, y in batches:
        if transform is not None:
            x, y = transform(x), transform(y)
        with ctx or contextlib.nullcontext():
            _, loss = model(x.to(device), y.to(device), reduction="none")
        s = loss.sum(0).float().cpu()
        total = s if total is None else total + s
        count += loss.size(0)
    return total / count


def _early_late(curve: torch.Tensor, early: int, late: int, width: int = 5) -> tuple[float, float]:
    def window(c: int) -> float:
        return curve[max(0, c - width) : c + width + 1].mean().item()

    return window(early), window(late)


@torch.no_grad()
def icl_score(
    model: GPT,
    batches: list[Batch],
    device: torch.device,
    ctx=None,
    early: int = 50,
    late: int = 500,
) -> dict[str, float]:
    t = batches[0][0].size(1)
    late = min(late, t - 6)
    early = min(early, late // 10)
    curve = _position_loss(model, batches, device, ctx)
    e, la = _early_late(curve, early, late)
    return {
        "icl_loss_early": e,
        "icl_loss_late": la,
        "icl_score": e - la,
        "icl_pos_early": float(early),
        "icl_pos_late": float(late),
    }


@torch.no_grad()
def cipher_icl(
    model: GPT,
    batches: list[Batch],
    device: torch.device,
    vocab_size: int,
    ctx=None,
    seed: int = 2,
    early: int = 50,
    late: int = 500,
) -> dict[str, float]:
    perm = torch.randperm(vocab_size, generator=_gen(seed))
    t = batches[0][0].size(1)
    late = min(late, t - 6)
    early = min(early, late // 10)
    curve = _position_loss(model, batches, device, ctx, transform=lambda ids: perm[ids])
    e, la = _early_late(curve, early, late)
    return {"cipher_loss_early": e, "cipher_loss_late": la, "cipher_icl_score": e - la}


def run_all(
    model: GPT,
    device: torch.device,
    vocab_size: int,
    text_batches: list[Batch] | None = None,
    ctx=None,
) -> dict[str, float]:
    """All probes. Text-based probes run only when ``text_batches`` is given."""
    was_training = model.training
    model.eval()
    token_range = (0, vocab_size)
    out: dict[str, float] = {}
    out.update(induction_copy(model, device, token_range, ctx=ctx))
    out.update(associative_recall(model, device, token_range, ctx=ctx))
    if text_batches:
        out.update(icl_score(model, text_batches, device, ctx=ctx))
        out.update(cipher_icl(model, text_batches, device, vocab_size, ctx=ctx))
    model.train(was_training)
    return out
