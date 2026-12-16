"""Core transplant test: put a pretrained attention core into fresh MLPs and measure how
fast it learns a new domain.

Procedure (defaults):
    1. Load the core checkpoint (``final.pt`` from a pretraining run), or build a random
       model with the same shape (``--core random --like <final.pt>``).
    2. Re-initialize the parts named by ``--reinit`` (default: MLPs).
    3. Train only the parts named by ``--train`` (default: MLPs, embeddings, head); all
       other parameters are frozen (attention and norms by default).
    4. Evaluate new-domain validation loss at log-spaced token counts, so the learning
       curve can be plotted on a log axis (Figure 1).

The LR schedule is warmup-then-constant, so one run yields a whole learning curve; a
decayed schedule would make every budget need its own run (docs/DECISIONS.md, D-009).

Example:
    python -m molting.transplant --core runs/molt_mlp_k500_s0/final.pt \
        --data_path data/fineweb2-vie --label molt-mlp --run_name tx_vie_molt_mlp_s0
"""

from __future__ import annotations

import argparse
import dataclasses
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from molting.config import DataConfig, ModelConfig, TrainConfig
from molting.data import build_stream, fixed_batches, read_meta
from molting.model import GPT, KINDS
from molting.optim import build_optimizer, set_lr
from molting.runlog import RunLogger, load_checkpoint, write_json, write_summary
from molting.runtime import (
    autocast_context,
    configure_backends,
    derived_generator,
    resolve_device,
    seed_everything,
)
from molting.train import evaluate


@dataclass
class TransplantConfig:
    run_name: str = "transplant_debug"
    runs_dir: str = "runs"
    label: str = ""  # curve label in plots; runs sharing a label are averaged over seeds
    core: str = ""  # path to a final.pt, or "random"
    like: str = ""  # with core="random": a final.pt whose model shape to copy
    reinit: str = "mlp"  # kinds re-initialized before training, "+"-joined, or "none"
    train: str = "mlp+embed+head"  # kinds trained, "+"-joined, or "all"
    data_source: str = "shards"
    data_path: str = "data/fineweb2-vie"
    data_in_memory: bool = False  # read the shards into RAM once (D-038)
    seq_len: int = 1024
    tokens: int = 200_000_000
    micro_batch: int = 16
    batch_tokens: int = 131_072
    lr: float = 6e-4
    warmup_steps: int = 100
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    n_evals: int = 24
    eval_tokens: int = 2_097_152
    seed: int = 0
    device: str = "auto"
    dtype: str = "auto"
    compile: bool = False
    notes: str = ""


def parse_kinds(spec: str) -> set[str]:
    if spec == "none":
        return set()
    if spec == "all":
        return set(KINDS)
    kinds = {k.strip() for k in spec.split("+") if k.strip()}
    unknown = kinds - set(KINDS)
    if unknown:
        raise ValueError(f"unknown kinds {sorted(unknown)}; allowed {KINDS}")
    return kinds


def eval_steps(total_steps: int, n_evals: int) -> set[int]:
    """Step 0, the last step, and ``n_evals`` roughly log-spaced steps in between."""
    pts = np.geomspace(1, max(1, total_steps), num=max(2, n_evals))
    return {0, total_steps} | {int(round(p)) for p in pts}


def build_core(tc: TransplantConfig, device: torch.device) -> tuple[GPT, dict[str, Any]]:
    """Returns the model and a description of where its weights came from."""
    if tc.core == "random":
        if not tc.like:
            raise ValueError("--core random needs --like <final.pt> to copy the model shape")
        source = load_checkpoint(tc.like)
        model = GPT(ModelConfig(**source["config"]["model"]))
        model.reset_all_parameters(derived_generator(tc.seed, "random_core"))
        origin = {"core": "random", "shape_from": tc.like}
    else:
        source = load_checkpoint(tc.core)
        model = GPT(ModelConfig(**source["config"]["model"]))
        model.load_state_dict(source["model"])
        origin = {"core": tc.core, "core_run": source["config"]["run_name"]}
    return model.to(device), origin


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description="Transplant a pretrained core into fresh MLPs.")
    for f in dataclasses.fields(TransplantConfig):
        if f.type in ("bool", bool):
            parser.add_argument(
                f"--{f.name}", action=argparse.BooleanOptionalAction, default=f.default
            )
        else:
            conv = {"int": int, "float": float, "str": str}[str(f.type)]
            parser.add_argument(f"--{f.name}", type=conv, default=f.default)
    tc = TransplantConfig(**vars(parser.parse_args(argv)))
    if not tc.core:
        parser.error("--core is required (a final.pt path or 'random')")

    run_dir = Path(tc.runs_dir) / tc.run_name
    if (run_dir / "final.pt").exists():
        raise FileExistsError(f"{run_dir} already finished; choose a new --run_name")
    log = RunLogger(run_dir)
    write_json(run_dir / "config.json", {"kind": "transplant", **dataclasses.asdict(tc)})

    device = resolve_device(tc.device)
    configure_backends(device)
    seed_everything(tc.seed)
    ctx = autocast_context(device, tc.dtype)

    model, origin = build_core(tc, device)
    if tc.seq_len > model.cfg.max_seq_len:
        raise ValueError("seq_len exceeds the core's max_seq_len")
    if tc.data_source == "shards":
        data_vocab = int(read_meta(tc.data_path)["vocab_size"])
        if data_vocab > model.cfg.vocab_size:
            raise ValueError("new-domain vocab is larger than the core's vocab")

    reinit, trainable = parse_kinds(tc.reinit), parse_kinds(tc.train)
    gen = derived_generator(tc.seed, "transplant_reinit")
    with torch.no_grad():
        for info, p in model.param_infos():
            if info.kind in reinit:
                p.copy_(model.fresh_value(info.name, p.shape, gen).to(p.device, p.dtype))
    for info, p in model.param_infos():
        p.requires_grad_(info.kind in trainable)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())

    train_cfg = TrainConfig(
        lr=tc.lr,
        weight_decay=tc.weight_decay,
        warmup_steps=tc.warmup_steps,
        grad_clip=tc.grad_clip,
    )
    optimizer = build_optimizer(model, train_cfg, device.type)
    data_cfg = DataConfig(
        source=tc.data_source,
        path=tc.data_path,
        seq_len=tc.seq_len,
        synthetic_vocab=min(512, model.cfg.vocab_size),
        in_memory=tc.data_in_memory,
    )
    if tc.batch_tokens % (tc.micro_batch * tc.seq_len) != 0:
        raise ValueError("batch_tokens must be a multiple of micro_batch * seq_len")
    grad_accum = tc.batch_tokens // (tc.micro_batch * tc.seq_len)
    total_steps = max(1, tc.tokens // tc.batch_tokens)
    # Offset seed: a same-domain transplant must not replay the core's own pretraining
    # batches in the same order (control C1, docs/03_EXPERIMENT_PLAN.md).
    stream = build_stream(data_cfg, "train", seed=tc.seed + 1_000_003)
    n_eval_batches = max(1, tc.eval_tokens // (tc.micro_batch * tc.seq_len))
    val_batches = fixed_batches(data_cfg, "val", n_eval_batches, tc.micro_batch, seed=0)
    evals = eval_steps(total_steps, tc.n_evals)

    fwd = torch.compile(model) if tc.compile else model
    log.info(f"transplant {tc.run_name} | label={tc.label} | origin={origin}")
    log.info(
        f"reinit={sorted(reinit)} train={sorted(trainable)} | trainable params "
        f"{n_train / 1e6:.2f}M of {n_total / 1e6:.2f}M | {total_steps} steps x {tc.batch_tokens}"
    )
    log.event("start", origin=origin, n_trainable=n_train, n_total=n_total)

    t0 = time.time()
    last_val = math.nan
    for step in range(total_steps + 1):
        if step in evals:
            last_val = evaluate(fwd, val_batches, device, ctx)
            log.metric(split="val", step=step, tokens=step * tc.batch_tokens, loss=last_val)
            log.info(f"step {step:6d} | tokens {step * tc.batch_tokens:>12,} | val {last_val:.4f}")
        if step == total_steps:
            break
        lr = tc.lr * min(1.0, (step + 1) / max(1, tc.warmup_steps))
        set_lr(optimizer, lr)
        loss_sum = torch.zeros((), device=device)
        for _ in range(grad_accum):
            x, y = stream.next_batch(tc.micro_batch)
            with ctx:
                _, loss = fwd(x.to(device), y.to(device))
            (loss / grad_accum).backward()
            loss_sum += loss.detach()
        torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], tc.grad_clip
        )
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        if step % 50 == 0:
            log.metric(
                split="train",
                step=step,
                tokens=(step + 1) * tc.batch_tokens,
                loss=(loss_sum / grad_accum).item(),
                lr=lr,
            )

    torch.save(
        {"model": model.state_dict(), "transplant_config": dataclasses.asdict(tc)},
        run_dir / "final.pt",
    )
    summary = {
        "run_name": tc.run_name,
        "label": tc.label,
        **origin,
        "reinit": tc.reinit,
        "train": tc.train,
        "data_path": tc.data_path,
        "final_val_loss": round(last_val, 5),
        "tokens": total_steps * tc.batch_tokens,
        "trainable_params": n_train,
        "wall_time_min": round((time.time() - t0) / 60, 2),
    }
    write_summary(run_dir, f"Transplant summary: {tc.run_name}", summary, notes=tc.notes)
    log.event("finished", **summary)
    log.close()
    return summary


if __name__ == "__main__":
    main()
