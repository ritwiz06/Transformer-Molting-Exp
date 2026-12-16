"""Pretrain a GPT, optionally with molting.

Examples:
    # CPU smoke run on synthetic tokens (seconds)
    python -m molting.train --preset tiny --run_name smoke --data.source synthetic \
        --data.seq_len 128 --train.total_tokens 262144 --train.micro_batch 8 \
        --train.batch_tokens 4096 --train.warmup_steps 5 --train.eval_every 16 \
        --molt.target mlp --molt.every 16

    # Kill-test arm on Sol (see slurm/ and experiments/killtest.sh)
    python -m molting.train --preset d12 --run_name molt_mlp_k500_s0 \
        --molt.target mlp --molt.every 500

Resuming: if ``runs/<run_name>/ckpt_last.pt`` exists the run continues from it. Re-run
the exact same command; any flag that changes the saved config (including train.device
and train.compile) is refused, so one run directory always holds one experiment.
"""

from __future__ import annotations

import dataclasses
import json
import math
import time
from pathlib import Path
from typing import Any

import torch

from molting.config import RunConfig, build_run_parser, resolve_run_config
from molting.data import build_stream, fixed_batches, read_meta
from molting.model import GPT
from molting.molt import Molter
from molting.optim import build_optimizer, lr_at, set_lr
from molting.runlog import (
    RunLogger,
    load_checkpoint,
    save_checkpoint,
    write_json,
    write_summary,
)
from molting.runtime import (
    autocast_context,
    configure_backends,
    derived_generator,
    resolve_device,
    seed_everything,
)

LOSS_EMA_BETA = 0.95
# Seed offset of the dormant control's probe stream: its own stream, so drawing probe
# batches never shifts the training data order (D-016).
PROBE_STREAM_SEED_OFFSET = 99_991


@torch.no_grad()
def evaluate(model: torch.nn.Module, batches, device: torch.device, ctx) -> float:
    was_training = model.training
    model.eval()
    total = 0.0
    for x, y in batches:
        with ctx:
            _, loss = model(x.to(device), y.to(device))
        total += loss.item()
    model.train(was_training)
    return total / len(batches)


def _check_resume_config(saved: dict[str, Any], requested: RunConfig) -> None:
    req = requested.to_dict()
    for section in ("model", "molt", "data", "train"):
        if saved[section] != req[section]:
            diff = {
                k: (saved[section].get(k), v)
                for k, v in req[section].items()
                if saved[section].get(k) != v
            }
            raise ValueError(
                f"run exists with a different {section} config (saved, requested): {diff}. "
                "Use a new --run_name or delete the old run directory."
            )


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = build_run_parser("Pretrain a GPT with optional molting.").parse_args(argv)
    cfg = resolve_run_config(args)
    run_dir = Path(cfg.runs_dir) / cfg.run_name
    ckpt_path = run_dir / "ckpt_last.pt"
    config_path = run_dir / "config.json"
    resuming = ckpt_path.exists()
    if config_path.exists():
        _check_resume_config(json.loads(config_path.read_text()), cfg)

    log = RunLogger(run_dir)
    if not config_path.exists():
        write_json(config_path, cfg.to_dict())
    elif not resuming:
        # A previous attempt died before its first checkpoint. Its metric rows stay in
        # metrics.jsonl; plotting keeps only the last row per (split, step).
        log.event("restart_from_scratch")

    t, m, d = cfg.train, cfg.model, cfg.data
    device = resolve_device(t.device)
    configure_backends(device)
    seed_everything(t.seed)
    ctx = autocast_context(device, t.dtype)

    if d.source == "shards":
        data_vocab = int(read_meta(d.path)["vocab_size"])
        if data_vocab > m.vocab_size:
            raise ValueError(f"data vocab {data_vocab} exceeds model.vocab_size {m.vocab_size}")

    model = GPT(m)
    model.reset_all_parameters(derived_generator(t.seed, "init"))
    model.to(device)

    grad_accum = t.batch_tokens // (t.micro_batch * d.seq_len)
    total_steps = t.total_tokens // t.batch_tokens
    optimizer = build_optimizer(model, t, device.type)
    molter = Molter(model, optimizer, cfg.molt, total_steps, t.seed)
    train_stream = build_stream(d, "train", seed=t.seed)
    probe_stream = build_stream(d, "train", seed=t.seed + PROBE_STREAM_SEED_OFFSET)
    n_eval_batches = max(1, t.eval_tokens // (t.micro_batch * d.seq_len))
    val_batches = fixed_batches(d, "val", n_eval_batches, t.micro_batch, seed=0)

    start_step, loss_ema = 0, None
    pending_recovery: dict[str, float] | None = None
    if resuming:
        state = load_checkpoint(ckpt_path, map_location=device)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        molter.load_state_dict(state["molter"])
        train_stream.load_state_dict(state["train_stream"])
        probe_stream.load_state_dict(state["probe_stream"])
        torch.set_rng_state(state["torch_rng"].cpu())
        start_step = state["step"]
        loss_ema = state["loss_ema"]
        pending_recovery = state["pending_recovery"]
        log.event("resume", step=start_step)
        log.info(f"resumed from {ckpt_path} at step {start_step}")

    fwd = torch.compile(model) if t.compile else model
    planned = molter.planned_steps()
    log.info(f"run {cfg.run_name} on {device} | {cfg.notes}")
    log.info(
        f"params: {model.num_params(non_embedding=True) / 1e6:.2f}M non-embedding, "
        f"{model.num_params(non_embedding=False) / 1e6:.2f}M total"
    )
    log.info(
        f"steps {total_steps} x {t.batch_tokens} tokens (grad_accum {grad_accum}); "
        f"molt target={cfg.molt.target} events={len(planned)} "
        f"first={planned[:1]} last={planned[-1:]} growout_from={molter.molt_end}"
    )

    def checkpoint(step: int) -> None:
        save_checkpoint(
            ckpt_path,
            {
                "step": step,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "molter": molter.state_dict(),
                "train_stream": train_stream.state_dict(),
                "probe_stream": probe_stream.state_dict(),
                "torch_rng": torch.get_rng_state(),
                "loss_ema": loss_ema,
                "pending_recovery": pending_recovery,
                "config": cfg.to_dict(),
            },
        )
        log.event("checkpoint", step=step)

    t_start = time.time()
    t_last, tokens_since = time.time(), 0
    last_val = math.nan
    for step in range(start_step, total_steps + 1):
        is_last = step == total_steps

        if step % t.eval_every == 0 or is_last:
            last_val = evaluate(fwd, val_batches, device, ctx)
            log.metric(split="val", step=step, tokens=step * t.batch_tokens, loss=last_val)
            log.info(f"step {step:6d} | val loss {last_val:.4f}")

        if (step > start_step and step % t.ckpt_every == 0) or is_last:
            checkpoint(step)
        if is_last:
            break

        if molter.should_molt(step):
            if t.save_molt_checkpoints:
                torch.save(model.state_dict(), run_dir / f"weights_step{step}_pre_molt.pt")
            # Only the dormant control needs activations. Drawing its probe batch from a
            # separate stream keeps the training data order identical across arms.
            probe_x = None
            if cfg.molt.target == "dormant":
                probe_x = probe_stream.next_batch(t.micro_batch)[0].to(device)
            event = molter.molt(step, batch=probe_x, autocast=ctx)
            if pending_recovery is not None:
                log.event("not_recovered", step=step, **pending_recovery)
            pending_recovery = {"molt_step": step, "loss_ema_before": loss_ema}
            log.event("molt", **dataclasses.asdict(event), loss_ema_before=loss_ema)
            log.info(
                f"step {step:6d} | MOLT #{event.index} {event.target} layers={event.layers} "
                f"reset={event.frac_params_reset:.1%} of params, rel_change={event.rel_change:.3f}"
            )
            if t.save_molt_checkpoints:
                torch.save(model.state_dict(), run_dir / f"weights_step{step}_post_molt.pt")
            if t.eval_after_molt:
                # The regular eval above ran before this molt; this one shows the drop.
                post = evaluate(fwd, val_batches, device, ctx)
                log.metric(
                    split="val_post_molt", step=step, tokens=step * t.batch_tokens, loss=post
                )
                log.info(f"step {step:6d} | val loss right after molt {post:.4f}")

        base_lr = lr_at(step, total_steps, t)
        set_lr(optimizer, base_lr)

        loss_sum = torch.zeros((), device=device)
        for _ in range(grad_accum):
            x, y = train_stream.next_batch(t.micro_batch)
            with ctx:
                _, loss = fwd(x.to(device), y.to(device))
            (loss / grad_accum).backward()
            loss_sum += loss.detach()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), t.grad_clip)

        # Check before the update, so a bad step never reaches the weights or a checkpoint.
        # ckpt_last.pt keeps the last good state; fix the cause, then resubmit to resume.
        train_loss = (loss_sum / grad_accum).item()
        if not (math.isfinite(train_loss) and math.isfinite(float(grad_norm))):
            log.event("nonfinite", step=step, loss=train_loss, grad_norm=float(grad_norm))
            log.info(f"step {step:6d} | non-finite loss or gradient; stopping without saving")
            log.close()
            raise FloatingPointError(f"non-finite loss or gradient at step {step}")

        molter.before_optimizer_step(step)
        optimizer.step()
        molter.after_optimizer_step()
        optimizer.zero_grad(set_to_none=True)

        loss_ema = (
            train_loss
            if loss_ema is None
            else (LOSS_EMA_BETA * loss_ema + (1 - LOSS_EMA_BETA) * train_loss)
        )
        if (
            pending_recovery is not None
            and pending_recovery["loss_ema_before"] is not None
            and step > pending_recovery["molt_step"]
            and loss_ema <= pending_recovery["loss_ema_before"]
        ):
            log.event(
                "recovered",
                step=step,
                molt_step=pending_recovery["molt_step"],
                steps_to_recover=step - pending_recovery["molt_step"],
            )
            pending_recovery = None

        tokens_since += t.batch_tokens
        if step % t.log_every == 0:
            dt_s = max(time.time() - t_last, 1e-9)
            log.metric(
                split="train",
                step=step,
                tokens=(step + 1) * t.batch_tokens,
                loss=train_loss,
                loss_ema=loss_ema,
                lr=base_lr,
                grad_norm=float(grad_norm),
                tok_per_s=tokens_since / dt_s,
            )
            log.info(
                f"step {step:6d} | loss {train_loss:.4f} (ema {loss_ema:.4f}) | "
                f"lr {base_lr:.2e} | gnorm {float(grad_norm):.2f} | "
                f"{tokens_since / dt_s:,.0f} tok/s"
            )
            t_last, tokens_since = time.time(), 0

    torch.save({"model": model.state_dict(), "config": cfg.to_dict()}, run_dir / "final.pt")
    summary = {
        "run_name": cfg.run_name,
        "final_val_loss": round(last_val, 5),
        "final_train_loss_ema": None if loss_ema is None else round(loss_ema, 5),
        "total_steps": total_steps,
        "total_tokens": total_steps * t.batch_tokens,
        "molt_target": cfg.molt.target,
        "molt_events": molter.events_done,
        "non_embedding_params": model.num_params(non_embedding=True),
        "wall_time_min_this_session": round((time.time() - t_start) / 60, 2),
        "device": str(device),
    }
    write_summary(run_dir, f"Run summary: {cfg.run_name}", summary, notes=cfg.notes)
    log.event("finished", **summary)
    log.info(f"done | final val loss {last_val:.4f} | outputs in {run_dir}")
    log.close()
    return summary


if __name__ == "__main__":
    main()
