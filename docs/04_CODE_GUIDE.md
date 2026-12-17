# Code guide

How the code implements the plan, file by file, and how a run flows through it.

## 1. Layout

```
molting/
  config.py        RunConfig = ModelConfig + MoltConfig + DataConfig + TrainConfig; presets; CLI
  model.py         GPT; every parameter tagged with a kind (embed, attn, mlp, norm, head)
  molt.py          Molter: schedule, re-initialization, optimizer-moment reset, rewarm
  optim.py         AdamW with one param group per (kind, layer); LR schedules
  data.py          ShardStream (real data), SyntheticStream (tests)
  runtime.py       device, precision, seeding
  runlog.py        run directory, logs, checkpoints, summary
  train.py         pretraining loop                 python -m molting.train
  transplant.py    core transplant test             python -m molting.transplant
  probes.py        in-context learning probes (library)
  probe.py         probe runner                     python -m molting.probe
  plot.py          figures                          python -m molting.plot
  prepare_data.py  download and tokenize            python -m molting.prepare_data
tests/             pytest suite
slurm/             Sol job scripts
experiments/       multi-job launchers
```

## 2. The flow of one pretraining run (`train.py`)

1. **Config.** `resolve_run_config` builds a `RunConfig` from defaults, then `--config`
   file, then `--preset`, then individual flags (`--molt.every 500`). `validate` rejects
   settings that would make a meaningless run. The config is written to
   `runs/<name>/config.json`.
2. **Resume check.** If `ckpt_last.pt` exists, the run continues from it. A command
   whose config differs from the saved one is refused.
3. **Model.** `GPT(cfg.model)`, initialized from a generator seeded by `train.seed`, so
   every arm with the same seed starts from identical weights.
4. **Optimizer and Molter.** `build_optimizer` makes one AdamW group per (kind, layer).
   `Molter` is given the model, the optimizer and the molt config.
5. **Data.** `train_stream` draws random windows; `val_batches` is a fixed list drawn
   with seed 0, identical for every arm.
6. **Loop, per step:**
   - every `eval_every` steps: validation loss → `metrics.jsonl` (split `val`)
   - every `ckpt_every` steps: checkpoint (before any molt at that step)
   - if `molter.should_molt(step)`: molt, log the event, evaluate again (split
     `val_post_molt`) to record the drop
   - forward and backward over `grad_accum` micro-batches; clip gradients
   - stop, without saving, if the loss or gradient is not finite
   - `molter.before_optimizer_step` → `optimizer.step()` → `molter.after_optimizer_step`
     (applies the rewarm)
   - track the loss EMA and log "recovered" when it returns to its pre-molt value
7. **End.** `final.pt` (weights + config), `SUMMARY.md`.

## 3. Molting in detail (`molt.py`)

`Molter.molt(step)`:

1. `layers_for_event` picks the layers (all, or round-robin; minus `skip_layers`).
2. The target decides *which entries* to reset, as a map from tensor name to mask
   (`None` = whole tensor):
   - kinds (`mlp`, `attn`, ...): whole tensors of that kind in those layers
   - `random`: fixed random masks (drawn once per run) over attention and MLP matrices
   - `dormant`: rows of `mlp.fc` and columns of `mlp.proj` for units whose mean |activation|
     on a probe batch is at most `dormant_tau` × the layer mean; or, with `dormant_share`
     > 0, for that share of each layer's least-active units, ties going to the lower
     unit index (D-046)
3. For each entry: new value = fresh init (or shrink-and-perturb mix). Dormant
   `mlp.proj` columns are set to zero instead, as in ReDo.
4. AdamW moments of the reset entries are zeroed (`_zero_moments`).
5. The entries are registered for rewarm. For the next `rewarm_steps` optimizer steps,
   `after_optimizer_step` keeps only a fraction f = 1/R, 2/R, ..., 1 of their update.
   Because AdamW's update is proportional to the LR, this equals an LR warmup for exactly
   those entries.
6. Fresh values come from a CPU generator derived from (seed, "molt", event index) by
   `runtime.derived_generator`: identical on CUDA, MPS and CPU, and after resuming. Every
   other use of randomness (initialization, random masks, transplant re-initialization,
   random cores) has its own named stream, so no two uses can ever draw the same numbers
   (D-019).

## 4. Transplant (`transplant.py`)

Loads a core's `final.pt` (or a random model with `--core random --like ...`),
re-initializes `--reinit` kinds (default `mlp`), sets `requires_grad` only for `--train`
kinds (default `mlp+embed+head`), and trains with warmup then a constant LR. Evaluates at
about 24 log-spaced steps. Its data stream uses a different seed from pretraining, so a
same-domain transplant does not replay the core's own batches.

## 5. Probes (`probes.py`)

All probes run on a frozen model with no training. Random tokens are drawn only from ids
that exist in the training data's vocabulary (the model's padded ids are excluded).

| Probe | Sequence | Score |
|:-|:-|:-|
| `induction_copy` | 64 random tokens, repeated | loss on first copy minus loss on second copy; copy accuracy |
| `associative_recall` | 16 random key-value pairs, then 8 queried keys | accuracy of predicting the bound value (chance 1/16) |
| `icl_score` | natural text | loss at position ~50 minus loss at ~500 |
| `cipher_icl` | natural text under a random token substitution | same, on the substituted text |

## 6. Logs and files

| File | Written by | Content |
|:-|:-|:-|
| `config.json` | train, transplant | full settings |
| `sessions.jsonl` | `RunLogger` | one line per process start: host, git commit, dirty flag, versions, Slurm id |
| `train.log` | `RunLogger` | human-readable log |
| `metrics.jsonl` | train, transplant | `{"split": "train" or "val" or "val_post_molt", "step", "tokens", "loss", ...}` |
| `events.jsonl` | train, transplant | molt, recovered, not_recovered, checkpoint, resume, nonfinite, finished. After a resume, steps from the checkpoint on are replayed, so read it through `runlog.dedupe_events` |
| `ckpt_last.pt` | train | full training state for resume (written atomically) |
| `final.pt` | train, transplant | weights + config |
| `probes.json` | probe | probe scores |
| `SUMMARY.md` | train, transplant | final numbers |

## 7. Adding a new arm

1. If it is a new molt target, add it to `MoltConfig` (docstring and `kinds()`), add a
   selection method in `Molter` that returns `{tensor name: mask}`, and add a test in
   `tests/test_molt.py`.
2. Add the arm to `experiments/killtest_common.sh` (or a new launcher).
3. Record the reason in `docs/DECISIONS.md` and the runs in `docs/runs/RUN_REGISTRY.md`.

## 8. Tests

`pytest` runs everything in about a minute on a laptop CPU.

| File | Covers |
|:-|:-|
| `test_model.py` | parameter tagging, shapes, causality, reproducible init |
| `test_molt.py` | each target resets exactly the right entries and moments; shrink; schedule; rewarm; dormant detection; state round trip |
| `test_optim_and_config.py` | param groups, LR schedules, CLI precedence, config validation |
| `test_slurm_scripts.py` | the pretraining job's time limit lets two cores fit the class QOS's GPU-minute cap with 2 hours over the measured core time (D-041) |
| `test_runtime_and_logs.py` | named random streams never coincide; event de-duplication after resume |
| `test_data.py` | the in-memory shard reader gives exactly the file reader's batches, for the training stream and the dormant probe stream; both streams share one copy (D-038) |
| `test_end_to_end.py` | real training on synthetic data; molts at the right steps; resume after a simulated preemption gives bit-identical weights for the mlp, random and dormant targets, also with shards read into memory; transplant freezes attention and regrows MLPs; training and transplants match bit for bit whichever shard reader is used; probes run |
