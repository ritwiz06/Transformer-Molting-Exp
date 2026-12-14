# Molting Transformers

**Shed the knowledge, keep the mind.** During pretraining, periodically re-initialize
("molt") a Transformer's MLP blocks while keeping its attention. Then test whether the
attention that survives many molts is a more *portable* core: one that learns a new
domain faster when given fresh MLPs, and that does more in-context learning.

Status: research code at Rung 0 (pipeline built, not yet run on real data).
See [docs/PROGRESS.md](docs/PROGRESS.md).

## Start here

| If you want to... | Read |
|:-|:-|
| understand the idea in plain language | [docs/01_IDEA_EXPLAINED.md](docs/01_IDEA_EXPLAINED.md) |
| know what is already published and where the risks are | [docs/02_PRIOR_WORK_AND_NOVELTY.md](docs/02_PRIOR_WORK_AND_NOVELTY.md) |
| see the experiments, controls and go/no-go criteria | [docs/03_EXPERIMENT_PLAN.md](docs/03_EXPERIMENT_PLAN.md) |
| understand the code file by file | [docs/04_CODE_GUIDE.md](docs/04_CODE_GUIDE.md) |
| know why something was done a certain way | [docs/DECISIONS.md](docs/DECISIONS.md) |
| see what happened in each working session | [docs/sessions/](docs/sessions/) |
| track runs | [docs/runs/RUN_REGISTRY.md](docs/runs/RUN_REGISTRY.md) |

## Quickstart on a Mac

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install torch
pip install -e ".[data,plot,dev]"
pytest                                   # about 1 minute on a laptop CPU
```

Smoke run on synthetic tokens (seconds, no downloads):

```bash
python -m molting.train --preset tiny --run_name smoke --data.source synthetic \
    --data.seq_len 128 --train.total_tokens 262144 --train.micro_batch 8 \
    --train.batch_tokens 4096 --train.warmup_steps 5 --train.eval_every 16 \
    --train.eval_tokens 16384 --molt.target mlp --molt.every 16 --molt.rewarm_steps 4
```

Real-data pipeline check on the Mac GPU (about 1 to 2 hours, 2 GB disk):
`bash experiments/mac_smoke.sh`.

## Running on ASU Sol

```bash
bash slurm/setup_env.sh                                  # once, on a login node
mkdir -p /scratch/$USER/molting-data && ln -s /scratch/$USER/molting-data data
sbatch slurm/prepare_data.sbatch --preset fineweb-edu
sbatch slurm/prepare_data.sbatch --preset fineweb2-vie --max_tokens 300000000
DRY_RUN=1 bash experiments/killtest.sh 0                 # check the commands first
bash experiments/killtest.sh 0                           # stage 1: pretrain six arms
bash experiments/killtest_followups.sh 0                 # stage 2: after cores finish
```

## Repository layout

```
molting/         library and entry points (python -m molting.<train|transplant|probe|plot|prepare_data>)
tests/           pytest suite: unit tests and end-to-end runs on synthetic data
slurm/           Sol job scripts
experiments/     scripts that launch a whole experiment (kill test, Mac smoke run)
docs/            explanations, plan, decisions, session logs, run registry
runs/            one directory per run (git-ignored; summaries go to docs/runs/)
data/            tokenized datasets (git-ignored)
figures/         generated figures
```

## Data and governance

Only public, licensed datasets are used (FineWeb-Edu, FineWeb-2, The Stack). No ASU,
personal or restricted data goes into this project. See
[docs/DECISIONS.md](docs/DECISIONS.md), D-007.

## Author

Ritik.
