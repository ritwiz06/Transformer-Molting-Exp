# How this project is documented

The goal: at any point, you (or a reviewer, or a future collaborator) can answer
*what was done, why, with which settings, and what happened*, without relying on memory.

## The five kinds of record

| Record | Where | When to update | What goes in it |
|:-|:-|:-|:-|
| Explanations | `docs/01`–`04` | when understanding changes | the idea, prior work, plan, code walkthrough |
| Decisions | `docs/DECISIONS.md` | whenever a choice is made that someone could question | context, the decision, alternatives, why |
| Session logs | `docs/sessions/YYYY-MM-DD_session-NN.md` | every session (defined below) | what was done, what was learned, what is next |
| Progress | `docs/PROGRESS.md` | end of each session | milestone checklist |
| Run records | `runs/<name>/` (automatic) and `docs/runs/RUN_REGISTRY.md` (by hand) | every run | config, logs, metrics, events, summary; one registry row per run |

## A working session, step by step

A session is one continuous working block. A new session, with a new log, starts when the
calendar date changes or when a new assistant conversation begins, whichever comes first.
A log is closed at the end of its block even if the work continues the next day: the
unfinished parts go in its "Next steps", and the new log links back to it (D-032).

1. Copy `docs/sessions/_TEMPLATE.md` to `docs/sessions/<date>_session-<NN>.md`.
2. Work. When you make a non-obvious choice, add a `D-xxx` entry to `docs/DECISIONS.md`
   and mention its number in the session log.
3. For every run you launch, add a row to `docs/runs/RUN_REGISTRY.md` (run name, Slurm
   job id, purpose). When it finishes, fill in the result from its `SUMMARY.md`.
4. Before stopping: run `pytest`, tick boxes in `docs/PROGRESS.md`, write "Next steps"
   in the session log, and commit.

## What every run records automatically

Each run directory (`runs/<run_name>/`) gets, without any manual step:

- `config.json`: every setting, so the run can be repeated exactly
- `sessions.jsonl`: one line per start or resume, with host, git commit, whether the
  working tree had uncommitted changes, library versions and Slurm job id
- `train.log`: the human-readable log
- `metrics.jsonl`: losses, learning rate, gradient norm and throughput by step
- `events.jsonl`: every molt (what was reset, how much), recoveries, checkpoints, resumes
- `SUMMARY.md`: final numbers, written when the run ends

Commit before launching runs you care about. The git commit is recorded in
`sessions.jsonl`, and `git_dirty: true` warns that the code that produced a result is
not exactly what is in the repository.

## Git and authorship

- Commit from your own machine with your own git identity (`git config user.name` and
  `user.email`). GitHub lists contributors from commit authors, so only you appear.
- Do not add co-author trailers or tool signatures to commit messages.
- Conference policies (ICML, NeurIPS, COLM) ask authors to disclose substantive use of AI
  tools in the paper itself. That is separate from git metadata; check the venue's policy
  when you write the paper.

First commit:

```bash
git init -b main
git add .
git commit -m "Molting: pipeline, controls, tests and documentation (Rung 0)"
git remote add origin git@github.com:<your-username>/<repo>.git
git push -u origin main
```

## Reading order

1. `01_IDEA_EXPLAINED.md` — what and why, in plain language
2. `02_PRIOR_WORK_AND_NOVELTY.md` — what exists, what is new, what could go wrong
3. `03_EXPERIMENT_PLAN.md` — the experiments and how to judge them
4. `04_CODE_GUIDE.md` — how the code implements the plan
5. `DECISIONS.md` — the reasoning behind each choice
