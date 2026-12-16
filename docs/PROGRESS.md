# Progress

Update at the end of every session. Link the session log that completed each item.

## M0 · Foundations
- [x] Novelty re-check and red-team (session 01)
- [x] Experiment plan with controls and go/no-go criteria (session 01)
- [x] Codebase: model, molting and controls, training, transplant, probes, plots, data prep (session 01)
- [x] Test suite written (session 01)
- [x] Sol job scripts and kill-test launchers (session 01)
- [x] Documentation: explainer, prior work, plan, code guide, decisions (session 01)
- [x] `pytest` passes on the Mac (session 02: 47 passed after the restore; 64 with the guard)
- [x] First git commit and push to GitHub (session 02: `2d4f5b7` and `42441f6`, pushed by Ritik)

## M1 · Rung 0: pipeline on real data (Mac)
- [x] `experiments/mac_smoke.sh` completes (session 03: attempt 3; every checker check passed)
- [x] Molt spikes and recoveries look sane in `figures/mac_training.png` (session 03, Ritik's reading)
- [x] Throughput on MPS recorded in the session log (session 03; Mac shared, not clean numbers)

## M2 · Sol setup
- [x] `slurm/setup_env.sh` succeeds; `requirements-lock-sol.txt` committed (session 04: `c88401a`)
- [x] FineWeb-Edu (10B) and FineWeb-2 Vietnamese (300M) tokenized on scratch (session 04: 9.93B and 303M train tokens)
- [x] One short d12 test job: measured tokens/s, memory; compute table updated (session 04: 182,560 tok/s, about 4.0 A100-hours per core, D-038)

## M3 · Rung 1: kill test
- [x] Seed 0: six cores (session 05: all finished on `bdb5668`, checker passed; the dormant control reset almost nothing, a question for Ritik)
- [x] Seed 0: transplants, baselines and probes (session 05: all 22 done, checker passed on all 16 transplants)
- [ ] Seed 1: six cores, transplants, probes
- [ ] Figures 1, 1b, 2, 3
- [ ] **Go / no-go decision** recorded in DECISIONS.md

## M4 · Rung 2–3: analysis and ablations (if go)
- [ ] Recovery-speed analysis across molts
- [ ] K sweep, round-robin, skip layer 0, embedding molting, no grow-out

## M5 · Write-up and demo
- [ ] Fresh novelty search (OpenReview, GitHub)
- [ ] Preprint draft
- [ ] "Brain transplant" demo page

## M6 · Rung 4: scale-up
- [ ] d24, ~7B tokens, two seeds
