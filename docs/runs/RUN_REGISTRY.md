# Run registry

One row per run you launch, added when you launch it. Fill in the result from the run's
`SUMMARY.md` when it ends. The run directory itself (`runs/<name>/`) holds the full
record; this table is the index.

Status: `queued`, `running`, `done`, `failed` (say why in Notes), `superseded`.

| Run name | Date | Where (job id) | Purpose | Key flags | Status | Final val loss | Notes |
|:-|:-|:-|:-|:-|:-|:-|:-|
| `mac_smoke.sh`, attempt 1 | 2026-12-12 | Mac (no job id) | Rung 0 smoke: check the whole pipeline on real text | d6, seq_len 512, 65,536 tokens/step, 50M tokens; `mac_molt_mlp`: molt every 50 steps, rewarm 20 | failed | none | Stopped after data download, no training. Launched from a coding assistant session (D-023). The FineWeb-Edu data step most likely hung at exit (D-030); the end of that session then stopped the stuck process (D-031). Only `data/fineweb-edu-small` was written (120,124,264 train / 5,000,415 val tokens); no `runs/` folder. Log: `logs/mac_smoke.log` (not in git). |
| `mac_smoke.sh`, attempt 2 | 2026-12-13 | Mac (no job id) | Rung 0 smoke, restart | same as attempt 1 | failed | none | The Vietnamese data step wrote its files (30,184,287 train / 2,038,413 val tokens), then hung at interpreter exit in pyarrow's thread pool shutdown (D-030). Stopped by Ritik. No `runs/` folder. Log: `logs/mac_smoke_2026-12-12.log` (not in git). |
| `mac_smoke.sh`, attempt 3 | 2026-12-13 | Mac (no job id) | Rung 0 smoke, restart | same as attempt 1 | done | see the four rows below | Launched by Ritik in his own Terminal at 19:18; finished 2026-12-14 00:01, exit code 0 (not in the run records; Ritik's terminal showed the job as done, with no error status). Data steps skipped (`meta.json` present). All stages on commit `42441f6`, `git_dirty: false`. Checker: all checks passed. Two unrelated jobs shared the Mac, so throughput and wall clock are not clean. Log: `logs/mac_smoke_2026-12-13.log` (not in git). |
| `mac_standard` | 2026-12-13 | Mac (no job id) | Rung 0 smoke core, baseline | d6, seq_len 512, 65,536 tokens/step, 50M tokens, molt target none | done | 4.8059 | 762 steps; median 10,547 tok/s; 82.8 min. Pipeline check only. |
| `mac_molt_mlp` | 2026-12-13 | Mac (no job id) | Rung 0 smoke core, molting arm | as `mac_standard`, molt target mlp, every 50, rewarm 20 | done | 5.3172 | 12 molts at steps 50 to 600, each reset 14.37% of parameters; none in grow-out (from 609). Median 10,374 tok/s; 85.7 min. Pipeline check only. |
| `tx_vie_mac_standard` | 2026-12-13 | Mac (no job id) | Rung 0 smoke transplant to Vietnamese | core `mac_standard`; reinit mlp; train mlp+embed+head; 20M tokens | done | 1.7984 | Val 11.1539 at 0 tokens. 50.8 min. Not evidence for the thesis: no same-domain transplant (C1 untested), d6, one seed. |
| `tx_vie_mac_molt_mlp` | 2026-12-13 | Mac (no job id) | Rung 0 smoke transplant to Vietnamese | core `mac_molt_mlp`; reinit mlp; train mlp+embed+head; 20M tokens | done | 1.9288 | Val 6.0888 at 0 tokens; finished 2026-12-14. 63.6 min. Not evidence for the thesis: no same-domain transplant (C1 untested), d6, one seed. |
