# Run registry

One row per run you launch, added when you launch it. Fill in the result from the run's
`SUMMARY.md` when it ends. The run directory itself (`runs/<name>/`) holds the full
record; this table is the index.

Status: `queued`, `running`, `done`, `failed` (say why in Notes), `superseded`.

| Run name | Date | Where (job id) | Purpose | Key flags | Status | Final val loss | Notes |
|:-|:-|:-|:-|:-|:-|:-|:-|
| `mac_smoke.sh`, attempt 1 | 2026-12-12 | Mac (no job id) | Rung 0 smoke: check the whole pipeline on real text | d6, seq_len 512, 65,536 tokens/step, 50M tokens; `mac_molt_mlp`: molt every 50 steps, rewarm 20 | failed | none | Stopped after data download, no training. Launched from a coding assistant session, it stopped when that session ended (D-023). Only `data/fineweb-edu-small` was written (120,124,264 train / 5,000,415 val tokens); no `runs/` folder. Log: `logs/mac_smoke.log` (not in git). |
| `mac_smoke.sh`, attempt 2 (placeholder) | to fill at launch | Mac (no job id) | Rung 0 smoke, restart | same as attempt 1 | queued | | Ritik launches it in his own Terminal (D-023). Log: `logs/mac_smoke_2026-12-12.log`. Creates `mac_standard`, `mac_molt_mlp`, `tx_vie_mac_standard` and `tx_vie_mac_molt_mlp`; give each its own row once it runs. |
