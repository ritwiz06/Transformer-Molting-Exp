# Experiment plan

Goal for the first public result: a preprint and a demo (D-002). Venue decided later.

## 1. Hypotheses

- **H1 (portability).** A core pretrained with MLP molting learns a new domain faster,
  when given fresh MLPs, than a core pretrained normally on the same tokens.
- **H2 (specificity).** The H1 gain is larger on a new domain than on the original
  domain, and is not reproduced by shedding attention, shedding a random 2/3 of block
  weights, or resetting only dormant MLP units.
- **H3 (in-context learning).** Molted models do more in-context learning (probes) at a
  given validation loss.
- **H4 (cost).** After grow-out, the molted model's own validation loss is within about
  3% of the standard model's.

## 2. Reading the results

| Pattern | Interpretation |
|:-|:-|
| molt_mlp beats standard on new domain, not on same domain; controls do not match | **supports the thesis** (portable core) |
| molt_mlp beats standard on both domains by a similar margin | "practised newborn" (C1): the core learned to work with fresh MLPs; useful, but not generality |
| ctrl_dormant matches molt_mlp | plasticity story (C3), not core formation |
| ctrl_random matches molt_mlp | amount shed matters, not the role split (C4) |
| ctrl_attn also helps | any reset helps (C5); the attention/MLP story is wrong |
| early gap that closes by 200M tokens | induction-circuit head start (C2) |
| nothing beats standard | no-go; write up the negative result with the transplant protocol |

Arms share their data, data order, initialization and schedule exactly, but on the GPU
their losses are not bit-identical: the order of sums changes from run to run and moved
the loss in the fourth decimal within 30 steps (D-040). That noise is far smaller than
the seed spread the go criteria are measured against.

## 3. Rungs

### Rung 0: pipeline (Mac, days 1–3)

- `pytest` passes.
- `bash experiments/mac_smoke.sh`: d6, 50M tokens of FineWeb-Edu, standard versus
  molt_mlp, then a 20M-token transplant to Vietnamese. Checks the whole path on real data.
  Not a result.

### Rung 1: kill test (Sol, by end of week 3)

Model d12 (85M non-embedding parameters, GPT-2 small shape), 2.5B FineWeb-Edu tokens per
core, 262,144 tokens per step (9,536 steps), WSD schedule with the last 20% decaying,
which is also the grow-out phase.

| Arm | Flags | Molts |
|:-|:-|:-|
| standard | `--molt.target none` | 0 |
| molt_mlp | `--molt.target mlp --molt.every 500` | 15 |
| molt_mlp_shrink | `... --molt.shrink 0.3` | 15 |
| ctrl_attn | `--molt.target attn --molt.every 500` | 15 |
| ctrl_random | `--molt.target random --molt.every 500` | 15 |
| ctrl_dormant | `--molt.target dormant --molt.every 500 --molt.dormant_share 0.01` | 15 |

`ctrl_dormant` resets the least-active 1% of each layer's MLP units at every molt (D-046).
Seed 0 ran it with ReDo's threshold instead (no `dormant_share`), which reset 4 units in
15 molts (D-044). A second seed 0 core under the share rule, `ctrl_dormant_share_s0`,
gives the rule two seeds (D-047).

For each core: transplant to Vietnamese (new domain) and to FineWeb-Edu (same domain),
200M tokens each, attention and norms frozen, MLPs re-initialized, MLPs plus embeddings
plus head trained; ICL probes. Plus `random_core` and `scratch` transplant baselines.
Seed 0 first, then seed 1 for every arm.

Launch: `experiments/killtest.sh <seed>` then `experiments/killtest_followups.sh <seed>`.

**Go if** (seed 0 and seed 1 agree):
- molt_mlp reaches standard's final Vietnamese loss with ≤ 1/1.5 of the tokens, or
  beats it on the probe suite by more than the seed spread; and
- the new-domain gain exceeds the same-domain gain; and
- no control matches molt_mlp; and
- molt_mlp's own final validation loss is within ~3% of standard's.

**No-go if** transplant curves overlap within seed spread for molt_mlp and
molt_mlp_shrink, or the validation-loss cost exceeds ~8% with no portability gain.

**Also read in every seed (D-045), with no setting changed:** each layer's mean MLP
activation in every arm's final model, because layer 0's MLP was nearly silent in
`molt_mlp_s0` (if `ctrl_random` and `ctrl_attn` show it too, the cause is resetting in
general; if only the two MLP-molting arms do, it is resetting MLPs); and the induction
probe for the molting arms (a silent layer 0 with working induction fits attention
routing around it; weak induction fits damage, C8). An effect that holds in both seeds
earns a figure.

### Rung 2: probes and analysis

Probe table and Figure 2 (ICL score against validation loss, per arm). Molt dynamics:
loss spike and recovery steps per molt (from `events.jsonl`); does recovery get faster
over successive molts? That would be direct evidence of attention adapting to the molt
regime.

### Rung 3: ablations (only if Rung 1 is a go)

Molt period K ∈ {250, 500, 1000, 2000}; round-robin (`--molt.layers roundrobin:3`);
skip layer 0 (`--molt.skip_layers 0`, C8); embedding molting (Chen et al. style);
no grow-out; rewarm length; matched-compute baseline.

### Rung 4: scale-up

d24 (302M non-embedding), about 7B tokens, two seeds, best K; closed-book QA to measure
the knowledge cost.

## 4. Figures

- **Figure 1:** new-domain validation loss against transplant tokens (log scale), one
  curve per core, mean and min–max over seeds. Inset: each core's own validation loss.
  `python -m molting.plot transplant runs/tx_fineweb2-vie_* --out figures/fig1.png`
- **Figure 1b:** the same for the same-domain transplant (control C1).
- **Figure 2:** ICL probe scores against validation loss, per arm.
- **Figure 3:** training loss with molt markers, and recovery steps per molt.
  `python -m molting.plot training runs/standard_s0 runs/molt_mlp_s0 --out figures/fig3.png`

## 5. Compute budget (estimates)

Training cost ≈ 6 × parameters × tokens. With untied embeddings the d12 model has about
162M parameters in total, and the 50,304-way output layer is a large share of the compute
at this size.

| Item | Estimate |
|:-|:-|
| one d12 core, 2.5B tokens | about 2.4e18 FLOPs; measured about 4.0 A100-hours |
| six arms × two seeds | about 48 A100-hours |
| transplants (16 per seed, 200M tokens each, measured 0.33 to 0.36 A100-hours each) | about 5.4 A100-hours per seed |
| Rung 1 total, two seeds | about 59 A100-hours |

Measured in session 04 on an A100-SXM4-80GB (`sol_throughput_d12_inmem`): a median of
182,560 tokens/s with the shards read into memory, so one core takes about 4.0 hours
including evaluations, checkpoints and start-up, inside one 6-hour job (D-041). Reading the
shards straight from scratch gave about 37,000 tokens/s, about 19 hours per core
(D-038). Measured in session 05: the 16 seed 0 transplants took 19 min 31 s to 21 min
50 s each, 5.4 A100-hours in all, including start-up and evaluations; the 6 probe jobs
took about 15 s each.

## 6. Data

| Dataset | Use | Prepared size |
|:-|:-|:-|
| FineWeb-Edu `sample-10BT` | pretraining; same-domain transplant | up to 10B tokens (the default), so 2.5B-token runs rarely repeat text |
| FineWeb-2 `vie_Latn` | new-domain transplant | 300M tokens |
| The Stack (dedup), Python | optional second new domain | 300M tokens; gated, accept terms first |

## 7. Timeline (from 2026-12-11)

| Week | Dates | Milestone |
|:-|:-|:-|
| 1 | Dec 11–17 | Rung 0 passes on Mac; Sol environment; data prepared |
| 2 | Dec 18–24 | Rung 1 seed 0 submitted and finished |
| 3 | Dec 25–31 | seed 1; **go/no-go decision** |
| 4–5 | Jan 1–14 | Rung 2 analysis; Rung 3 ablations queued |
| 6–7 | Jan 15–28 | preprint draft; demo v1 ("brain transplant" page) |
| 8+ | Feb | Rung 4 scale-up; venue choice |
