# Rung 1, seed 1: pre-registration

Written on 2026-12-17, before seed 1's cores were submitted, and committed before any seed
1 result exists. It fixes how seed 1 will be read against the Rung 1 go criteria
(`docs/03_EXPERIMENT_PLAN.md`), given what seed 0 showed. Corrections go in a dated
addendum at the end; the text above it is not edited.

## What seed 1 runs

The same six arms, data, data order, schedule and follow-ups as seed 0, with
`--train.seed 1`. One difference: `ctrl_dormant` resets the least-active 1% of each
layer's MLP units at every molt (D-046), where seed 0 used ReDo's threshold, which reset 4
units in 15 molts (D-044).

## Measures, as used for seed 0 (session 05)

- **Token ratio:** the transplant tokens at the first validation evaluation whose loss is
  at most standard's final loss on the same domain, divided by the length of standard's
  transplant (199.9M tokens). "Never" if not reached within the transplant.
- **Gap at 200M:** an arm's final transplant validation loss minus standard's on the same
  domain. Negative means lower loss than standard.
- **Cost:** an arm's own final validation loss divided by standard's, minus 1.
- **Seed spread:** for one arm and one measure, the difference between its seed 0 and
  seed 1 values.

## Seed 0 against the go criteria

The plan's go rule needs all four criteria, with seed 0 and seed 1 agreeing.

| Criterion | Seed 0 | Met |
|:-|:-|:-|
| 1. molt_mlp reaches standard's final Vietnamese loss with at most 1/1.5 (0.67) of the tokens, or beats it on the probe suite by more than the seed spread | token ratio 0.73 (145.4M tokens). Probes: above standard on ICL score (0.244 against 0.196) and cipher ICL score (0.531 against 0.304); below on induction copy accuracy (0.097 against 0.702), induction gain (6.71 against 10.81) and associative recall (0.023 against 0.250) | token branch: no. Probe branch: no seed spread yet |
| 2. The new-domain gain exceeds the same-domain gain | token ratio 0.73 on the new domain against 0.53 on the same domain; gap at 200M -0.036 new against -0.039 same | no |
| 3. No control matches molt_mlp | new domain: ctrl_attn and ctrl_dormant never reach standard's loss, ctrl_random reaches it at 1.00; gaps at 200M +0.011, +0.002 and -0.002 against molt_mlp's -0.036 | yes |
| 4. molt_mlp's own final validation loss is within about 3% of standard's | 3.3365 against 3.1550, a cost of 5.8% | no |

No-go lines: the cost (5.8%) is below the 8% line. Whether the transplant curves of
molt_mlp and molt_mlp_shrink overlap within the seed spread needs seed 1.

Reading after seed 0: the plan's C1 row, "practised newborn". molt_mlp beats standard on
both domains, by more on the domain it was pretrained on. One seed; no conclusion (C9).

## What seed 1 would have to show

Seed 0 did not meet criteria 2 and 4 or the token branch of criterion 1. Because the go
rule needs both seeds to agree, seed 1 cannot make Rung 1 a go. It decides whether the
seed 0 reading stands.

- **The C1 reading stands** if, in seed 1, molt_mlp's new-domain token ratio is above
  0.67 and not smaller than its same-domain ratio.
- **The seeds disagree** if, in seed 1, molt_mlp's new-domain token ratio is at most 0.67
  and smaller than its same-domain ratio. Rung 1 is then unresolved, not a go: the plan
  has no rule for seeds that disagree, and Ritik decides whether a third seed is run. If
  only one of the two conditions holds, C1 is also unresolved.
- **Nothing beats standard** (the plan's last row) if, in seed 1, molt_mlp does not
  reach standard's final loss on either domain.
- **Criterion 3.** The plan does not define a match. Seed 0 was read with two measures,
  fixed here for seed 1: a control matches molt_mlp in a seed if its new-domain token
  ratio is at most molt_mlp's, or its new-domain gap at 200M is at most molt_mlp's. A
  match by ctrl_dormant points to C3, by ctrl_random to C4, by ctrl_attn to C5.
  ctrl_dormant's seed 1 result is for the new rule, which has no seed 0 run.
- **Criterion 4.** A cost of at most 3% in seed 1 disagrees with seed 0; above 8% with no
  portability gain crosses the no-go line.
- **Probe branch of criterion 1.** The plan does not say how the probe scores combine
  into "the probe suite", and in seed 0 molt_mlp is above standard on two of the five
  scores and below on three. Choosing a combination after seeing seed 0 would be choosing
  the result, so this note fixes the strict reading: the branch is met only if molt_mlp
  is above standard on all five scores, in both seeds, by more than the larger of the two
  arms' seed spreads on each score.

## Also read in seed 1 (D-045)

- **Layer 0 silence.** In seed 0 every layer 0 MLP unit of molt_mlp and of
  molt_mlp_shrink was quieter than the quietest layer 0 unit of standard, and no other arm
  showed this. It reproduces if the same holds in seed 1.
- **Copying collapse.** In seed 0 induction copy accuracy was lower in both MLP-molting
  arms (0.097 and 0.292) than in all four other arms (0.472 to 0.702). It reproduces if
  the same ordering holds in seed 1.

## Report after seed 1

Each measure above for both seeds side by side, with seed spreads; each criterion and
no-go line; per-layer MLP activation and the probe scores for every arm; and the
same-domain against new-domain comparison for every arm, which decides C1. No
interpretation until both seeds are in.

## Addendum, 2026-12-18

Written before any seed 1 result was read: three seed 1 cores had finished, none of
their follow-ups had run, and their numbers had not been looked at. Ritik decided to
also run the share rule for seed 0, as `ctrl_dormant_share_s0` (D-047). For the share
rule, criterion 3 and the D-045 readings use `ctrl_dormant_share_s0` and
`ctrl_dormant_s1` as its two seeds, with the same measures as every other arm, so the
line above saying the new rule has no seed 0 run no longer holds. `ctrl_dormant_s0`
(ReDo's rule) is reported on its own.
