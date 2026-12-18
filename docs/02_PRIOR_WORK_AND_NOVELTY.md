# Prior work, novelty and red-team

Last updated: 2026-12-11 (session 01). Re-run the novelty search before writing the
paper; this area moves fast.

**How to read the evidence labels.** *Read*: the paper's text was opened in session 01. *Summary*: known only from a search-result summary, to be verified before
citing. *Background*: well-known work not re-opened in session 01.

## 1. Verdict

Molting is still **partially open**. No paper found periodically re-initializes MLP blocks
while keeping attention during language-model pretraining and then tests the resulting
attention core by transplanting it into fresh MLPs. But the *idea family* is old and
well cited, so the contribution must be framed as: a specific, functional split
(attention kept, MLPs shed) in LM pretraining, a transplant test of portability, and
controls showing it is not explained by forgetting in general, by plasticity, or by an
induction-circuit head start.

The original project report missed two close relatives (Knowledge Evolution and
Fortuitous Forgetting) and could not have seen two November and June 2026 papers that
bear directly on the design (What Survives the Reset; Can Scale Save Us From Plasticity
Loss). All four are now built into the plan.

## 2. Closest prior work

| Work | What it does | Difference from Molting | Risk it creates | Our answer |
|:-|:-|:-|:-|:-|
| **Knowledge Evolution** (Taha, Shrivastava, Davis, CVPR 2021) [Summary] | splits a network into a kept "fit" part and a "reset" part; re-initializes the reset part over many generations | vision, small datasets; the split is arbitrary, not functional; no transplant | "Molting is KE with a different split" | `ctrl_random`: same amount shed, random split |
| **Fortuitous Forgetting** (Zhou, Vani, Larochelle, Courville, ICLR 2022) [Summary] | forget-and-relearn framework: forgetting removes unwanted information, relearning reinforces features "consistently useful under different conditions"; unifies iterated learning and iterative pruning | general framework, not LM pretraining, not attention-versus-MLP | it is the conceptual parent of our selection argument | cite as the framework; our contribution is the instance and the tests |
| **Active forgetting** (Chen et al., NeurIPS 2023) [Summary] | resets token embeddings every K steps in pretraining (RoBERTa); better adaptation to new languages | resets embeddings, not MLPs | "Molting is active forgetting on a different layer" | molting the embeddings is a planned ablation; transplant test is new |
| **What Survives the Reset** (arXiv 2611.35333, Nov 2026) [Read: abstract and intro] | after pre-pretraining, the head start is carried by an **induction circuit**; grafting it into a random model recovers ~80% of the gain; a hand-built circuit recovers all; the advantage **fades** with longer training | one-time stage transfer, not periodic molting | an early transplant advantage may be "just induction heads", and may vanish at larger budgets | compare against the `standard` core (which also has induction heads), not only random; run transplant curves to 200M tokens; report the induction probe |
| **Can Scale Save Us From Plasticity Loss in LLMs?** (Hernandez-Garcia, Figliolia, Millidge, arXiv 2606.24752, Jun 2026) [Summary] | plasticity loss in GPT models of 5M to 314M non-embedding parameters, measured on held-out Vietnamese; models accumulate low-activity MLP units and lazy or collapsed attention heads | measures the problem; does not propose molting | a molting gain may be plain plasticity restoration | `ctrl_dormant`: the least-active 1% of each layer's MLP units at every molt; ReDo's threshold, used first in seed 0, reset almost nothing (D-044, D-046); Vietnamese as the new domain makes results comparable |
| **Procedural Pretraining** (arXiv 2601.21725) [Summary] | one-time transfer of attention-only or MLP-only weights from abstract-data pretraining; attention is the most consistent carrier, but on natural language (WikiText, C4) transferring MLPs was reported to work better | one-time, synthetic source data | the attention-as-core premise may not hold on natural language | the transplant test measures this directly; a null result is informative |
| **Training LMs via Neural Cellular Automata** (arXiv 2603.10055) [Summary] | reports attention carries general mechanisms, MLPs more domain-specific patterns | one-time transfer | supports the premise; also the main baseline family for "portable cores" | optional external baseline (Rung 3) |
| **Digital Metabolism / Regenerative Logic-Core Protocol** (arXiv 2601.10810) [Summary] | separates logic from facts by gradient reversal that makes facts undecodable | different mechanism, same goal | crowding of the "cognitive core" framing | cite; contrast mechanisms |
| **Attention Retrieves, MLP Memorizes** (arXiv 2506.01115) [Summary] | trains Transformers with frozen random attention or MLPs to separate roles | analysis, not training intervention | none; supports the role split | cite in background |
| Plasticity resets: continual backprop (Dohare et al., Nature 2024), ReDo (Sokar et al., ICML 2023), primacy bias (Nikishin et al., ICML 2022), shrink-and-perturb (Ash and Adams, NeurIPS 2020), zapping (arXiv 2310.07996) [Background] | reset units or layers to keep networks trainable | RL, vision or continual learning; not a portable-core claim | reviewers will ask "how is this different from ReDo?" | `ctrl_dormant` (a fixed share of the least-active units, as in continual backprop; ReDo's threshold found almost no units at d12, D-046); shrink option |

Sources:
[Knowledge Evolution](https://arxiv.org/abs/2103.05152) ·
[Fortuitous Forgetting](https://arxiv.org/abs/2202.00155) ·
[Active forgetting](https://arxiv.org/abs/2307.01163) ·
[What Survives the Reset](https://arxiv.org/abs/2611.35333) ·
[Plasticity loss in LLMs](https://arxiv.org/abs/2606.24752) ·
[Procedural Pretraining](https://arxiv.org/abs/2601.21725) ·
[NCA pretraining](https://arxiv.org/abs/2603.10055) ·
[Digital Metabolism](https://arxiv.org/abs/2601.10810) ·
[Attention Retrieves, MLP Memorizes](https://arxiv.org/abs/2506.01115) ·
[Reset It and Forget It](https://arxiv.org/abs/2310.07996)

## 3. Design critique (red-team)

These are the ways the experiment could produce a misleading result, and what the plan
does about each.

**C1. The "practised newborn" confound.** A molted core has worked with freshly
initialized MLPs 15 times. It may simply have learned to cope with fresh MLPs, a skill
that helps in *any* transplant, regardless of domain. That is not generality.
*Answer:* a same-domain transplant for every core. The generality claim needs the
molt-versus-standard gain on the **new** domain to exceed the gain on the same domain,
plus support from the probes, which involve no transplant at all.

**C2. Induction-circuit head start (2611.35333).** Early transplant advantages can come
from a single circuit and fade with budget. *Answer:* compare with the `standard` core,
which also has induction heads; run curves to 200M tokens and report the gap at several
budgets; log the induction probe for every core.

**C3. Plasticity, not portability (2606.24752).** *Answer:* `ctrl_dormant`, which resets
the least-active 1% of each layer's MLP units at every molt, as continual backprop does
(D-046). Seed 0 first ran it with ReDo's threshold, which reset 4 units in 15 molts:
at d12 near-silent units do not build up, and the activity measurement shows no natural
place for a higher threshold (D-044). A fixed share makes the control act at every molt.
If it matches molting, the honest paper is about plasticity, not cognitive cores.

**C4. Amount, not structure (Knowledge Evolution).** *Answer:* `ctrl_random`, which
sheds the same share of block weights (2/3) with no regard to role.

**C5. Any reset helps.** *Answer:* `ctrl_attn`, which should not help (or should hurt).

**C6. Too few molts.** The original plan's K=2000 steps gives 1 to 3 molts in 2.5B tokens,
depending on batch size, too few for any selection effect. *Answer:* K=500 at 262k
tokens per step gives 15 molts (D-006).

**C7. Unequal treatment of arms.** If the controls get a harsher optimizer reset or a
longer learning-rate dip than the main arm, a win could come from that alone. *Answer:*
one rule for all arms: zero moments for exactly the reset entries, and rewarm exactly
those entries (D-016). Same data order, same initialization, same validation batches.

**C8. Layer-0 MLP is part of the induction circuit** (2611.35333 finds layer 0 supplies a
constant the circuit needs). Molting MLP 0 may repeatedly break the circuit. *Answer:*
ablation `--molt.skip_layers 0` at Rung 3.

**C9. Seeds.** One seed proves nothing at this effect size. *Answer:* two seeds before
any claim; report min and max.

**C10. Random-core baseline mixes components.** `random_core` also has random embeddings
and head, so it is a floor, not a clean "attention only" comparison. The main comparison
(molt versus standard core) is unaffected.

## 4. Search log

Session 01 searches (2026-12-11): periodic MLP or FFN re-initialization during LM
pretraining; partial periodic re-initialization in Transformers; Knowledge Evolution;
Fortuitous Forgetting; FFN reset and plasticity 2025–2026; dormant-neuron resets in LLMs;
attention transplant into new MLPs; cognitive-core separation by re-initialization.
No direct match found. Not yet covered: OpenReview (ICLR 2027 submissions), GitHub code
search. Do these before writing the paper.
