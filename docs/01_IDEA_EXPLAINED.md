# The idea, explained

This document explains Molting from the ground up: what a Transformer's parts do, what
molting changes, why it might work, how we test it, and how to read the results.

## 1. The two halves of a Transformer block

A GPT-style model is a stack of identical blocks. Each block has two sub-layers:

- **Attention** decides *which earlier tokens to look at and what to copy from them*.
  It is how a model uses context: matching a name to its earlier mention, continuing a
  pattern it saw a few lines up, following a format given in the prompt.
- **The MLP** (also called the feed-forward block) transforms each position on its own.
  Interpretability work finds that MLPs behave largely like a key-value memory: they
  store associations learned from the training data, such as facts and common patterns.

So, roughly: **attention is the "how to use information" machinery, MLPs are the
"stored information".** The split is not perfectly clean (attention also stores some
knowledge, and MLPs also help with computation), which is one of the risks below.

In this codebase every parameter is labelled with its role (`embed`, `attn`, `mlp`,
`norm`, `head`) by `molting/model.py`, so we can act on one role at a time.

## 2. The problem Molting targets

In normal pretraining, attention and MLPs grow up together for the whole run. Attention
circuits are free to lean on the particular facts their MLPs happen to store. This is
like a student who memorizes answers alongside methods, and whose methods only work
because the answers are there.

Leading researchers describe the consequence in different words: models generalize worse
than people (Sutskever); we want a small "cognitive core" without the encyclopedia
(Karpathy); on ARC-AGI-3, reasoning only works where the model already has the relevant
knowledge (Chollet's team). All three point at reasoning being *entangled* with stored
knowledge.

## 3. What Molting does

Every `K` training steps, we throw away the MLPs (re-initialize them to random values, as
at step 0) and keep everything else. Training continues; the MLPs regrow their knowledge
from the data. After the last molt there is a *grow-out* phase (the final 20% of training)
with no molts, so the final model has fully grown MLPs.

```
step:      0 ......... K ......... 2K ........ ... ........ 0.8T ............ T
MLPs:      grow ...... shed+grow . shed+grow . ... ......... grow (no more molts)
attention: grows continuously, never reset
```

Three details make a molt gentle enough to train through (`molting/molt.py`):

1. **Optimizer reset:** AdamW keeps running averages of each weight's gradients. For
   the reset weights these are zeroed, since they describe weights that no longer exist.
2. **Rewarm:** for the next 200 steps, the reset weights take only a growing fraction of
   their normal update (1/200, 2/200, ...), like a learning-rate warmup for those weights
   only. This stops the first large, noisy gradients from damaging attention.
3. **Optional shrink-and-perturb:** instead of a full reset, new = 0.3 × old + 0.7 ×
   random (`--molt.shrink 0.3`). A softer molt.

## 4. Why it might work: selection by shedding

After each molt, the network's loss jumps up and then recovers. During recovery, the
gradient pushes attention towards whatever helps the *new, nearly empty* MLPs learn fast.
An attention circuit that only worked with the old MLPs' specific contents stops paying
off; one that works with *any* MLP contents keeps paying off. Over 15 molts, attention is
repeatedly selected for being reusable.

The same logic shows up elsewhere: languages passed through many generations of learners
become more regular, because irregular parts are hard to relearn (iterated learning);
"forget-and-relearn" training methods keep the features that are useful under many
conditions (Zhou et al., 2022).

## 5. How we test it: the transplant

If molting produced a portable core, it should show in a **brain transplant**:

1. Take the trained model's attention (and norms), freeze it.
2. Give it brand-new random MLPs.
3. Train only the MLPs (plus embeddings and output head) on a *new domain*, here
   Vietnamese web text, which the model never saw.
4. Measure how fast the new-domain loss falls (Figure 1, `molting/transplant.py`).

Prediction: the molted core reaches a given loss with fewer tokens than a normally
trained core.

We also run **in-context learning probes** on the intact models (`molting/probes.py`):
copying a repeated random sequence, recalling a value bound to a key earlier in the
context, and using context on text whose tokens are scrambled by a secret substitution
(so stored knowledge about tokens is useless). Prediction: molted models do relatively
more in-context work per unit of ordinary perplexity.

## 6. The controls, and what each one rules out

A positive result is only interesting if simpler explanations are excluded. Each control
is a separate training run that differs from the main arm in one way.

| Control | What it changes | If it matches the main arm, then... |
|:-|:-|:-|
| `standard` | no molts | (the baseline everything is compared to) |
| `ctrl_attn` | molt attention instead of MLPs | the benefit is from resetting *anything*, not MLPs specifically |
| `ctrl_random` | molt a random 2/3 of block weights (same amount as the MLPs) | it is the *amount* shed, not the attention/MLP split (Knowledge Evolution) |
| `ctrl_dormant` | at every molt, reset only the least-active 1% of each layer's MLP units (as in continual backprop). Seed 0 first used ReDo's rule, which resets only near-silent units and found almost none, so the rule was changed (D-044, D-046) | molting is only plasticity maintenance, not core formation |
| same-domain transplant | transplant into the *original* domain | the core simply practised working with fresh MLPs, a skill that helps in any transplant |
| `random_core` | transplant a random, untrained core | sets the floor |
| `scratch` | train a whole new model on the new domain | sets a reference curve |

Section 2 of `03_EXPERIMENT_PLAN.md` lists what result pattern supports which story.

## 7. What success and failure look like

- **Go:** at 124M scale, the molted core reaches the standard core's final new-domain
  loss with at least 1.5x fewer tokens (or wins the probe suite beyond seed noise), the
  gain over `standard` is larger on the new domain than on the same domain, the controls
  do not match it, and the molted model's own perplexity is at most ~3% worse.
- **No-go:** transplant curves overlap within seed noise for two molt periods, or the
  perplexity cost exceeds ~8% with no portability gain.
- **A negative result still teaches something:** that attention and MLPs cannot be
  separated by training pressure, which is evidence against "remove the knowledge, keep
  the core" plans. With the transplant protocol as a reusable test, that is a workshop
  paper.

## 8. Glossary

- **Pretraining:** training a model to predict the next token on a large text corpus.
- **Token:** a piece of text (about 3/4 of a word on average with the GPT-2 tokenizer).
- **Loss / perplexity:** how surprised the model is by the true next token (lower is
  better). Perplexity = e^loss.
- **Validation set:** held-out text never trained on, used to measure loss fairly.
- **Re-initialize:** overwrite weights with fresh random values from the same
  distribution used at the start of training.
- **AdamW:** the optimizer; it keeps per-weight running averages ("moments").
- **Learning rate (LR) and warmup:** step size of each update; warmup starts small and
  ramps up to avoid early instability. WSD = warmup, stable, decay.
- **In-context learning (ICL):** using information in the prompt, without weight
  updates.
- **Induction head:** an attention circuit that finds an earlier occurrence of the
  current token and predicts what followed it. The basis of copying and much ICL.
- **Seed:** the number that fixes all randomness; different seeds give the variation
  between otherwise identical runs.
- **Arm:** one experimental condition (for example, "molt MLPs every 500 steps").
- **Ablation:** an arm that removes or changes one ingredient to see if it matters.
