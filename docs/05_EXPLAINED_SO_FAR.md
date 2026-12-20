# Explained so far

Ritik's learning document: the whole project in plain words, kept up to date at the end of
every session (D-025). Every technical term gets a one-line definition the first time it
appears or in the glossary at the end. Where something is not yet checked, it says
"to confirm".

Last updated: session 04 (2026-12-15).

## 1. The project in one page

**The question.** A GPT-style model is a stack of blocks, and each block has two parts:
*attention* (the part that decides which earlier words to look at and what to take from
them) and the *MLP* (a small two-layer network applied to each position on its own, which
research suggests stores much of the model's learned facts). In normal training the two
grow up together, so attention may come to depend on the particular facts its MLPs hold.
We ask: if we keep throwing the MLPs away during training while keeping attention, does
attention become a more reusable "core" that can be paired with brand-new MLPs and learn a
new subject faster?

**The method.**
1. *Molting.* Every K = 500 training steps (a step is one update of the weights), the MLPs
   are re-initialized: overwritten with fresh random values, as at the very start.
   Attention, the embeddings (the table that turns each token into a vector) and the norms
   (small scaling layers) are kept. A molt also clears the optimizer's memory for exactly
   the reset weights and eases them back in over 200 steps (the *rewarm*). The last 20% of
   training has no molts (the *grow-out*), so the finished model has fully grown MLPs.
2. *The brain transplant.* Take a finished model, freeze its attention and norms (freeze:
   stop them from changing), give it new random MLPs, and train only the MLPs, embeddings
   and output layer on Vietnamese web text, which it has never seen. Measure how fast the
   Vietnamese loss falls (loss: how surprised the model is by the true next token; lower is
   better).
3. *The comparison.* A *molted core* (attention from a molting run) against a *standard
   core* (attention from a normal run on the same data, same starting weights and same data
   order). Controls rule out simpler explanations (section 3, D-008).
4. *Probes.* Short tests of in-context learning (using information given in the prompt,
   with no weight change) on the intact models.

The main experiment (Rung 1, the *kill test*) uses a d12 model (12 blocks, about 85M
non-embedding parameters, the shape of GPT-2 small) trained on 2.5B tokens of FineWeb-Edu
(an openly licensed set of educational web pages). A *token* is a piece of text, about 3/4
of a word.

**What success looks like (go).** With two seeds agreeing (a seed is the number that fixes
all randomness), the molted core reaches the standard core's final Vietnamese loss with at
most 1/1.5 of the tokens, or wins the probes by more than the seed spread; the gain is
larger on Vietnamese than on a same-domain transplant (back into FineWeb-Edu); no control
matches it; and the molted model's own validation loss is within about 3% of the standard
model's (`03_EXPERIMENT_PLAN.md` §3).

**What failure looks like (no-go).** The transplant curves overlap within seed noise for
both molting variants, or the molted model's own loss is more than about 8% worse with no
transplant gain. A clean negative result is still worth writing up: it would be evidence
that attention and MLPs cannot be separated this way.

**Where we are.** The code is written and tested on the Mac (92 tests pass). The Rung 0
smoke run on the Mac (a small real-data run to check the whole pipeline; not a result)
finished and every check passed. The next step is setting up Sol.

## 2. What has been done, session by session

**Session 01 (2026-12-11).** Built the project from the research report.
- Re-checked novelty: no paper found does exactly this, but four close papers changed the
  design (Knowledge Evolution, Fortuitous Forgetting, What Survives the Reset, and a 2026
  paper on plasticity loss in GPT models). Plasticity: a network's ability to keep
  learning new things; it can fade with long training.
- Red-teamed the design (C1 to C10, section 5) and added controls for each weakness.
- Fixed the molt schedule so there are 15 molts instead of 1 to 3 (D-006).
- Wrote the whole codebase, the tests, the Sol job scripts (Sol: ASU's GPU cluster) and the
  documentation. Two independent code reviews found and fixed real problems, including a
  random-seed collision that would have favoured the molting arms (D-019).
- The tests could not be run in that environment, so the code was unverified at the end of
  session 01.

**Session 02 (2026-12-11 to 2026-12-13).** Made the code safe to build on.
- Ran the tests on the Mac for the first time: 47 passed.
- A coding assistant overwrote five session-01 files by mistake; they were restored from
  the session-01 transcript and checked (D-021). New rule: check before every write.
- Recorded the Mac environment and a lock file listing every package version (D-022).
- Started the Rung 0 smoke run from an assistant session. It stopped after downloading
  FineWeb-Edu, before any training. We first blamed the session ending; session 03 found
  it most likely hung while exiting the download step (D-031). Either way, Ritik now
  launches long runs himself (D-023).
- Tightened the ignore rules (which files git leaves out), formatted 9 files with no change
  in behaviour, and built an attribution guard: a check, run before every push, that only
  Ritik's identity appears in the commit history (D-024).
- Wrote down the code-quality and documentation rules (D-025) and started this document.
- Wrote a read-only run checker, tests first, to check the smoke run when it finishes.
- Prepared the repository for the first commit (branch `main`, Ritik's name set); the
  commit is made in Ritik's name (D-028). A problem was found in the existing ignore
  rules: they would leave `docs/runs/RUN_REGISTRY.md` out of git. Ritik approved the fix
  and it is applied.
- Moved the rule for when molts happen into one function that training and the run
  checker both use (D-026). The checker now reports an unfinished or missing run as a
  failure and carries on, instead of stopping.
- Agreed that no tracked file is edited while the smoke run is going, so every stage
  records that it ran on exactly the committed code (D-027).

**Session 03 (2026-12-13 to 2026-12-14).** Ran the Rung 0 smoke run to the end.
- Both small models trained on FineWeb-Edu (the molting one molted 12 times), and each
  was transplanted to Vietnamese. Every check passed, on exactly the committed code.
- The molted core started the transplant far below the standard one, and the standard
  one ended lower. Neither is evidence: the run has no same-domain transplant, so the
  "practised newborn" confound (C1) is untested, and the models are tiny with one seed.
- Found why the download step froze twice: a library's thread pool (a set of helper
  threads kept for background work) waited at exit for a thread that no longer existed.
  Reproduced it on a small local file, wrote a test that catches it, and fixed it
  (D-030). The first smoke run most likely froze the same way (D-031).
- Defined a session, so each log covers one day and one conversation (D-032).
- Marked every decision a later one replaced, so the current ones are easy to see
  (D-033), and made the download step end itself after an error too (D-034).

**Session 04 (2026-12-15).** Changed how the coding assistant works, set up Sol, and
found that training on Sol reads its data too slowly.
- The assistant may now push, and it keeps going through planned work instead of waiting
  for approval at every step (D-035). It may also submit Sol jobs itself (D-036).
- Once Ritik opened a Sol login for it to share, the assistant cloned the code, built the
  environment, ran all 92 tests on an A100 (all passed) and tokenized both datasets:
  9.93B tokens of FineWeb-Edu and 303M of Vietnamese.
- Molt jobs now run on a class account, not the research group's (D-037).
- The first speed test ran at about 37,000 tokens per second, which would make each core
  take about 19 hours. The GPU was idle most of the time, waiting for data from the
  network disk. With made-up data the same GPU ran at about 179,000 tokens per second.
- The fix reads all the data into memory once at the start of a job (D-038). Tests, and
  a check on the real data, show the same tokens in the same order either way. On real
  data it now runs at about 182,500 tokens per second: about 4 hours per core.
- Two runs with identical data and seed still drift apart in the fourth decimal of the
  loss on the GPU, because the GPU adds numbers in a slightly different order each run.
- The class account's real limit is 960 GPU-minutes of running jobs at once (D-039).
- Ritik accepted that tiny GPU noise instead of forcing slower exact arithmetic (D-040),
  and gave pretraining jobs 6 hours so two cores run at once (D-041). The six seed 0
  cores were submitted that evening.

**Session 05 (2026-12-16).** The six seed 0 cores finished and their follow-ups were
queued.
- Every core finished in about 4 hours, on exactly the committed code, and every check
  passed: no broken numbers, loss falling, 15 molts at the planned steps in each molting
  arm, and every molt recovered before the next one.
- One control did not do its job. The dormant control resets MLP units that have gone
  quiet, using ReDo's rule (quiet means under a tenth of the layer's average activity).
  In this model almost no unit is that quiet: it found 4 in 15 molts. So it behaved like
  a second standard run, and the question it should answer (C3, plasticity or a portable
  core) is still open. That is a science decision for Ritik.
- All 22 follow-up jobs (transplants to Vietnamese and back to FineWeb-Edu, the two
  baselines, and the probes) were accepted at once: Sol does not apply its listed limit
  of 10 queued jobs (D-042).
- Nothing is read into the results yet: they are from one seed (C9), and the thesis is
  tested on the transplants, not on the pretraining loss.
- Measured how active every MLP unit is. In the standard model almost every unit works
  (3 of 36,864 under ReDo's line), so quiet units do not pile up here (D-044). In the
  molted model the first layer's MLP is almost silent. Seed 1 waits for the decision on
  the dormant control, so all six arms run on the same code (D-016).
- The quiet first layer appears only in the two arms that molt MLPs (D-045), and those
  two arms are the worst at the induction probe (copying a repeated random sequence).
- All 16 transplants and 6 probe jobs finished and passed their checks. The molted cores
  learned Vietnamese faster than the standard core, but learned FineWeb-Edu, the domain
  they were trained on, faster by even more. The plan calls that the "practised newborn"
  pattern (C1): the core may just be good at working with fresh MLPs, wherever it is
  used. On seed 0 the go criteria are not met; seed 1 decides.

**Session 06 (2026-12-17).** Changed the dormant control and pre-registered seed 1.
- The dormant control now resets the quietest 1% of each layer's MLP units at every
  molt (31 of 3,072), instead of only units under ReDo's line, which found almost none
  (D-046). Seed 0's other five arms are unchanged.
- Before any seed 1 data existed, wrote down how seed 1 will be read
  (`docs/RUNG1_SEED1_PREREGISTRATION.md`): seed 0 against each go criterion, the exact
  measures, and what seed 1 would have to show to change the reading. Seed 1 cannot
  make Rung 1 a go, because the go rule needs both seeds to agree and seed 0 missed
  three of the four criteria; it can confirm the "practised newborn" reading or leave
  Rung 1 unresolved.
- Submitted seed 1's six cores together on one commit (`795e506`).

**Session 07 (2026-12-18).** Half of seed 1 finished; the dormant control got a second
seed 0 run.
- Three seed 1 cores finished (`standard_s1`, `molt_mlp_s1`, `molt_mlp_shrink_s1`) and
  passed the checker; their transplants, probes and the baselines were queued.
- Ritik chose to rerun the dormant control for seed 0 under the 1% rule, as a new run
  named `ctrl_dormant_share_s0`, so the rule has two seeds like every other arm (D-047).
  The old ReDo run keeps its name and records.
- Docs 01 and 02 now describe the dormant control as the 1% rule, with ReDo as what seed
  0 first used and why it changed.
- The class partition was busy all day, so the remaining cores did not start.

**Session 08 (2026-12-19).** Two more seed 1 cores, and Slurm now does the waiting.
- `ctrl_attn_s1` and `ctrl_random_s1` finished and passed the checker. The Mac had lost
  its Sol connection overnight, so their transplants and probes were submitted up to 24
  hours late.
- The last two cores' follow-ups, and the per-layer activity measurement, were submitted
  ahead with Slurm dependencies, so they start on their own when the cores succeed
  (D-048).
- A script that computes every number the pre-registration asks for was checked on seed
  0, where it reproduces the pre-registration's seed 0 numbers, and a report draft with
  every number blank is ready outside the repository. No seed 1 number has been read.

## 3. Every decision so far

**Status: every "Change it if" line in this section is proposed, to confirm with Ritik.**
We will go through them together after the Rung 0 smoke run.

For each entry: what we chose, why, what we gave up, and what result would make us change
it. "Change it if" lines are suggestions drawn from each entry's reasoning, except where
the entry itself says when to revisit; confirm them. Full text: `DECISIONS.md`.

**D-001 · Build Molting, after a red-team.** Chose to build Molting, but only after
re-checking novelty and design. Why: the report's novelty check missed close prior work,
and two 2026 papers changed which controls are needed; finding that before spending GPU
hours is cheap. Gave up: the report's backup idea (generational pretraining) and starting
to code at once. Change it if: the fresh novelty search planned before writing finds the
same experiment already published.

**D-002 · Preprint and demo first; venue later.** Chose an arXiv preprint plus the
"brain transplant" demo as soon as Rungs 1 and 2 are solid. Why: ICML 2027's deadline
(Jan 22) is too tight for two seeds and all controls; Ritik's choice keeps the scope driven
by evidence. Gave up: ICML 2027. Change it if: results arrive early and solid enough for a
later deadline (COLM or NeurIPS 2027).

**D-003 · Own small GPT in plain PyTorch.** Chose a GPT written for this project
(`model.py`, 242 lines). Why: the fastest public trainer (modded-nanogpt) uses speed
tricks that change what "attention" and "MLP" mean, which would muddle molting; we need
every parameter cleanly labelled by role. Gave up: that trainer's speed. Change it if:
throughput limits Rung 4 (the entry says to revisit then).

**D-004 · Architecture.** Chose standard, stable parts: RMSNorm before each sub-layer (a
simple scaling layer), rotary position embeddings (a way to encode word order inside
attention), parameter-free QK norm (rescales attention's queries and keys so its scores
cannot blow up), a GELU MLP four times wider than the model, no biases, separate input and
output embeddings, GPT-2's initialization. Why: QK norm protects attention right after a
molt; separate embeddings make "molt the embeddings" a clean extra test; a plain GELU MLP
matches the "MLPs as key-value memories" research. Gave up: the SwiGLU MLP used in newer
models, and tied embeddings. Change it if: molts still cause loss blow-ups at d12.

**D-005 · AdamW, no Muon yet.** AdamW is the optimizer: it keeps two running averages
(*moments*) for every single weight. Chose AdamW with one group per (kind, layer). Why:
because its memory is per weight, "forget exactly the reset weights" is simple and exact;
Muon mixes weights within a matrix, so a partial reset would be ill-defined. Gave up:
Muon's faster training. Change it if: revisited at Rung 4 (the entry says so).

**D-006 · Schedule by number of molts.** Chose 262,144 tokens per step (9,536 steps for
2.5B tokens) and K = 500, giving 15 molts before grow-out. Why: the selection argument
needs many molts; the report's K = 2000 gave only 1 to 3. Gave up: the report's schedule.
Change it if: the planned K sweep (250, 500, 1000, 2000) at Rung 3 shows another K works
better.

**D-007 · Data and governance.** Chose FineWeb-Edu (`sample-10BT`) for pretraining,
FineWeb-2 Vietnamese for the new domain, optionally The Stack (Python code; gated, so terms
must be accepted first), and the GPT-2 tokenizer (the fixed rule that cuts text into
tokens). All are public with known licences (ODC-By). Why: no personal or ASU data, per ASU
AI governance; Vietnamese is also the held-out language of the 2026 plasticity paper, so
numbers are comparable. Gave up: code as the main new domain; a language with its own
tokenizer. Change it if: the Rung 0 smoke run shows a problem with the Vietnamese data.

**D-008 · Controls.** Chose to add `ctrl_attn` (molt attention instead), `ctrl_random`
(molt a random 2/3 of block weights), `ctrl_dormant` (reset only inactive MLP units),
same-domain transplants, and `random_core` and `scratch` baselines. Why: each one rules out
a simpler explanation of a win. Gave up: compute (six arms and two seeds instead of two
arms). Change it if: nothing before Rung 1; these are what make a result believable.

**D-009 · Transplant schedule.** Chose 100 warmup steps (a short start with small updates)
then a constant learning rate (the size of each update), measuring about 24 times on a
log-spaced grid. Why: one run then gives the whole learning curve, and every core uses the
same schedule. Gave up: a decaying learning rate, which would need one run per token
budget. Change it if: the curves are too noisy to separate the cores.

**D-010 · WSD schedule aligned with grow-out.** WSD means warmup, stable, decay. Chose 500
warmup steps, a constant rate, then a linear decay over the last 20%, the same point where
molting stops. Why: every molt happens at the same learning rate, and the final MLPs regrow
while the rate winds down, as at the end of a normal run. Gave up: cosine decay (a smooth
curve from the start). Change it if: the "no grow-out" test at Rung 3 shows grow-out does
not matter.

**D-011 · Reproducibility and logging.** Chose to record, for every run, its full settings,
an environment line per start (including the git commit and whether the code had
uncommitted changes, the *dirty flag*), logs, metrics, events and a summary; seeds fix all
randomness; a resume with different settings is refused; checkpoints are written safely.
Why: every result must trace back to exact code and settings, and being stopped and
restarted on Sol must not change results. Resuming gives identical weights on the CPU
(tested); on the Mac GPU and on Sol this is to confirm. Gave up: no alternative recorded.
Change it if: resuming on Sol turns out not to be exact.

**D-012 · Git authorship.** Chose: Ritik commits with his own identity; no co-author
trailers or tool signatures. Disclosure of AI use in a paper follows the venue's rules,
separately. Extended by D-024.

**D-013 · One fixed validation set.** Validation text: held-out text never trained on. Chose
to draw the validation batches once, with seed 0, for every arm. Why: a difference between
arms can never come from different test text. Gave up: no alternative recorded. Change it
if: validation noise turns out larger than the differences between arms; then use more
validation text, still shared.

**D-014 · Random windows from a 10B-token pool.** Chose to build each batch from random
fixed-length windows of the data, with repeats allowed, from a 10B-token pool. Why:
simple, seedable and resumable; a 2.5B-token run then covers about 22% of the pool and
about 12% of its draws repeat earlier text, the same for every arm. Gave up: reading the
data in order, once per pass. Change it if: Sol's storage cannot hold the full 10B tokens
(about 20 GB). Note: the docstring in `data.py` still describes a 3B-token pool; to
confirm and update.

**D-015 · Separate probe stream for the dormant control.** The dormant control needs a
batch of text to see which MLP units are inactive. Chose to draw it from a separate,
checkpointed stream. Why: taking it from the training stream would change that arm's data
order only. Gave up: nothing. Change it if: not expected.

**D-016 · One reset-and-rewarm rule for every arm.** Chose, for every molt target, to clear
the optimizer's moments for exactly the reset weights and to ease exactly those weights back
in over R = 200 steps (taking 1/R, then 2/R, ... of their normal update). Why: then the arms
differ only in *which* weights are reset; a review found the earlier rule treated the
partial-reset controls unfairly. Gave up: a simpler per-group learning-rate rewarm. Change
it if: the rewarm-length test at Rung 3 suggests a different R (the rule stays, R changes).

**D-017 · Stop without saving on a non-finite loss.** Non-finite: the loss became infinite
or not a number, a sign training broke. Chose to check before each update and stop without
writing a checkpoint. Why: the last checkpoint stays clean, so the run can resume once the
cause is fixed. Gave up: no alternative recorded. Change it if: not expected.

**D-018 · Two-stage kill-test launch.** Chose one script that submits the pretraining jobs
and a second that submits transplants and probes for the cores that have finished. Why: if
a job times out and is resubmitted, a Slurm dependency (Slurm: Sol's job queue system)
would leave its follow-up jobs waiting forever. Gave up: a single launch command. Change it
if: not expected.

**D-019 · Named random streams.** Chose to draw all randomness from
`derived_generator(seed, purpose, index)`, which mixes the three into an independent random
stream. Why: the second review found that, with seed 0, the transplant's fresh MLPs equalled
the 7th molt's, which would have helped only the molting arms. Gave up: simple seed
arithmetic such as `seed + 7`, which can collide silently.

**D-020 · Dormant control: rewarm ends before the next molt.** Chose to reject settings
where the dormant control's rewarm is longer than the gap between molts. Why: a new molt
would otherwise cut the previous rewarm short. Gave up: freedom to pick a long rewarm with
this control. Change it if: not expected.

**D-021 · File-overwrite incident.** A coding assistant overwrote five files; they were
restored by replaying the session-01 transcript and checked against independent copies,
except `.gitignore`, which has none. Chose the rule: check whether a file exists and show
the change before any write; scratch files live outside the repository. Gave up: some speed.
Change it if: not expected; the first commit also makes future recovery easy.

**D-022 · Mac environment.** Chose a `.venv` managed by uv (a fast Python package and
environment manager): Python 3.12.13, PyTorch 2.15.0 with MPS (Apple's GPU interface), on an
M3 Pro with 18 GB, and a lock file of exact versions (`requirements-lock-mac.txt`). Why: the
tests and the smoke run can be repeated on exactly the same versions. Gave up: no
alternative recorded. Change it if: a needed package stops working with these versions.

**D-023 · Ritik launches long runs.** Chose: every long run is started by Ritik in his own
terminal, kept awake (`caffeinate -i` on the Mac). Why: a run must not depend on the life
of a chat session, and the person who owns the results should start them. (The first
smoke run was thought to have died with the assistant session; it most likely hung
first, D-031.) Gave up: the convenience of having runs started for
him. Change it if: not expected.

**D-024 · Authorship guard and local tool files.** Chose: a check that fails a push if any
commit has another person's email or names a tool or a co-author, installed as a git
pre-push hook (a script git runs before every push); the assistant's local files are kept
out of git through `.git/info/exclude` (a per-clone ignore list that is never committed).
Why: only Ritik should appear on GitHub; no committed file names a tool; and on Sol an
untracked local file would mark every run dirty. Gave up: putting those files in the
committed `.gitignore`. Change it if: the guard blocks legitimate commits too often.

**D-025 · Code-quality and documentation rules.** Chose: tests first for every code change,
clean `ruff` (a Python style checker), passing `pytest` (the test runner), no sloppy code,
and full records every session, including this document. Why: one person must be able to
defend every line and every result. Gave up: some speed.

**D-026 · One source of truth for the molt schedule.** Chose: the steps at which a run
molts come from one small function, `molt_steps`, used by both training and the run
checker. Why: two copies of the rule could drift apart, and analysis code should not build
fake training objects. Gave up: nothing measurable; training behaves exactly as before.
Change it if: not expected.

**D-027 · No edits during the smoke run.** Chose: while smoke run attempt 2 is active, no
tracked file (a file git follows) is edited, docs included; drafts wait outside the
repository. Why: each stage records whether the code had uncommitted changes when it
started (the dirty flag), and a doc edit would set it. Gave up: editing docs a few hours
earlier. Change it if: not expected; the rule ends when the run ends.

**D-028 · Commits in Ritik's name; Ritik pushes.** Chose: the coding assistant may run
`git add` and `git commit`, always as Ritik (his git name and email, checked before every
commit), and runs the attribution check after each commit; only Ritik pushes. Why: a
commit's author is whatever the git identity says, not the program that ran the command,
and the guard checks every commit before it leaves the machine. Gave up: Ritik typing
every commit himself. Change it if: the attribution check ever fails on a commit.

**D-029 · No edits during any run.** Chose: the D-027 rule now covers every run started
from this folder, not only the smoke run. Why: the dirty-flag reason holds for every run.
Gave up: editing docs while a run is going. Change it if: not expected.

**D-030 · The download step ends itself.** Chose: once every data file is written and
closed, the download step ends its process at once (`os._exit`), skipping the cleanup
where pyarrow (the library that reads the downloaded files) could freeze forever. Why:
the freeze stopped two smoke runs, and a test reproduces it on a small local file. Gave
up: nothing measurable; each run now prints a harmless warning about a leftover lock.
Change it if: a pyarrow version is shown to exit cleanly.

**D-031 · Why the first smoke run stopped.** Chose: a new entry correcting D-023's
story: the first smoke run most likely froze in its download step, not because the
assistant session ended. D-023's rule stays. Why: the record should give the likely
cause. Gave up: nothing. Change it if: not expected.

**D-032 · What a session is.** Chose: a session is one continuous working block; a new
log starts when the date changes or a new assistant conversation begins, whichever
comes first. Why: session 02's log grew to three days and several conversations. Gave
up: one log per piece of work. Change it if: not expected.

**D-033 · Replaced decisions are marked.** Chose: when a later decision replaces an
earlier one, in whole or in part, a status line is added at the end of the earlier one
saying which part and by which entry; its original words never change. Why: the
decision log's own rule asked for this and four entries lacked it, so a reader could not
tell which decisions are current. Gave up: nothing. Change it if: not expected.

**D-034 · The download step also ends itself after an error.** Chose: if the download
step fails, it prints the error as usual and then ends at once with a failure code,
skipping the same freezing cleanup as D-030. Why: on Sol a failed job that freezes uses
up its time limit and looks like a different problem. Gave up: Ctrl-C now reports code 1
instead of the usual 130. Change it if: a pyarrow version is shown to exit cleanly.

**D-035 · The assistant pushes and keeps going.** Chose: the coding assistant may push
(the pre-push hook still checks every push), and it continues through planned work,
stopping only for science changes, unapproved edits, unclear failures, cost or quota
decisions, or anything needing Ritik's credentials or judgement. Why: approval at every
step suited the recovery work but stalls long, mechanical sessions like the Sol setup.
Gave up: Ritik's manual push as a last check before anything is public. Change it if:
the attribution check ever fails on a push, or an unasked-for change slips through.

**D-036 · The assistant may submit Sol jobs.** Chose: on a cluster, the coding assistant
submits batch jobs itself, and it never runs long work on a login node. Long runs on
Ritik's own machines are still started by Ritik (D-023). Why: D-023 was about a process
that died with its chat session; a batch job runs under the scheduler and does not
depend on the session that submitted it. Gave up: Ritik starting every Sol job by hand.
Change it if: a submitted job ever turns out to depend on the session.

**D-037 · Molt jobs use a class account.** Chose: every molt job on Sol is charged to one
of Ritik's class accounts, set when the job is submitted, not to the research group's
default account. Why: Ritik's decision about which allocation pays for this project.
Gave up: the class limits are tighter (2 running and 10 queued jobs at a time, 1 day per
job). Change it if: Ritik moves the project to another allocation.

**D-038 · Read the data into memory on Sol.** Chose: at the start of a Sol job, every
data file is read into memory once, and both data streams share that copy; a setting
records which way each run read its data. Why: reading small random pieces from Sol's
network disk left the GPU idle about 80% of the time (about 37,000 against 182,500
tokens per second). The tokens and their order do not change, which tests and a
real-data check prove. Gave up: about 20 GB of memory per job; it stops fitting in a
64 GB job at about 31B tokens of data. Change it if: the data pool grows past that, or a
job's memory is cut.

**D-039 · Correction to D-037's limits.** Chose: plan against the limit Sol applies to
class jobs, 960 GPU-minutes of running jobs per user (each job counts its GPUs times its
time limit), not the 2-running-jobs limit it lists but does not apply. Why: a 12-hour
core counts 720, so only one would run at a time. Gave up: nothing; it corrects a
record. Change it if: Sol changes its limits.

**D-040 · Accept the GPU's run-to-run noise.** Chose: keep the GPU's fast arithmetic,
which adds numbers in a slightly different order on each run, so two identical runs
differ in the fourth decimal of the loss. Arms share data, data order, starting weights
and schedule exactly, but are not bit-identical in loss. Why: the noise is far smaller
than the spread between seeds, which is what the go criteria are measured against.
Gave up: bit-identical arms on the GPU (they still are on the CPU, where the tests run).
Change it if: a result ever hinges on a difference near that noise.

**D-041 · Pretraining jobs ask for 6 hours.** Chose: a 6-hour limit per core. Why: a core
takes about 4 hours, and two 6-hour jobs fit the 960 GPU-minute limit (2 × 360 = 720),
so two cores run at once with 2 hours to spare. Gave up: a margin big enough for a much
slower node; a job that does run out resumes from its last checkpoint (proven on the
CPU, not yet on the GPU). Change it if: a
core ever comes close to 6 hours.

**D-042 · Correction to D-039's queue limit.** Chose: plan as if there is no 10-job limit
on queued jobs, because Sol accepted 22 at once; the 960 GPU-minute limit on running
jobs still decides how many run together. Why: later seeds should be planned against the
limits Sol applies. Gave up: nothing; it corrects a record. Change it if: Sol starts
refusing submissions.

**D-043 · Records-only commits are reported afterwards.** Chose: a commit that only
changes records (session logs, decisions, progress, the run registry, this document)
is made without first showing Ritik its message and file list, and is reported after.
Anything touching code, tests, job scripts or the plan is still shown first. Why: the
preview protects what runs or what is claimed; records only describe what happened.
Gave up: a look at every commit before it is made. Change it if: a records commit ever
carries something it should not.

**D-044 · Dormant units do not pile up here: a finding.** Chose: record that ReDo's rule
found almost nothing to reset (4 units in 15 molts), and that a standard model's units
are almost all active (3 of 36,864 under ReDo's line), as a result for the write-up, not
only a fault of the control. Why: the plasticity story behind C3 assumes quiet units
build up during training, and in this model they do not. Gave up: nothing; which
dormant control to run is still Ritik's open decision. Change it if: seed 1 disagrees.

**D-045 · Layer 0 goes quiet in the molted models: an observation.** Chose: record that in
both arms that molt the MLPs, the first layer's MLP is almost silent (about 50 times
quieter than in the standard model in `molt_mlp`, about 750 times in the shrink arm),
while arms that reset attention or random weights look normal. One seed, no
interpretation. Two readings point opposite ways: attention learned to work around a
layer that kept being wiped (adaptation), or that layer never recovered (damage). Why
record it: it is the first thing that looks like a mechanism, and it bears on C8 (the
first layer's MLP may be part of the copying circuit) and the planned "never molt layer
0" ablation. The plan now reads each layer's activity and the induction probe in every
seed. Change it if: seed 1 does not show it.

**D-046 · The dormant control resets a fixed 1% of units.** Chose: from seed 1 on, at
every molt the dormant control resets the 1% least-active MLP units of each layer,
however active they are, in the style of continual backprop. Why: ReDo's line reset 4
units in 15 molts, so the control did almost nothing, and the activity measurement
shows no natural place to draw a higher line (0.008% of units under 0.1, 0.57% under
0.5). Gave up: two seeds under one rule; seed 0 ran ReDo's rule, so the new rule has
one seed unless that arm is rerun for seed 0. Change it if: Ritik wants the control
compared on equal terms in both seeds.

**D-047 · Rerun the dormant control for seed 0 under the 1% rule.** Chose: a new run,
`ctrl_dormant_share_s0`, on the same code as seed 1. Its seeds under the 1% rule are
`ctrl_dormant_share_s0` and `ctrl_dormant_s1`; the old `ctrl_dormant_s0` stays as the
record of ReDo's rule and is reported on its own. Why: an arm with one seed cannot be
compared across seeds, and the go rule needs two. Gave up: one more core (about 4
A100-hours) plus its two transplants and probe, and the two seeds have different run
names because seed 1 was queued first. Change it if: the queue makes the extra run hold
up seed 1.

**D-048 · Let Slurm start the follow-ups of a queued core.** Chose: the transplants and
probes of the last two cores were submitted before those cores finished, each held by a
Slurm dependency until its core ends with exit code 0. Why: the coding assistant watched
the queue from the Mac through Ritik's Sol login; when that login closed, two finished
cores waited up to 24 hours for their follow-ups. Gave up: the checker no longer runs
before the follow-ups start (a failed check now means cancelling them), and a core that
is ever resubmitted needs its follow-ups resubmitted too, because the dependency points
at the old job id. This is what D-018 avoided; it mattered for 12-hour jobs near their
limit, and our cores take about 4 hours of a 6-hour limit. Change it if: a core times
out.

## 4. How the pieces fit

The path from raw text to figures, with the file that does each part:

1. **Data preparation** (`molting/prepare_data.py`). Downloads a public dataset, cuts the
   text into GPT-2 tokens and writes them to flat binary files (*shards*) plus a
   `meta.json` describing them. Run once per dataset; on Sol by `slurm/prepare_data.sbatch`.
2. **Data loading** (`molting/data.py`). `ShardStream` gives training batches made of random
   windows from the shards; `fixed_batches` gives the shared validation set.
   `SyntheticStream` makes artificial text for the tests, with no download.
3. **The model** (`molting/model.py`). The GPT. Every parameter is labelled with its kind:
   `embed`, `attn`, `mlp`, `norm` or `head` (the output layer). These labels are what let
   molting and the transplant act on one kind at a time.
4. **The optimizer** (`molting/optim.py`). AdamW with one group per (kind, layer), and the
   learning-rate schedules (WSD or cosine).
5. **Molting** (`molting/molt.py`). `molt_steps` lists the steps at which a run molts
   (D-026). The `Molter` molts at those steps: it picks the weights to reset for each
   target (`mlp`, `attn`, `random`, `dormant`, ...), draws the fresh values, clears their
   optimizer moments and applies the rewarm.
6. **Pretraining** (`molting/train.py`). The training loop: evaluation, checkpoints,
   molts, the update step, the non-finite check, and the "recovered" event when the loss
   returns to its pre-molt level. Settings come from `molting/config.py`.
7. **Run records** (`molting/runlog.py`). Writes each run's folder `runs/<name>/`: settings,
   logs, `metrics.jsonl`, `events.jsonl`, checkpoints and `SUMMARY.md`.
8. **Transplant** (`molting/transplant.py`). Loads a core, re-initializes its MLPs, freezes
   attention and norms, trains on the new domain and logs the learning curve.
9. **Probes** (`molting/probes.py` for the tests, `molting/probe.py` to run them). Induction
   copy, associative recall, in-context learning on natural text, and the same on text
   under a secret token substitution (so stored knowledge about tokens cannot help).
10. **Figures** (`molting/plot.py`). Transplant curves (Figure 1) and training curves with
    molt markers (Figure 3).
11. **Shared helpers** (`molting/runtime.py`). Picks the device (CUDA, then MPS, then CPU),
    the number precision, and the named random streams.
12. **Launchers.** `experiments/mac_smoke.sh` (Rung 0 on the Mac);
    `experiments/killtest.sh` and `experiments/killtest_followups.sh` (Rung 1 on Sol);
    the job scripts in `slurm/`.
13. **Run checks** (`analysis/check_runs.py`). Reads finished run folders, changes nothing,
    and reports: a finished event and no non-finite ones; falling loss; molts exactly at the
    planned steps and none in grow-out; each molt's loss spike and recovery steps; the median
    tokens per second; that transplants left attention and norms untouched; and each run's
    final validation loss against the standard run's. A missing checkpoint or run folder is
    reported as a FAIL line, and the report goes on to the other runs.
14. **Safety and records.** `tests/` (92 tests), `scripts/check_attribution.sh` and
    `scripts/install_hooks.sh` (the authorship guard), and `docs/`.

## 5. Risks and open questions

These are the ways the experiment could mislead us (C1 to C10 in
`02_PRIOR_WORK_AND_NOVELTY.md` §3), each with what the plan does about it.

- **C1. The "practised newborn".** A molted core has met fresh MLPs 15 times, so it may just
  be good at working with fresh MLPs in general, which would help in *any* transplant.
  Answer: also transplant every core back into its own domain. The claim needs the gain on
  Vietnamese to be bigger than the gain on FineWeb-Edu, plus support from the probes.
- **C2. A head start from one circuit.** A 2026 paper found that early transplant advantages
  can come from a single induction circuit (attention that spots a repeat and copies what
  followed) and fade with more training. Answer: compare against the standard core, which
  has that circuit too; run curves to 200M tokens and report the gap at several budgets.
- **C3. Plasticity, not portability.** Molting might only keep the network able to learn,
  which other reset methods also do. Answer: the dormant control (ReDo style). If it matches
  molting, the honest paper is about plasticity.
- **C4. Amount, not structure.** Maybe shedding 2/3 of the weights helps whatever they are.
  Answer: `ctrl_random` sheds the same share at random.
- **C5. Any reset helps.** Answer: `ctrl_attn` molts attention instead; it should not help.
- **C6. Too few molts.** The original schedule had 1 to 3 molts. Answer: 15 molts (D-006).
- **C7. Unequal treatment.** If controls got a harsher reset, the main arm could win for that
  reason alone. Answer: one reset-and-rewarm rule for all arms (D-016), and the same data
  order, starting weights and validation set.
- **C8. Layer 0's MLP may be part of the copying circuit,** so molting it may break the
  circuit each time. Answer: a Rung 3 test that never molts layer 0.
- **C9. One seed proves nothing.** Answer: two seeds before any claim; report min and max.
- **C10. The random-core baseline is only a floor,** because its embeddings and output layer
  are random too. The main comparison (molted versus standard core) is not affected.

Open questions:
- Procedural Pretraining (arXiv 2601.21725) reportedly found that on natural language,
  transferring MLPs worked better than transferring attention. This is known only from a
  search summary; to confirm before citing. Our transplant test measures it directly.
- Resuming on Sol's GPUs: not tested, and not needed while a core fits in one job. It
  cannot be bit-exact anyway, since no GPU run is (D-038).
- Sol's partition settings fit the account (checked in session 04); the account is set
  at submission (D-037).
- Real throughput on Sol: 182,560 tokens per second on real data read from memory,
  about 4.0 A100-hours per core (D-038). Transplant speed: to measure.
- Bit-exact GPU arithmetic: decided against (D-040); the noise is far below the seed
  spread.
- The dormant control found almost no quiet units at ReDo's threshold in seed 0, so C3
  is not yet tested. From seed 1 it resets a fixed 1% per layer (D-046), and seed 0 is
  being rerun under that rule as `ctrl_dormant_share_s0` (D-047).
- The plan does not say how the probe scores combine into "the probe suite", what
  counts as a control matching `molt_mlp`, or what happens if the two seeds disagree.
  The seed 1 pre-registration fixes the first two and leaves the third to Ritik.

## 6. Questions an advisor or reviewer may ask

- **How is this different from Knowledge Evolution?** That method resets an arbitrary part
  of a vision network. Molting resets a functional part (the MLPs) during language-model
  pretraining and tests the result with a transplant. `ctrl_random` checks that the split
  matters.
- **Isn't this just ReDo or plasticity maintenance?** Possibly; that is why `ctrl_dormant`
  exists. If it matches molting, we report a plasticity result, not a core result.
- **Could the transplant win be just induction heads?** The standard core has induction
  heads too, and we measure the gap at several budgets up to 200M tokens and log the
  induction probe for every core.
- **Why Vietnamese?** It is new to an English-trained model, openly licensed, and the
  language used by the 2026 plasticity-loss paper, so the numbers are comparable.
- **How do you know the arms differ only in the molt target?** Same starting weights, same
  data order, same validation batches, and one reset-and-rewarm rule (D-016); a test checks
  each target resets exactly the right weights (`tests/test_molt.py`).
- **Does molting hurt the model itself?** That is H4: after grow-out its own validation loss
  should be within about 3% of standard. More than about 8% worse with no transplant gain is
  a no-go.
- **What if it fails?** We write up the negative result with the transplant protocol as a
  reusable test; it is evidence that attention and MLPs cannot be separated this way.
- **Why not one seed?** At this effect size one seed proves nothing; two seeds must agree
  before any claim.
- **How much compute?** About 60 A100-hours for Rung 1 with two seeds: about 4.0 per
  core, measured on Sol (D-038), plus transplants, which are not measured yet.
- **Why your own model code?** Fast public trainers change what attention and MLP mean;
  molting needs clean, labelled parts (D-003).

## 7. Glossary additions

Terms not already in `01_IDEA_EXPLAINED.md` §8:

- **A100-hour:** one hour on one NVIDIA A100 GPU; the unit for compute budgets.
- **Account and QOS (Slurm):** the account is the allocation a job is charged to; the
  QOS ("quality of service") sets its limits, such as how many jobs may run at once.
- **Arm (control):** a training run that differs from the main arm in exactly one way.
- **Batch job:** work handed to Slurm with `sbatch`; it runs on a compute node later and
  does not depend on the terminal or session that submitted it.
- **Bit-exact (deterministic):** a run that gives exactly the same numbers every time.
  On the CPU ours are; on a GPU, sums can come out in a slightly different order.
- **bf16:** a 16-bit number format that halves memory and speeds up GPUs; used on CUDA only.
- **Checkpoint:** a saved copy of the full training state, used to resume after a stop.
- **Core:** a trained model's attention and norms, the part a transplant keeps.
- **Continual backprop:** a published method that keeps a network able to learn by
  regularly replacing a small share of its least useful units with fresh ones.
- **CUDA / MPS:** the GPU interfaces for NVIDIA cards (Sol) and Apple silicon (the Mac).
- **Dirty flag (`git_dirty`):** true when the code had uncommitted changes as a run started.
- **Dormant unit:** an MLP unit whose activity is near zero, so it no longer contributes.
- **EMA (exponential moving average):** a smoothed running average; used for the loss.
- **Embedding:** the table that turns each token id into a vector the model can use.
- **Fair-share (Slurm):** part of a waiting job's priority; an account that has used
  more than its share of the cluster lately waits longer.
- **Freeze:** stop a part of the model from being updated during training.
- **GELU:** the smooth activation our MLPs use; unlike ReLU it is rarely exactly zero.
- **Gradient accumulation:** adding up gradients over several small batches before one
  update, to reach a large batch on limited memory.
- **GPU-minutes:** GPUs times minutes; Sol caps the total a user's running class jobs
  may hold, counting the time each running job has left before its limit.
- **Grow-out:** the final 20% of a molting run, with no molts, so the MLPs fully regrow.
- **Job dependency (`afterok`):** a Slurm setting that holds a queued job until another
  job ends with exit code 0; if that job fails, the held job never starts.
- **JSONL:** a text file with one JSON record per line; a crash loses at most one line.
- **Kill test (Rung 1):** the main experiment that decides go or no-go.
- **Lock file:** a list of exact package versions, so an environment can be rebuilt.
- **Login node / compute node:** the login node is the shared machine you connect to;
  compute nodes do the work. Long work on a login node is against Sol's rules.
- **Memory-mapped file (memmap):** a file the program reads as if it were an array in
  memory; the operating system fetches each part from disk when it is first touched.
- **Molt:** one event of re-initializing the target weights (the MLPs in the main arm).
- **Moments (AdamW):** the two running averages AdamW keeps for every weight.
- **Non-embedding parameters:** all weights except the input and output embeddings; the
  usual way to state model size.
- **Pre-push hook:** a script git runs before every push; it can stop the push.
- **Pre-registration:** writing down, before the data exists, how a result will be
  measured and what would count as a success, so the measure cannot be chosen after.
- **Preemption:** the cluster stopping a job early; the job then resumes from a checkpoint.
- **QK norm:** rescaling attention's queries and keys so its scores cannot blow up.
- **Recovery (after a molt):** the steps until the smoothed training loss is back to
  its value just before the molt.
- **ReDo:** a published method that resets MLP units whose activity is under a set
  share (0.1) of their layer's average; our dormant control used its rule in seed 0.
- **Rewarm:** after a molt, the reset weights take a growing share of their normal update
  over 200 steps.
- **RMSNorm:** a layer that rescales each vector to a standard size, with a learned scale.
- **Rotary embeddings:** a way to give attention word-order information by rotating vectors.
- **Rung:** one stage of the plan (0: Mac pipeline; 1: kill test; 2: analysis; 3:
  ablations; 4: scale-up).
- **Scratch:** Sol's large shared disk for data, reached over the network; fast for big
  reads in order, slow for many small random ones.
- **Seed spread:** how much results vary between seeds; a real effect must exceed it.
- **Session (log):** one continuous working block; a new log starts when the date
  changes or a new assistant conversation begins (D-032).
- **Shard:** one file of tokenized data.
- **Spike (after a molt):** the validation loss right after a molt minus right before.
- **SSH connection sharing (ControlMaster):** one logged-in SSH connection that later
  commands reuse for a set time, without logging in again.
- **Shrink-and-perturb:** a softer molt: new = 0.3 × old + 0.7 × fresh random values.
- **Slurm:** the job queue system on Sol.
- **Synthetic data:** made-up tokens used to test the code or measure speed; the loss on
  it means nothing.
- **Thread pool:** a set of helper threads a library keeps for background work.
- **Transplant:** pairing a frozen core with fresh MLPs and training on a new domain.
- **uv:** a fast tool that installs Python and packages into a project environment.
