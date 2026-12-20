# Decision log

One entry per choice that someone could reasonably question. Newest last. Never edit an
old decision's text; if it changes, add a new entry that supersedes it and mark the old
one "Superseded by D-xxx".

Format: **Context** (the situation), **Decision**, **Alternatives** (what else was
considered), **Why**.

---

### D-001 · 2026-12-11 · Research direction: Molting, red-teamed before building
- **Context:** the project report recommended Molting with ~25–35% estimated chance of a
  clear positive small-scale result.
- **Decision:** build Molting, but first re-check novelty and design (see
  `02_PRIOR_WORK_AND_NOVELTY.md`).
- **Alternatives:** generational pretraining (the report's backup); start coding at once.
- **Why:** the report's novelty check missed close prior work, and two 2026 papers change
  the controls needed. Finding that before spending GPU hours is cheap.

### D-002 · 2026-12-11 · First target: preprint and demo; venue later
- **Context:** ICML 2027's full-paper deadline (Jan 22) is six weeks away.
- **Decision:** aim for an arXiv preprint plus the "brain transplant" demo as soon as
  Rung 1 and 2 results are solid; choose a venue afterwards.
- **Alternatives:** ICML 2027 (too tight for two seeds plus controls); COLM or NeurIPS 2027.
- **Why:** Ritik's choice. Keeps scope driven by evidence rather than a deadline.

### D-003 · 2026-12-11 · Own compact GPT in plain PyTorch, not a modded-nanogpt fork
- **Decision:** a ~150-line GPT (`model.py`) written for this project.
- **Alternatives:** fork modded-nanogpt (fastest known small-GPT trainer) or nanoGPT.
- **Why:** modded-nanogpt's speed tricks (Muon, value embeddings, skip connections across
  layers, FP8 heads) each change what "attention" and "MLP" mean and would confound
  molting. We need every parameter cleanly tagged by role. Speed matters less at d12.
  Revisit for Rung 4 if throughput limits us.

### D-004 · 2026-12-11 · Architecture
- **Decision:** pre-norm RMSNorm, rotary position embeddings, parameter-free QK norm,
  GELU MLP with 4x expansion, no biases, untied input and output embeddings, GPT-2 init
  (std 0.02; residual output projections scaled by 1/sqrt(2 × layers)).
- **Alternatives:** SwiGLU MLP; tied embeddings; no QK norm.
- **Why:** standard and stable. QK norm limits attention-logit blow-ups after molts.
  Untied embeddings make "molt embeddings" a clean separate ablation. A plain GELU MLP
  matches the "MLPs as key-value memories" literature the thesis relies on.

### D-005 · 2026-12-11 · Optimizer: AdamW, one group per (kind, layer); no Muon yet
- **Decision:** AdamW (β = 0.9, 0.95; weight decay 0.1 on matrices only), grouped by
  component and layer.
- **Alternatives:** Muon for matrices (faster convergence).
- **Why:** AdamW's per-entry moments make "reset the optimizer for exactly the reset
  entries" simple and exact. Muon's orthogonalized updates mix entries within a matrix,
  so partial resets would be ill-defined. Revisit at Rung 4.

### D-006 · 2026-12-11 · Define the molt schedule by number of molts
- **Context:** the report proposed K = 2000 steps. With 2.5B tokens that gives only 1
  molt at 0.5M tokens per step, or about 3 at 262k.
- **Decision:** 262,144 tokens per step (9,536 steps), K = 500 → 15 molts before
  grow-out. Rung 3 sweeps K ∈ {250, 500, 1000, 2000}.
- **Why:** the selection argument needs many molts; a handful cannot shape attention.

### D-007 · 2026-12-11 · Data and governance
- **Decision:** pretrain on FineWeb-Edu (`sample-10BT`, ODC-By). New domain: FineWeb-2
  Vietnamese (`vie_Latn`, ODC-By). Optional second new domain: The Stack (dedup) Python
  (permissive licences only; gated). GPT-2 tokenizer.
- **Alternatives:** code as the main new domain; a language with a dedicated tokenizer.
- **Why:** public, licensed, no personal or ASU data (ASU AI governance). Vietnamese
  matches the held-out language used to measure plasticity loss in GPT models
  (arXiv 2606.24752), so our numbers are comparable to theirs.

### D-008 · 2026-12-11 · Controls added after the red-team
- **Decision:** add `ctrl_attn`, `ctrl_random` (Knowledge Evolution style),
  `ctrl_dormant` (ReDo), same-domain transplants, `random_core` and `scratch` baselines.
- **Why:** each rules out one simpler explanation (see `01_IDEA_EXPLAINED.md` §6 and
  `02_PRIOR_WORK_AND_NOVELTY.md` §3).

### D-009 · 2026-12-11 · Transplant schedule: warmup then constant LR
- **Decision:** 100 warmup steps, then constant LR; evaluate at ~24 log-spaced steps.
- **Alternatives:** a decayed schedule per token budget.
- **Why:** one run gives the whole learning curve. A decayed schedule would need one run
  per budget. Every core uses the same schedule, so comparisons stay fair.

### D-010 · 2026-12-11 · WSD learning-rate schedule aligned with grow-out
- **Decision:** warmup (500 steps), constant, then linear decay over the final 20%;
  molting stops at the same point (grow-out).
- **Alternatives:** cosine decay.
- **Why:** molts happen at a constant LR, so every molt sees the same conditions; the
  final knowledge regrows while the LR anneals, as in a normal run's end.

### D-011 · 2026-12-11 · Reproducibility and logging
- **Decision:** every run writes config, per-start environment (git commit, dirty flag,
  versions, Slurm id), human log, JSONL metrics and events, and a summary. Seeds fix
  initialization, data order, molt draws and masks. Resuming with a different config is
  refused. Checkpoints are written atomically.
- **Why:** results must be traceable to exact code and settings, and preemption on Sol
  must not change results (tested: resume is bit-identical on CPU).

### D-012 · 2026-12-11 · Git authorship
- **Decision:** Ritik commits from his own machine with his own identity. No co-author
  trailers or tool signatures in commits.
- **Note:** disclosure of AI-tool use in a paper follows the venue's policy and is
  separate from git metadata.
- **Status:** Partly superseded by D-028 (who runs git commits); the rest stands.

### D-013 · 2026-12-11 · One fixed validation set for all arms
- **Decision:** validation batches are drawn once with seed 0 from the val split.
- **Why:** differences between arms are then never due to different validation text.

### D-014 · 2026-12-11 · Random-window data loading from a 10B-token pool
- **Decision:** each batch takes random windows (with replacement) from the shards.
  Prepare the full 10B-token FineWeb-Edu sample.
- **Alternatives:** sequential epochs over shuffled shards.
- **Why:** simple, seedable, resumable. With a 10B pool, a 2.5B-token run covers about
  22% of the pool and roughly 12% of its draws are repeats; every arm sees the same
  draws.

### D-015 · 2026-12-11 · Dormant control's probe batches come from a separate stream
- **Why:** drawing them from the training stream would shift the training data order of
  that arm only. The probe stream is checkpointed with the rest of the state.

### D-016 · 2026-12-11 · One reset-and-rewarm rule for every arm
- **Context:** code review found that group-level LR rewarm would slow down untouched
  entries in the random and dormant controls (whose resets are partial), and that the
  main arm and the controls reset optimizer state differently. Either could make the
  controls look worse for reasons unrelated to the thesis.
- **Decision:** for every target, zero AdamW moments of exactly the reset entries (step
  count kept), and rewarm exactly those entries by keeping a fraction f = 1/R, ..., 1 of
  their update for R = `rewarm_steps` steps.
- **Why:** the arms then differ only in *which* entries are shed. Scaling an entry's
  update by f is exactly an LR multiplier of f for AdamW.

### D-017 · 2026-12-11 · Non-finite loss: stop without saving
- **Decision:** check the loss and gradient norm before `optimizer.step()`; on failure,
  log and stop without writing a checkpoint.
- **Why:** the previous checkpoint stays clean, so the run can be resumed after fixing
  the cause.

### D-018 · 2026-12-11 · Two-stage kill-test launch instead of Slurm dependencies
- **Decision:** `killtest.sh` submits pretraining; `killtest_followups.sh` submits
  transplants and probes for cores that have finished, skipping work already done or
  queued.
- **Why:** if a pretraining job times out and is resubmitted, an `afterok` dependency
  would leave its follow-ups waiting forever on a dead job id.
- **Status:** Partly superseded by D-048 (follow-ups of a queued core may be submitted
  with `afterok`); the two-stage scripts stand.

### D-019 · 2026-12-11 · Named random streams
- **Context:** the second code review found that, with seed 0, the transplant's MLP
  re-initialization used the same generator seed as the 7th molt, so a molted core's
  transplant started from MLP weights its attention had already trained against. Only
  the molting arms got this, which could have inflated their transplant results.
- **Decision:** every use of randomness draws from `derived_generator(seed, purpose,
  index)`, which mixes the three through NumPy's SeedSequence. Purposes: `init`, `molt`,
  `random_mask`, `transplant_reinit`, `random_core`.
- **Why:** arithmetic offsets such as `seed + 7` collide silently; named streams cannot.

### D-020 · 2026-12-11 · Dormant control: rewarm must end before the next molt
- **Decision:** `validate` rejects `target=dormant` with `rewarm_steps > every`.
- **Why:** each dormant molt has its own mask; a new molt during an active rewarm would
  replace the old mask and cut the earlier rewarm short. The kill test (200 ≤ 500) is
  unaffected; the rule protects the Rung 3 rewarm ablation.

### D-021 · 2026-12-12 · File-overwrite incident; check before every write
- **Context:** early on 2026-12-12 the coding assistant worked from a stale folder listing
  and overwrote five files written in session 01: `pyproject.toml`, `.gitignore` and
  `molting/__init__.py` (by shell redirection), and `tests/test_model.py` and
  `tests/test_molt.py` (by file writes). There was no git history to restore from.
- **Decision:** restore all five by replaying, in order, the writes and edits recorded in
  the session-01 assistant transcript, and adopt the rule "check existence and show a diff
  before any write; scratch files live outside the repository". The assistant's own
  conflicting draft files were moved out of the repository to its scratch folder.
- **Verification:** the two test files match the assistant's file-history backups byte
  for byte. `pyproject.toml` and `molting/__init__.py` match what two session-01 code
  reviews read after the last write. `.gitignore` was written once and never read back,
  so it is reconstructed only, with no independent copy; session 02 rewrote its log and
  figure rules anyway. `pytest` after the restore: 47 passed.
- **Alternatives:** rewrite the five files by hand (would lose session-01 details).
- **Why:** without git, replaying the recorded operations is the only way to get the
  original bytes back. The rule prevents a repeat, and the first commit turns any future
  recovery into a plain `git checkout`.

### D-022 · 2026-12-12 · Mac environment
- **Decision:** the Mac environment is `.venv`, managed with uv (0.12.18) and with no pip
  inside `.venv`: Python 3.12.13 (arm64), PyTorch 2.15.0 with MPS available, on an Apple
  M3 Pro with 18 GB of memory, macOS 26.6.2. The exact package versions are in
  `requirements-lock-mac.txt`, made with
  `uv pip freeze --exclude-editable --python .venv/bin/python`. The editable install line
  for this project is left out because it holds an absolute Mac path that breaks on Sol.
- **Why:** uv pins the Python version and resolves packages quickly, and the lock file
  records exactly what the tests and the Rung 0 smoke run used. The Mac is for tests and
  Rung 0 only; Sol gets its own environment and lock file (`slurm/setup_env.sh`).

### D-023 · 2026-12-12 · Long runs are launched by Ritik, outside any assistant session
- **Context:** the first Rung 0 smoke run was started in the background from a coding
  assistant session on 2026-12-12 around 01:42 and stopped when that session ended. Only
  the FineWeb-Edu download finished; no training ran.
- **Decision:** Ritik launches every long run (smoke runs, data preparation, Sol jobs) in
  his own terminal: `nohup` or `tmux`, plus `caffeinate -i` on the Mac with the lid open
  and the charger connected. A coding assistant may prepare and check the command but
  never launches it.
- **Why:** a run must not depend on the life of a chat session, and the person who owns
  the results should be the one who starts them.
- **Status:** Context superseded by D-031; the decision stands.

### D-024 · 2026-12-13 · Authorship guard and local tool files (extends D-012)
- **Context:** GitHub lists as contributors every commit author and anyone named in a
  co-author trailer. Only Ritik should appear.
- **Decision:**
  1. Only Ritik commits, pushes and tags, with his own identity. A coding assistant
     never runs git writes.
  2. `scripts/check_attribution.sh` fails if a commit in a range has an author or
     committer email other than `git config user.email`, or a message that contains a
     co-author trailer, a tool signature, or the name of a coding assistant or its maker
     (matched without regard to case). It also reports, without failing, tracked files
     that contain those words. `scripts/install_hooks.sh` installs it as the pre-push
     hook; run it once in every clone.
  3. The file report skips exactly three files, the guard's own:
     `scripts/check_attribution.sh`, `scripts/install_hooks.sh` and
     `tests/test_attribution_guard.py`, which must name the words or files they handle.
     A test checks that only these three are skipped.
  4. The coding assistant's local files (its instructions file and settings folder) are
     ignored through `.git/info/exclude`, which `install_hooks.sh` writes, not through the
     committed `.gitignore`. The instructions file is copied to Sol by hand.
  5. Disclosing AI use in a paper follows the venue's policy and is separate from git
     metadata.
- **Alternatives:** list the local files in `.gitignore` (puts tool names in a committed
  file); ignore them nowhere (on Sol the hand-copied instructions file would be untracked,
  `git status --porcelain` would not be empty, and every run would be marked
  `git_dirty`).
- **Why:** no committed file names a tool, the guard's exceptions are explicit and
  tested, and Sol runs are not falsely marked dirty.
- **Status:** Point 1 superseded by D-028; the rest stands.

### D-025 · 2026-12-13 · Code-quality and documentation standards
- **Decision:** code follows these rules: match the existing style; `ruff check` and
  `ruff format --check` are clean and `pytest` passes before anything is called done;
  type hints on public functions; docstrings say what a function does and any
  non-obvious why, and comments explain why; no dead or commented-out code, unused
  imports, print debugging, bare or broad `except`, magic numbers, duplicated logic, or
  new abstractions without two real call sites; every code change starts with a failing
  test; every diff is reviewed against this list before it is shown. Documentation
  follows these rules: every session has a session log from the template, append-only
  `DECISIONS.md`, an updated `PROGRESS.md` and one row per run in `runs/RUN_REGISTRY.md`;
  every session log ends with an "Explained simply" section (what happened, why it
  matters, what Ritik should be able to explain if asked); `05_EXPLAINED_SO_FAR.md` is
  Ritik's learning document, updated at the end of every session, in plain language with
  a one-line definition for every technical term.
- **Why:** one person must be able to defend this codebase line by line. Tests and a
  decision trail make every result traceable, and the learning document keeps Ritik able
  to explain each choice to an advisor or reviewer.

### D-026 · 2026-12-13 · One source of truth for the molt schedule
- **Context:** the run checker (`analysis/check_runs.py`) needs the steps at which a run
  should molt and the first grow-out step. Its first version built a `Molter` with an
  empty model and no optimizer only to call `planned_steps()`.
- **Decision:** the schedule lives in two plain functions in `molting/molt.py`, which need
  no model or optimizer: `molt_steps(cfg, total_steps)`, the list of molt steps, and
  `growout_start(cfg, total_steps)`, the first step with no molts. `Molter` computes
  `molt_steps` once when it is created and molts at exactly those steps; the checker calls
  both functions directly. A test checks that `molt_steps` matches the molts of a real
  end-to-end run.
- **Alternatives:** keep building a `Molter` from placeholder objects (analysis code would
  depend on fake objects, and on the `Molter` constructor never touching them); copy the
  schedule rule into the checker (two copies could drift apart).
- **Why:** training and analysis read the schedule from one place, and analysis code uses
  no fake objects. Training behaviour is unchanged: the old and new rules give the same
  steps on 1,920 configurations, and the schedule, resume and end-to-end tests pass.

### D-027 · 2026-12-13 · No edits to tracked files while smoke run attempt 2 is active
- **Context:** `experiments/mac_smoke.sh` runs four stages one after another (two
  pretraining runs, then two transplants). Each stage records `git_dirty` from
  `git status --porcelain` when it starts (`molting/runlog.py`). After the first commit no
  tracked file is modified, so every stage records `false`. Editing any tracked file while
  the run is going, even a doc, would make the stages that start afterwards record `true`
  although the code did not change.
- **Decision:** while smoke run attempt 2 is active, no tracked file is edited, docs
  included. Anything new is drafted in `~/molting_session02_backup/`, outside the
  repository, and applied after the run.
- **Alternatives:** edit docs during the run, as the session-02 plan first allowed (later
  stages would record `git_dirty: true`, and only a manual check could show that the
  change was a doc and not code).
- **Why:** all four stages recording `git_dirty: false` ties every smoke-run result to one
  exact commit, which is worth more than editing docs a few hours earlier.
- **Status:** Superseded by D-029.

### D-028 · 2026-12-13 · Commits in Ritik's name by the coding assistant; Ritik pushes
- **Context:** D-012 and D-024 (point 1) had Ritik run every git write himself. A git
  commit records whoever `user.name` and `user.email` name, not the program that ran the
  command, and the attribution guard checks every commit before it is pushed.
- **Decision:** supersedes D-012 and D-024 point 1 on who runs git writes; the rest of
  both stands. The coding assistant may run `git add` and `git commit`. Commits are
  authored by Ritik through `git config user.name` and `user.email`, which are checked
  before every commit; it stops if either differs. It never pushes, tags, merges,
  rebases, amends or rewrites history, never opens pull requests or issues, and never
  uses flags or config edits that change authorship or skip hooks. Before each commit it
  shows the full message and the file list; afterwards, the hash and the output of
  `scripts/check_attribution.sh` on that commit. If the check fails it stops and tells
  Ritik; the commit is never amended or rewritten. Ritik pushes.
- **Alternatives:** Ritik runs every commit himself (D-012); the assistant also pushes
  (rejected: a commit that is already public is hard to take back, while an unpushed one
  can still be dealt with).
- **Why:** authorship comes from the git identity, which stays Ritik's, and the guard and
  the pre-push hook check every commit before it leaves the machine. Keeping the push with
  Ritik leaves one human check before anything becomes public.
- **Status:** Partly superseded by D-035 (pushing: the coding assistant may now push); the rest stands.

### D-029 · 2026-12-13 · No edits to tracked files while any run from this folder is active
- **Decision:** supersedes D-027. The rule now covers any run launched from this folder,
  not only smoke run attempt 2: while a run is active, no tracked file is edited, docs
  included, so every stage records `git_dirty: false`. Anything new is drafted outside the
  repository and applied after the run.
- **Why:** D-027's reason holds for every run: each process start records `git_dirty`, and
  one doc edit during a run marks every later stage dirty although the code did not
  change. A rule tied to one run would lapse as soon as that run ended.

### D-030 · 2026-12-14 · The data step ends its own process once its files are written
- **Context:** in smoke run attempt 2, the Vietnamese data step wrote every shard and
  `meta.json`, then never exited, so no training started. A stack sample showed the
  process inside C `exit()`, where pyarrow's thread-pool destructor waited forever for a
  worker thread that no longer existed. An offline reproduction (a local parquet file
  streamed through `datasets` and left unfinished, as `prepare_data` always leaves it at
  `--max_tokens`) hung the same way in 9 of 10 runs; reading the whole file never hung.
  The most likely mechanism, not proven: an Arrow worker that is reading through a
  Python file object when the interpreter shuts down is ended by Python without telling
  its pool. Versions: pyarrow 26.0.1, datasets 5.2.0, Python 3.12.13.
- **Decision:** `python -m molting.prepare_data` flushes stdout and stderr and ends with
  `os._exit(0)` once `main()` has returned, when every shard and `meta.json` is written
  and closed. This skips the C++ static destructors. Test first:
  `tests/test_prepare_data.py` runs the real entry point three times on a local parquet
  file, offline, and requires each run to exit within 30 s and leave shards whose sizes
  match `meta.json`; it failed before the fix and passes after. `experiments/mac_smoke.sh`
  is unchanged and still stops on any failure. Side effect: each run prints a harmless
  warning that one semaphore (the lock of the `tqdm` progress bars) was left for Python's
  resource tracker to remove. Limit: if `main()` raises, the process exits the normal way
  and can still hang after printing the error.
- **Alternatives:** shut pyarrow's thread pools down before exit (pyarrow has no public
  call for it); another pyarrow version (a dependency change, and no version was shown to
  be free of the fault); make the smoke script ignore or kill the step (rejected: it
  hides failures).
- **Why:** the fix sits in our own entry point, where the fault shows, is three lines, and
  does not depend on a timing race. Calling `main()` from Python is unaffected, since the
  early exit is only in the `__main__` block.
- **Status:** Partly superseded by D-034 (the limit: an error could still hang); the rest stands.

### D-031 · 2026-12-14 · Correction to D-023's context: attempt 1 most likely hung in its data step
- **Context:** D-023 says the first smoke run "stopped when that session ended". Attempt
  2 then showed the data-step hang of D-030. Attempt 1's log was last written at
  2026-12-12 01:42:47, the same second as `data/fineweb-edu-small/meta.json`, and the
  Vietnamese step never started.
- **Decision:** supersedes D-023's context only. Attempt 1 most likely hung at exit in
  the FineWeb-Edu data step, like attempt 2, and the end of the assistant session later
  stopped a process that was already stuck. Not proven: there is no stack sample from
  attempt 1, only the matching timestamps. D-023's rule stands: Ritik launches every long
  run in his own terminal, outside any assistant session. The session-02 log, the run
  registry and `docs/05_EXPLAINED_SO_FAR.md` carry the correction.
- **Alternatives:** edit D-023's text (rejected: this log is append-only).
- **Why:** the record should name the most likely cause. D-023's rule does not depend on
  it: a run still must not depend on the life of a chat session.

### D-032 · 2026-12-14 · A session log covers one working block
- **Context:** `docs/00_START_HERE.md` asked for a log "every working session" but never
  defined a session: it could mean a calendar day, one assistant conversation or one unit
  of work. The coding assistant read it as one unit of work, and session 02's goal
  included running and checking the Rung 0 smoke run, so its log stayed open from
  2026-12-11 to 2026-12-13 across several conversations. D-029's freeze also blocked
  logging: while the smoke run was active no tracked file could be edited, so nothing new
  could be written to any log during the evening of 2026-12-13. Three days in one log make
  it hard to see what happened when.
- **Decision:** a session is one continuous working block. A new log starts when the
  calendar date changes or when a new assistant conversation begins, whichever comes
  first. A log is closed at the end of its block even if the work continues the next day;
  the unfinished parts go in its Next steps, and the new log links back to it. While a run
  freezes tracked files (D-029), the log is drafted outside the repository and applied
  when the run ends. Nothing already committed is renumbered or rewritten: session 02 is
  closed as it stands, with a line saying which dates it covers, and session 03
  (`2026-12-13_session-03.md`) holds the smoke run and its results, from the evening of
  2026-12-13 to 2026-12-14. The rule applies in full from session 04, which is the Sol
  session first planned as session 03.
- **Alternatives:** calendar days only (several conversations on one day would share a
  log); conversations only (one conversation can run for days, as here); one log per unit
  of work (what happened: a log stays open as long as the work does); splitting session 02
  into dated logs after the fact (rejected: it rewrites a committed record).
- **Why:** each log should show what happened on one day in one conversation without
  digging. Boundaries tied to the date and the conversation leave nothing to interpret.

### D-033 · 2026-12-14 · Superseded entries are marked
- **Context:** this log's header says an entry that a later one supersedes is marked
  "Superseded by D-xxx". Four were not: D-012 and D-024 point 1 (superseded by D-028),
  D-023's context (by D-031) and D-027 (by D-029). The rule said one thing and the file
  did another, and a reader could not see which decisions are current without reading
  every later entry.
- **Decision:** each superseded entry gets a `**Status:**` line appended at its end,
  naming the part that is superseded and the entry that supersedes it, for example
  "Point 1 superseded by D-028; the rest stands." The original text is never changed.
  From now on, the change that adds a superseding entry also adds the status line to the
  old one; D-030's limit, superseded by D-034, is marked that way.
- **Alternatives:** rely on the new entries naming what they supersede (what happened:
  the header's rule went unfollowed); rewrite the old entries (rejected: the log is
  append-only).
- **Why:** this file is where a reviewer looks first. Searching for "Status:" lists every
  decision that is no longer fully current.

### D-034 · 2026-12-14 · The data step also ends its own process after an error (extends D-030)
- **Context:** D-030's fix covered only a clean finish. If `main()` raised after the
  stream had started, Python printed the error and then took the normal exit, which can
  hang in the same pyarrow destructor. A test that induces an error hung on its first
  run, and a manual run hung after printing the error, in the same destructor. On Sol a
  hung failed job burns walltime and looks like a different problem.
- **Decision:** supersedes D-030's limit. `python -m molting.prepare_data` installs a
  `sys.excepthook` (Python's handler for an error nothing caught) that prints the error
  the usual way and then, after flushing, ends the process with `os._exit(1)`, as the
  success path ends with code 0. No exception is caught or hidden. Test first: a second
  test in `tests/test_prepare_data.py` makes the tokenizer raise on its third batch and
  requires, in three runs, a non-zero exit within 30 s, the error in stderr and no
  `meta.json`; it failed before the fix and passes after. Argument errors still exit the
  normal way (code 2), before anything is streamed. Ctrl-C now ends with code 1 instead
  of 130.
- **Alternatives:** wrap `main()` in a broad `except` (rejected: the code-quality rules
  forbid broad excepts, and the hook needs none); keep the limit (rejected: see Context).
- **Why:** both ways out of the data step now skip the exit that can hang, through one
  helper.

### D-035 · 2026-12-15 · The coding assistant may push, and works through planned work without stopping
- **Context:** D-028 let the coding assistant commit in Ritik's name but kept every push
  with Ritik, as a last human check. Most session prompts also asked it to stop at every
  checkpoint and wait for approval. Both suited the recovery and authorship work of
  sessions 02 and 03. Session 04 on Sol is long and mostly mechanical, and stopping after
  every small step would stall it.
- **Decision:** supersedes D-028 on pushing. The coding assistant may push to origin. The
  pre-push hook runs the attribution check on every push; if it fails, the assistant
  stops and tells Ritik, and it never uses `--no-verify` or `--force`. It still never
  tags, merges, rebases, amends or rewrites history, and never opens pull requests or
  issues. After each push it shows the push output and confirms the branch is in sync. A
  new "Autonomy" section in its instructions file tells it to continue through work
  already planned in the session prompt, the experiment plan or the progress file, and to
  stop and ask only when a change would alter the science (model, data, schedule, seeds,
  arms, controls), a change would edit existing content Ritik has not approved, something
  fails and the cause is unclear, a cost or quota decision arises (long jobs, large
  downloads), or the next step needs Ritik's credentials or a decision only Ritik can
  make. It reports at natural boundaries: a finished milestone, a submitted job, arriving
  results, or a stop.
- **Alternatives:** keep approval at every step (stalls long mechanical sessions); keep
  every push with Ritik (one more manual step each session, while the hook already checks
  every push).
- **Why:** approval at every step suited the recovery and authorship work, but it does not
  suit long mechanical sessions, and the attribution guard plus the pre-push hook already
  protect what the push rule was protecting.

### D-036 · 2026-12-15 · The coding assistant may submit cluster batch jobs (clarifies D-023)
- **Context:** D-023 says Ritik launches every long run, and its decision lists Sol jobs
  among them. Its reason was a process started from a coding assistant session, which
  died when that session ended. A Slurm batch job is different: `sbatch` hands the job to
  the scheduler, returns a job id and exits, and the job runs on a compute node whether or
  not the submitting session is still alive.
- **Decision:** clarifies D-023 rather than replacing it. Long runs on Ritik's own
  machines are still launched by Ritik outside assistant sessions. On a cluster the coding
  assistant may submit batch jobs itself, and it never runs long work directly on a login
  node, which Sol's rules forbid and which would recreate the D-023 failure. Ritik also
  approved, for session 04, the data job (the FineWeb-Edu `sample-10BT` and 300M
  Vietnamese token downloads already planned in D-007 and the experiment plan) and the
  short d12 throughput job.
- **Alternatives:** keep every Sol submission with Ritik (one more manual step for each
  of dozens of jobs, protecting against a failure that batch jobs cannot have).
- **Why:** the risk D-023 guards against is a run tied to the life of a chat session; a
  batch job is not.

### D-037 · 2026-12-15 · Molt jobs on Sol run on a class account, not the research-group default
- **Context:** Ritik's Sol login has a research-group account as its default, plus
  several class accounts. The job scripts name no account, so the first five session 04
  jobs (environment setup, the GPU tests, both data jobs, and a queued throughput job)
  went to the research-group default. Ritik asked that molt jobs not use it.
- **Decision:** every molt job is submitted on one of Ritik's class accounts with the
  `class` QOS. Ritik allowed any account other than the research-group one; the coding
  assistant chose the class account of Ritik's primary Sol group. The account and QOS are
  set at submission with the `SBATCH_ACCOUNT` and `SBATCH_QOS` environment variables,
  which override the `-q public` line in the job scripts, so the scripts are unchanged
  and no account name is committed. The jobs that had already run stay as they are
  (Ritik let the FineWeb-Edu data job finish); the queued throughput job was cancelled
  and resubmitted on the class account, because Sol does not let a user change the
  account of a queued job.
- **Consequences:** the class QOS allows each user 2 running and 10 queued jobs, counted
  together with Ritik's other class jobs, at most 1 day per job, and per job at most 32
  CPUs, 4 GPUs and 320 GB. The six cores of one seed run two at a time.
- **Alternatives:** the research-group default account (Ritik declined it).
- **Why:** Ritik's decision about which allocation pays for this project.
- **Status:** Consequences superseded by D-039 (the class job limits); the rest stands.

### D-038 · 2026-12-15 · Training reads its shards from memory on Sol
- **Context:** the first d12 throughput test on Sol (session 04) ran at 35,860 to 38,238
  tokens/s, about 37,000. Each step took 7.3 s, and one step's 256 random reads from the
  shard files on scratch, a network filesystem, took 6.8 to 8.1 s on the job's node; the
  same reads from memory took 0.0016 s. The process waited on file reads in 9 of 10
  samples and the GPU was idle most of the time. With made-up tokens (no file reads) the
  same model and batch ran at 176,474 to 179,888 tokens/s. At 37,000 tokens/s one
  2.5B-token core takes about 19 hours, far off the 5 to 8 A100-hour estimate and over
  the 12-hour job limit.
- **Decision:** a new setting, `data.in_memory` (`data_in_memory` for transplants),
  reads every shard into memory once at the start of a job; the training stream and the
  dormant control's probe stream share that one read-only copy. It is off by default, so
  the Mac and the tests keep the file reader, and `slurm/pretrain.sbatch` and
  `slurm/transplant.sbatch` turn it on. Every `config.json` records the value, so each
  run shows which reader it used. The file reader is unchanged.
- **Same batches:** the tokens and their random order do not change, so the arms still
  differ only in the molt target (D-016). Tests check that the two readers give identical
  batches over 600 draws of the training stream with probe-stream draws between them,
  that 300 training steps with the dormant control and a transplant end with bit-identical
  weights, and that a resumed in-memory run equals an uninterrupted one. On Sol's real
  FineWeb-Edu shards the two readers gave identical batches for the first 40 steps (640
  micro-batches), 64 probe batches and all 256 validation batches. Training losses on the
  GPU matched to every printed digit up to step 20 and differed in the fourth decimal from
  step 30; a repeat of the in-memory run, with the same reader, differed from the first by
  the same amount, so the cause is the GPU summing in a different order from run to run,
  not the data. No GPU run here is bit-exact from one run to the next.
- **Measured:** with shards in memory, a median of 182,560 tokens/s (1.436 s per step)
  on an A100-SXM4-80GB, GPU memory 17.4 GB of 80. The 700-step test with one molt took
  19 min 52 s. A full 9,536-step core, with its 40 evaluations, 15 post-molt evaluations,
  10 checkpoints and about 2 minutes of start-up, takes about 4.0 A100-hours, so it fits
  in one 12-hour job.
- **Limit:** this works because the 9.95B tokens (train and validation, 19.9 GB) fit in a
  64 GiB job (`--mem=64G`). The test job's peak memory was 26.6 GB, so everything except
  the shards took about 6.7 GB. At that overhead the shards stop fitting at about 31B
  tokens (62 GB); keep the pool under about 28B tokens to leave 4 GiB spare. The overhead
  grows with model size, because checkpoints pass through host memory, so a d24 run
  reaches the limit sooner. Past it: ask for more memory (the class QOS allows up to 320 GB
  per job), or use the file reader with the shards copied to the node's own disk.
- **Alternatives:** copy the shards to the node's own disk at job start (no Python
  change, but the data path would change from job to job, which a resume refuses, and two
  jobs on one node would share the copy); read ahead in a background thread (does not
  help: reading took about 7 s per step and computing 1.4 s).
- **Why:** the GPU was waiting on the network filesystem about 80% of the time; reading
  from memory removes the wait without changing a single batch.

### D-039 · 2026-12-15 · Correction to D-037's consequences: the class limit that binds is GPU-minutes
- **Context:** D-037 says the class QOS allows each user 2 running jobs, counted together
  with Ritik's other class jobs, so the six cores of one seed would run two at a time. On
  2026-12-15 five of Ritik's class jobs ran at once across two class accounts, so that
  limit is not applied. Sol's limit table for the class QOS also lists, per user, at most
  960 GPU-minutes across running jobs, where each job counts its GPUs times its time
  limit.
- **Decision:** supersedes D-037's consequences only. How many cores run together is set
  by their time limits: a single-GPU job with a 12-hour limit counts 720 GPU-minutes, so
  only one fits under 960, and Ritik's other class GPU jobs count against the same 960.
  The limit of 10 queued jobs per user and the per-job limits (1 day, 32 CPUs, 4 GPUs,
  320 GB) stand, as does D-037's choice of account.
- **Alternatives:** edit D-037's text (rejected: this log is append-only).
- **Why:** seed 0 has to be planned against the limit Sol applies, not the one it lists
  but does not apply.
- **Status:** Superseded in part by D-042 (the queued-job limit); the rest stands.

### D-040 · 2026-12-15 · Accept GPU run-to-run noise; no forced deterministic kernels
- **Context:** in session 04 the file reader and the in-memory reader gave identical
  batches, checked on Sol's real shards, yet their training losses on the GPU matched to
  every printed digit only up to step 20 and differed in the fourth decimal from step 30
  (8.9242 against 8.9243 at step 30). A repeat of the in-memory run, with the same reader
  and seed, differed from the first by the same amount. So the cause is the order in
  which the GPU adds numbers, which changes from run to run, not the data path. The code
  does not ask for deterministic GPU algorithms.
- **Decision:** accept this noise. The arms are identical in data, data order,
  initialization and schedule, but they are not bit-identical in loss: every run also
  carries this run-to-run arithmetic noise. It is far smaller than the seed spread that
  the go criteria are measured against, and two seeds per arm exist to measure
  run-to-run variation. Bit-exact reruns, and the bit-exact resume the tests check, hold
  on the CPU only. The experiment plan's "Reading the results" section says so.
- **Alternatives:** force deterministic GPU kernels: slower by an amount not measured,
  to remove noise the statistics already absorb.
- **Why:** Ritik's decision. Written down so that "identical data order" is never read
  as "identical losses".

### D-041 · 2026-12-15 · Pretraining jobs ask for 6 hours
- **Context:** a d12 core takes about 4.0 A100-hours (D-038). The class QOS caps one
  user's running jobs at 960 GPU-minutes, each job counting its GPUs times its time limit
  (D-039). With the old 12-hour limit one core counted 720, so only one could run at a
  time.
- **Decision:** `slurm/pretrain.sbatch` asks for 6 hours. Two cores run at once (720
  GPU-minutes, leaving 240 for Ritik's other class jobs or one transplant), and a 4-hour
  core has 2 hours to spare, so no resume proof is needed first. A test checks both. A
  job that does time out is resubmitted with the same command and resumes, as before;
  that resume is proven on the CPU but not yet on the GPU.
- **Alternatives:** 12 hours (one core at a time, about 24 hours of cores per seed, and
  two-thirds of the allowance held for time no core uses); 5 hours (three at a time, but
  a 1-hour margin, which would need a proven GPU resume first).
- **Why:** Ritik's decision: half the wall time of 12 hours, with a margin that needs no
  new verification.

### D-042 · 2026-12-16 · Correction to D-039: the 10-queued-jobs limit is not applied either
- **Context:** D-039 keeps the class QOS's limit of 10 queued jobs per user. On 2026-12-16
  Sol accepted all 22 seed 0 follow-up jobs (16 transplants, 6 probes) in one run of
  `experiments/killtest_followups.sh`, with an empty queue before it.
- **Decision:** supersedes D-039 in part: the listed queued-job limit is not applied, so
  the follow-up launcher submits a whole seed at once. The 960 GPU-minute limit on
  running jobs stands and alone sets how many jobs run together: four transplants at a
  time, each counting 240. D-039's per-job limits and D-037's choice of account stand.
- **Alternatives:** edit D-039's text (rejected: this log is append-only).
- **Why:** later seeds are planned against the limit Sol applies, not the one it lists.

### D-043 · 2026-12-16 · Records-only commits are reported afterwards, not previewed
- **Context:** the project rules asked to see every commit's full message and file list
  before committing. On 2026-12-15 `ed7953e`, which changed only records, was committed
  without that preview; the coding assistant reported it in session 05. Ritik asked for
  the rule to say plainly which commits need the preview.
- **Decision:** a commit that changes nothing but the files named under Records in the
  rules (the session logs, `DECISIONS.md`, `PROGRESS.md`, the run registry and
  `05_EXPLAINED_SO_FAR.md`) is made without a preview, and its message and file list are
  reported afterwards. Any commit touching anything else (code, tests, job scripts, the
  plan or other docs) is previewed as before. Every commit still gets the attribution
  check, with its hash and output shown afterwards. Git rule 9 now says this.
- **Alternatives:** preview every commit (rejected: records change after every job and
  result and carry no code); preview none (rejected: code, tests, job scripts and the
  plan change what runs or what is claimed).
- **Why:** Ritik's decision: keep the preview where it protects something, and make the
  rule unambiguous.

### D-044 · 2026-12-16 · ReDo's dormant units do not accumulate at d12: a finding
- **Context:** the dormant control uses ReDo's rule: at each molt it resets the MLP units
  whose mean absolute activation on one batch is at most 0.1 times their layer's average.
  In `ctrl_dormant_s0` its 15 molts reset 4 units in all (1 at step 4,500, 1 at 6,000, 2
  at 7,000), and 12 reset nothing. A measurement on 524,288 held-out FineWeb-Edu tokens
  (session 05, job 4355373) agrees: in `standard_s0`'s final model 3 of 36,864 MLP units
  (0.008%) score at most 0.1, and 0.57% at most 0.5. In `molt_mlp_s0`'s final model, whose
  MLPs were last re-initialized 2,036 steps before the end, 1,520 units (4.1%) score at
  most 0.1: 1,413 of layer 0's 3,072, 104 in layer 1 and 3 in layer 2. Its layer 0 MLP's
  average activation is 0.0030, against 0.1636 in the standard model.
- **Decision:** treat this as a result, not only as a fault of the control: at d12 on
  2.5B tokens of FineWeb-Edu, with GELU MLPs, units that ReDo counts as dormant do not
  accumulate in standard training. It goes in the write-up whichever dormant control is
  run in the end. Which control that is stays open: Ritik decides with the activity
  measurement and the seed 0 transplants together.
- **Alternatives:** record it only as a fault of the control (rejected: the plasticity
  story that C3 tests assumes dormant units build up, and here they do not).
- **Why:** Ritik's decision. One seed so far (C9); the same measurement on seed 1's cores
  will check it.

### D-045 · 2026-12-16 · Layer 0's MLP is nearly silent in the molted model: an observation
- **Context:** the activity measurement behind D-044 (job 4355373, 524,288 held-out
  FineWeb-Edu tokens) found that in `molt_mlp_s0`'s final model layer 0's MLP is nearly
  silent: its average activation is 0.0030, against 0.1636 in `standard_s0`, and 1,413 of
  its 3,072 units score at most 0.1 of the layer's average. Layer 1 has 104 such units
  and layer 2 has 3; layers 3 to 11 have none, and their averages (0.118 to 0.183) are
  close to the standard model's (0.109 to 0.190). This is separate from the threshold
  question of D-044. The same measurement on all six seed 0 cores (job 4357913) found a
  quiet layer 0 only in the two MLP-molting arms: its average activation is 0.000218 in
  `molt_mlp_shrink_s0` and 0.164 to 0.191 in the other four arms. In both MLP-molting
  arms every layer 0 unit is quieter than the quietest layer 0 unit of `standard_s0`.
  ReDo's score, which divides by the layer's own average, flags none of the shrink arm's
  layer 0 units, because the whole layer is quiet.
- **Decision:** record it as an observation from one seed, with no interpretation (C9).
  Two readings point opposite ways: attention learned to route around a layer whose MLP
  kept being reset (adaptation), or layer 0 never recovered from the molts (damage, which
  would show as a cost). It gives direct evidence motivating C8 (2611.35333: layer 0's MLP
  supplies a constant the induction circuit needs) and the planned Rung 3 ablation
  `--molt.skip_layers 0`. The Rung 1 analysis gains two readings, with no science setting
  changed: each layer's mean MLP activation in every arm's final model, for every seed
  (if `ctrl_random` and `ctrl_attn` show the same layer 0 effect, it comes from resetting
  in general; if only `molt_mlp` and `molt_mlp_shrink` do, from resetting MLPs); and the
  induction probe for the molting arms (a silent layer 0 with working induction fits the
  routing reading; weak induction fits the damage reading). Both carry into the seed 1
  comparison.
- **Alternatives:** fold it into D-044 (rejected: D-044 is about the dormant threshold;
  this is a structural difference between arms).
- **Why:** Ritik's decision: capture it while it is fresh, and look for it in the right
  places before seed 1.

### D-046 · 2026-12-17 · The dormant control resets a fixed 1% of each layer's MLP units
- **Context:** with ReDo's rule `ctrl_dormant_s0` reset 4 units in 15 molts (D-044), so it
  stayed almost the standard arm and could not test C3. The activity measurement shows no
  natural cut point for a threshold in `standard_s0`'s final model: 0.008% of MLP units
  score at most 0.1 of their layer's average, 0.57% at most 0.5, 5.2% at most 0.7 and
  15.2% at most 0.8 (job 4355373).
- **Decision:** from seed 1 on, `ctrl_dormant` resets, at each of its 15 molts, the 1%
  least-active MLP units of every layer, whatever their activity, in the style of
  continual backprop (Dohare et al., 2024): round(0.01 × 3,072) = 31 units per layer, 372
  of 36,864 per molt. The rest is as in seed 0: a unit's activity is its mean absolute
  activation on one micro-batch of the probe stream in eval mode; a reset unit's incoming
  weights are re-drawn and its outgoing weights set to zero, its AdamW moments are zeroed
  and its learning rate is rewarmed over 200 steps. Ties go to the lower unit index, so
  the choice is deterministic. A new setting, `molt.dormant_share`, does this; its
  default 0 keeps ReDo's rule, so seed 0's stored configs keep their meaning. The arm's
  flags gain `--molt.dormant_share 0.01`. Tests: `tests/test_molt.py` (which units are
  reset, ties, the arm's flags) and `tests/test_optim_and_config.py` (the allowed range).
  D-044 stands as the finding that ReDo's rule does not fire here.
- **Consequences:** `ctrl_dormant` now has one seed under each rule, so whether the share
  rule matches `molt_mlp` (C3) rests on seed 1 alone unless the arm is also run with the
  new rule for seed 0 (one core, about 4 A100-hours, plus two transplants and the probes;
  not decided). The other five arms run the same code paths as in seed 0. Continual
  backprop ranks units by a utility that also weighs their outgoing weights and spares
  recently reset units; this control ranks by activity alone, as ReDo does.
- **Alternatives:** a ReDo threshold above 0.1 (rejected: the measurement shows no
  natural cut point to choose it by).
- **Why:** Ritik's decision, from the activity measurement.

### D-047 · 2026-12-18 · Run the dormant control for seed 0 under the fixed-share rule too
- **Context:** D-046 moved `ctrl_dormant` to the fixed-share rule from seed 1 on, so it
  was the one arm with only one seed under its own rule: `ctrl_dormant_s0` ran ReDo's
  rule. D-046 left a seed 0 rerun undecided.
- **Decision:** run the arm for seed 0 under the share rule as a separate core,
  `ctrl_dormant_share_s0` (Sol job 4556998), with the arm's flags from
  `experiments/killtest_common.sh` and `--train.seed 0`, from the same commit as seed
  1's cores (`795e506`), then its two transplants and its probes. It is submitted with
  `sbatch` directly, because `killtest.sh` names runs by arm and seed. `ctrl_dormant_s0`
  and its records stay as they are, as the ReDo-rule run. For the share rule the two
  seeds are `ctrl_dormant_share_s0` and `ctrl_dormant_s1`; the names differ because
  seed 1 was queued under the arm's name before this decision. `docs/01_IDEA_EXPLAINED.md`
  and `docs/02_PRIOR_WORK_AND_NOVELTY.md` now describe the share rule, with ReDo as what
  seed 0 first used and why it changed. The seed 1 pre-registration gains a dated
  addendum saying how the two runs are read.
- **Alternatives:** keep one seed under the share rule (rejected: the arm could not be
  compared across seeds); rename seed 1's run to match (not done: it would mean
  cancelling a queued job, and changing the scripts would move seed 1's remaining cores
  to a different commit from the first three).
- **Why:** Ritik's decision: every arm gets two seeds under the rule it reports.

### D-048 · 2026-12-19 · Let Slurm start the follow-ups of a queued core
- **Context:** the follow-ups of a core were submitted only after the core finished,
  by the coding assistant, which watched the queue from the Mac through Ritik's Sol
  login. On 2026-12-18 that login closed: `ctrl_attn_s1` and `ctrl_random_s1` finished
  and their follow-ups sat unsubmitted for up to 24 hours. D-018 had ruled out Slurm
  dependencies because a core that times out and is resubmitted gets a new job id,
  leaving an `afterok` follow-up waiting on a dead id. That risk was sized for 12-hour
  jobs near their limit; the d12 cores take about 4 hours inside a 6-hour limit.
- **Decision:** the follow-ups of `ctrl_dormant_s1` (job 4456825) and
  `ctrl_dormant_share_s0` (job 4556998) are submitted now with
  `--dependency=afterok:<core job id>`: two transplants and a probe each, jobs 4682818
  to 4682823, with the flags `killtest_followups.sh` uses and the label `ctrl_dormant`
  for both cores, so that plots average the share rule's two seeds (`ctrl_dormant_s0`'s
  transplants carry the same label and are left out of those plots). Each run is claimed
  as the script claims it (the transplant's run directory, the core's `.probe_submitted`
  marker), so a rerun of the script skips them. The watcher keeps running to notice
  failures, but no longer has to submit anything. The checker still runs on each core
  when it ends; since the follow-ups no longer wait for it, a failed check means
  cancelling that core's follow-ups and setting their results aside.
- **Failure mode:** if a core fails or times out, its follow-ups stay pending with an
  unmet dependency. If a core is ever resubmitted, its dependent jobs must be cancelled
  and resubmitted against the new job id.
- **Alternatives:** keep the watcher as the only path (rejected: it has already cost a
  day); change `killtest_followups.sh` to submit with dependencies (not done: the code on
  Sol stays at `795e506` until seed 1 has run, and two cores are left).
- **Why:** Ritik's decision: Slurm does the waiting, so a closed login no longer stalls
  the pipeline.
