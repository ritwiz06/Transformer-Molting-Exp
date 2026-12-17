"""Molting: periodic re-initialization of selected parameters during pretraining.

One ``Molter`` owns the molt schedule for a run. At each molt event it

1. chooses the layers to molt (all layers, or a round-robin subset),
2. re-draws the selected entries from the model's own initializer, optionally
   interpolating with the current values (shrink-and-perturb),
3. zeroes the AdamW moments of exactly those entries, and
4. ramps their effective learning rate back up over ``rewarm_steps`` optimizer steps.

Steps 3 and 4 work entry by entry and identically for every target, so the main arm and
the controls differ only in *which* entries are shed (docs/DECISIONS.md, D-016):

* kind targets ("mlp", "attn", "embed", ...): the main arm ("mlp") and the attention
  control ("attn"). Whole tensors are shed.
* "random": a fixed random mask over block matrices, sized like the MLP share. Controls
  for "is it *which* parameters are shed, or only *how many*?" (Knowledge Evolution).
* "dormant": reset of low-activity MLP units only, by ReDo's threshold or as a fixed
  share of each layer's least-active units. Controls for "is molting just plasticity
  maintenance?"

How the rewarm works: AdamW's update is linear in the learning rate, so scaling one
entry's LR by f is the same as keeping f of that entry's update. The trainer calls
``before_optimizer_step`` (snapshot the entries being rewarmed) and
``after_optimizer_step`` (keep a fraction f of their update). Entries not being rewarmed
are untouched, so a partial reset never slows down the rest of its tensor.

Fresh values are drawn on the CPU from a generator derived from (run seed, "molt", event
index), so a molt is reproducible on any device and after resuming from a checkpoint, and
never coincides with randomness used elsewhere (``runtime.derived_generator``).
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass, field

import torch

from molting.config import MoltConfig
from molting.model import GPT
from molting.runtime import derived_generator


@dataclass
class MoltEvent:
    """What one molt did. Logged to events.jsonl."""

    step: int
    index: int
    target: str
    layers: list[int]
    n_params_reset: int
    frac_params_reset: float  # share of all model parameters that were re-drawn
    rel_change: float  # ||p_after - p_before|| / ||p_before|| over the touched tensors
    n_dormant_units: int | None = None
    tensors: list[str] = field(default_factory=list)


@dataclass
class _Rewarm:
    molt_step: int
    mask: torch.Tensor | None  # None = the whole tensor


def growout_start(cfg: MoltConfig, total_steps: int) -> int:
    """First step of the grow-out phase; no molts at or after this step."""
    return int((1.0 - cfg.growout_frac) * total_steps)


def molt_steps(cfg: MoltConfig, total_steps: int) -> list[int]:
    """The steps at which a run molts: multiples of ``cfg.every`` from ``cfg.start`` on,
    never step 0 and never in grow-out; empty for the baseline. Training (``Molter``) and
    analysis both read the schedule from here, so they cannot disagree (D-026)."""
    if cfg.target == "none" or cfg.every <= 0:
        return []
    end = growout_start(cfg, total_steps)
    return [s for s in range(1, total_steps) if cfg.start <= s < end and s % cfg.every == 0]


class Molter:
    def __init__(
        self,
        model: GPT,
        optimizer: torch.optim.Optimizer,
        cfg: MoltConfig,
        total_steps: int,
        seed: int,
    ) -> None:
        self.model = model
        self.optimizer = optimizer
        self.cfg = cfg
        self.total_steps = total_steps
        self.seed = seed
        self.events_done = 0
        self._params = dict(model.named_parameters())
        self._rewarm: dict[str, _Rewarm] = {}
        self._snapshot: dict[str, tuple[torch.Tensor, float]] = {}
        self._random_masks: dict[str, torch.Tensor] | None = None
        self._molt_steps = frozenset(molt_steps(cfg, total_steps))

    # ----- schedule --------------------------------------------------------------------

    @property
    def molt_end(self) -> int:
        """First step of the grow-out phase; no molts at or after this step."""
        return growout_start(self.cfg, self.total_steps)

    def should_molt(self, step: int) -> bool:
        return step in self._molt_steps

    def planned_steps(self) -> list[int]:
        return sorted(self._molt_steps)

    def layers_for_event(self, event_index: int) -> list[int]:
        n = self.model.cfg.n_layer
        skip = self.cfg.skip_layer_set()
        if self.cfg.layers == "all":
            chosen = list(range(n))
        else:
            period = int(self.cfg.layers.split(":", 1)[1])
            if period < 1:
                raise ValueError("roundrobin period must be >= 1")
            chosen = [i for i in range(n) if i % period == event_index % period]
        return [i for i in chosen if i not in skip]

    # ----- learning-rate rewarm ----------------------------------------------------------

    def rewarm_factor(self, molt_step: int, step: int) -> float:
        """Fraction of the normal update applied at ``step`` to an entry molted at
        ``molt_step``: 1/R, 2/R, ..., 1 over R = rewarm_steps optimizer steps."""
        if self.cfg.rewarm_steps <= 0:
            return 1.0
        return min(1.0, (step - molt_step + 1) / self.cfg.rewarm_steps)

    @torch.no_grad()
    def before_optimizer_step(self, step: int) -> None:
        self._snapshot = {}
        for name, rw in list(self._rewarm.items()):
            f = self.rewarm_factor(rw.molt_step, step)
            if f >= 1.0:
                del self._rewarm[name]
                continue
            self._snapshot[name] = (self._params[name].detach().clone(), f)

    @torch.no_grad()
    def after_optimizer_step(self) -> None:
        for name, (before, f) in self._snapshot.items():
            p = self._params[name]
            damped = before + f * (p - before)
            mask = self._rewarm[name].mask
            p.copy_(damped if mask is None else torch.where(mask, damped, p))
        self._snapshot = {}

    def rewarming(self) -> list[str]:
        """Names of tensors with entries currently being rewarmed (for logs and tests)."""
        return sorted(self._rewarm)

    # ----- molting ---------------------------------------------------------------------

    def _generator(self, event_index: int) -> torch.Generator:
        return derived_generator(self.seed, "molt", event_index)

    @torch.no_grad()
    def molt(
        self,
        step: int,
        batch: torch.Tensor | None = None,
        autocast: contextlib.AbstractContextManager | None = None,
    ) -> MoltEvent:
        """Run one molt event. ``batch`` (token ids, on the model's device) is required
        only for target="dormant", which needs activations to find dormant units."""
        index = self.events_done
        layers = self.layers_for_event(index)
        gen = self._generator(index)
        n_dormant = None

        if self.cfg.target == "random":
            resets = self._select_random(layers)
        elif self.cfg.target == "dormant":
            if batch is None:
                raise ValueError("target='dormant' needs a batch to measure activations")
            resets, n_dormant = self._select_dormant(layers, batch, autocast)
        else:
            selected = self.model.params_of(set(self.cfg.kinds()), set(layers))
            resets = {info.name: None for info, _ in selected}

        n_reset, num, den = 0, 0.0, 0.0
        for name, mask in resets.items():
            p = self._params[name]
            new = self._new_values(name, p, mask, gen)
            num += (new - p).float().pow(2).sum().item()
            den += p.float().pow(2).sum().item()
            p.copy_(new)
            self._zero_moments(p, mask)
            self._rewarm[name] = _Rewarm(step, mask)
            n_reset += p.numel() if mask is None else int(mask.sum().item())

        self.events_done += 1
        total = sum(p.numel() for p in self.model.parameters())
        return MoltEvent(
            step=step,
            index=index,
            target=self.cfg.target,
            layers=layers,
            n_params_reset=n_reset,
            frac_params_reset=n_reset / total,
            rel_change=(num / den) ** 0.5 if den > 0 else 0.0,
            n_dormant_units=n_dormant,
            tensors=sorted(resets),
        )

    def _new_values(
        self, name: str, p: torch.Tensor, mask: torch.Tensor | None, gen: torch.Generator
    ) -> torch.Tensor:
        """Post-molt values of ``p``. Masked-out entries keep their current value.

        The dormant control follows ReDo exactly: a dormant unit's incoming weights (rows
        of mlp.fc) are re-drawn and its outgoing weights (columns of mlp.proj) are set to
        zero, so the network's function does not jump at the moment of the reset.
        """
        if self.cfg.target == "dormant" and name.endswith("mlp.proj.weight"):
            return p.masked_fill(mask, 0.0)
        fresh = self.model.fresh_value(name, p.shape, gen).to(p.device, p.dtype)
        s = self.cfg.shrink
        new = fresh if s == 0.0 else s * p + (1.0 - s) * fresh
        return new if mask is None else torch.where(mask, new, p)

    def _zero_moments(self, p: torch.Tensor, mask: torch.Tensor | None) -> None:
        """Zero AdamW's first and second moments for the reset entries.

        AdamW's step count is shared by the whole tensor, so it is left as is for every
        target (one rule for all arms). With bias correction near 1, an entry's first
        update after the reset is about 0.1 / sqrt(0.05) ~ 0.45 of a full-size update,
        reaching full size within ~20 steps as the moments refill.
        """
        if not self.cfg.reset_optimizer_state:
            return
        state = self.optimizer.state.get(p)
        if not state:
            return
        for key in ("exp_avg", "exp_avg_sq"):
            if key in state:
                if mask is None:
                    state[key].zero_()
                else:
                    state[key].masked_fill_(mask, 0.0)

    def _select_random(self, layers: list[int]) -> dict[str, torch.Tensor]:
        """Fixed masks, drawn once per run as in Knowledge Evolution, over the attention
        and MLP matrices; each molt re-draws the masked entries of the selected layers."""
        if self._random_masks is None:
            gen = derived_generator(self.seed, "random_mask")
            self._random_masks = {
                info.name: (torch.rand(p.shape, generator=gen) < self.cfg.random_frac).to(p.device)
                for info, p in self.model.params_of({"attn", "mlp"})
            }
        return {
            info.name: self._random_masks[info.name]
            for info, _ in self.model.params_of({"attn", "mlp"}, set(layers))
        }

    def _select_dormant(
        self,
        layers: list[int],
        batch: torch.Tensor,
        autocast: contextlib.AbstractContextManager | None,
    ) -> tuple[dict[str, torch.Tensor], int]:
        """Choose the MLP units to reset from their mean |activation| on ``batch``.

        By default ReDo's rule (Sokar et al., 2023): a unit is dormant if its activation is
        at most ``dormant_tau`` times its layer's average. With ``dormant_share`` > 0, the
        ``dormant_share`` least-active units of each layer instead, whatever their
        activation, as in continual backprop (Dohare et al., 2024), because at d12 ReDo's
        threshold finds almost no units (D-044, D-046)."""
        blocks = self.model.blocks
        was_training = self.model.training
        for i in layers:
            blocks[i].mlp.track_activations = True
        try:
            self.model.eval()
            with autocast or contextlib.nullcontext():
                self.model(batch)
        finally:
            self.model.train(was_training)
            for i in layers:
                blocks[i].mlp.track_activations = False

        resets: dict[str, torch.Tensor] = {}
        n_dormant = 0
        for i in layers:
            mlp = blocks[i].mlp
            act, mlp.last_act_absmean = mlp.last_act_absmean, None
            if act is None:
                continue
            if self.cfg.dormant_share > 0.0:
                n_least = max(1, round(self.cfg.dormant_share * act.numel()))
                # A stable sort breaks ties by unit index, so the choice is deterministic.
                least = torch.sort(act, stable=True).indices[:n_least]
                dormant = torch.zeros_like(act, dtype=torch.bool).index_fill_(0, least, True)
            else:
                dormant = act / (act.mean() + 1e-12) <= self.cfg.dormant_tau  # (hidden,)
            if not dormant.any():
                continue
            n_dormant += int(dormant.sum().item())
            fc, proj = mlp.fc.weight, mlp.proj.weight  # (hidden, d), (d, hidden)
            resets[f"blocks.{i}.mlp.fc.weight"] = dormant[:, None].expand_as(fc).contiguous()
            resets[f"blocks.{i}.mlp.proj.weight"] = dormant[None, :].expand_as(proj).contiguous()
        return resets, n_dormant

    # ----- checkpointing ---------------------------------------------------------------

    def state_dict(self) -> dict:
        return {
            "events_done": self.events_done,
            "rewarm": {
                name: {"molt_step": rw.molt_step, "mask": rw.mask}
                for name, rw in self._rewarm.items()
            },
        }

    def load_state_dict(self, state: dict) -> None:
        self.events_done = state["events_done"]
        self._rewarm = {}
        for name, rw in state["rewarm"].items():
            mask = rw["mask"]
            if mask is not None:
                mask = mask.to(self._params[name].device)
            self._rewarm[name] = _Rewarm(rw["molt_step"], mask)
        self._random_masks = None  # rebuilt deterministically from the seed when needed
