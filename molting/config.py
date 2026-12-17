"""Configuration dataclasses, model presets and a small dataclass-to-CLI bridge.

Every run is fully described by a ``RunConfig``. The resolved config is written to
``runs/<run_name>/config.json`` so any result can be traced back to its exact settings.

CLI convention: fields are addressed with dotted names, for example
``--model.n_layer 12 --molt.every 500 --train.lr 6e-4``. ``--preset d12`` fills the model
shape first; explicit flags then override it.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, get_type_hints


@dataclass
class ModelConfig:
    """Shape of the GPT model."""

    vocab_size: int = 50304  # GPT-2's 50257 padded to a multiple of 64 for speed
    n_layer: int = 12
    n_head: int = 12
    d_model: int = 768
    mlp_ratio: int = 4
    max_seq_len: int = 1024
    mlp_act: str = "gelu"  # "gelu" or "relu2"
    qk_norm: bool = True  # parameter-free RMS norm on queries and keys; stabilizes molts
    init_std: float = 0.02


@dataclass
class MoltConfig:
    """When and how to molt. ``target="none"`` gives the standard-training baseline.

    target:
        "none"     no molting (baseline)
        kinds      one or more of embed, attn, mlp, norm, head joined by "+", e.g. "mlp"
                   or "mlp+norm". "attn" is the control that should not help.
        "random"   Knowledge-Evolution-style control: a fixed random mask over block
                   matrices covering ``random_frac`` of their entries is re-drawn.
        "dormant"  plasticity control on MLP hidden units only. By default ReDo's rule:
                   units whose mean activation is at most ``dormant_tau`` times the layer
                   mean are re-drawn. With ``dormant_share`` > 0, that share of each
                   layer's least-active units is re-drawn at every molt instead.
    """

    target: str = "none"
    every: int = 0  # steps between molt events; 0 disables molting
    start: int = 0  # earliest step at which a molt may happen
    growout_frac: float = 0.2  # final fraction of training with no molts
    layers: str = "all"  # "all" or "roundrobin:N" (molt every N-th layer, cycling)
    skip_layers: str = ""  # comma-separated layer indices never molted, e.g. "0"
    shrink: float = 0.0  # 0 = full re-init; p <- shrink * p + (1 - shrink) * fresh
    reset_optimizer_state: bool = True
    rewarm_steps: int = 200  # LR ramp for molted parameters after each molt
    random_frac: float = 2.0 / 3.0  # share of block entries re-drawn for target="random"
    dormant_tau: float = 0.1  # ReDo threshold for target="dormant"
    # > 0: target="dormant" resets this share of each layer's least-active units instead,
    # because ReDo's threshold finds almost no units at d12 (D-044, D-046).
    dormant_share: float = 0.0

    def kinds(self) -> tuple[str, ...]:
        """Component kinds named by ``target`` (empty for none/random/dormant)."""
        if self.target in ("none", "random", "dormant"):
            return ()
        kinds = tuple(k.strip() for k in self.target.split("+") if k.strip())
        allowed = {"embed", "attn", "mlp", "norm", "head"}
        unknown = set(kinds) - allowed
        if unknown:
            raise ValueError(f"unknown molt target kind(s) {sorted(unknown)}; allowed {allowed}")
        return kinds

    def skip_layer_set(self) -> set[int]:
        return {int(s) for s in self.skip_layers.split(",") if s.strip()}


@dataclass
class DataConfig:
    """Where tokens come from."""

    source: str = "shards"  # "shards" (prepared .bin files) or "synthetic" (tests, smoke runs)
    path: str = "data/fineweb-edu"  # directory holding {train,val}_*.bin and meta.json
    seq_len: int = 1024
    synthetic_vocab: int = 512  # only for source="synthetic"
    # Read every shard into RAM once instead of mapping the files. Random reads from a
    # network filesystem (Sol's scratch) are slow; the batches are identical (D-038).
    in_memory: bool = False


@dataclass
class TrainConfig:
    """Optimization and bookkeeping."""

    total_tokens: int = 2_500_000_000
    micro_batch: int = 16  # sequences per forward pass
    batch_tokens: int = 262_144  # tokens per optimizer step (micro-batches are accumulated)
    lr: float = 6e-4
    min_lr_frac: float = 0.0  # LR at the end of the decay as a fraction of lr
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    warmup_steps: int = 500
    schedule: str = "wsd"  # "wsd" (warmup-stable-decay) or "cosine"
    decay_frac: float = 0.2  # WSD: final fraction of steps spent decaying the LR
    eval_every: int = 250
    eval_tokens: int = 4_194_304
    eval_after_molt: bool = True  # extra val eval right after each molt (logged separately)
    log_every: int = 10
    ckpt_every: int = 1000
    save_molt_checkpoints: bool = False  # save weights right before and after each molt
    seed: int = 0
    device: str = "auto"  # "auto", "cuda", "mps" or "cpu"
    dtype: str = "auto"  # "auto" (bf16 on CUDA, fp32 elsewhere), "bf16" or "fp32"
    compile: bool = False


@dataclass
class RunConfig:
    """Everything needed to reproduce one pretraining run."""

    run_name: str = "debug"
    runs_dir: str = "runs"
    notes: str = ""  # free text; copied into the run summary
    model: ModelConfig = field(default_factory=ModelConfig)
    molt: MoltConfig = field(default_factory=MoltConfig)
    data: DataConfig = field(default_factory=DataConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> RunConfig:
        return cls(
            run_name=d["run_name"],
            runs_dir=d.get("runs_dir", "runs"),
            notes=d.get("notes", ""),
            model=ModelConfig(**d["model"]),
            molt=MoltConfig(**d["molt"]),
            data=DataConfig(**d["data"]),
            train=TrainConfig(**d["train"]),
        )


# Model shapes. Parameter counts include untied input and output embeddings
# (2 x 50304 x d_model), which dominate at small sizes.
PRESETS: dict[str, dict[str, Any]] = {
    # Unit tests and CPU smoke runs.
    "tiny": dict(n_layer=2, n_head=2, d_model=64, max_seq_len=128, vocab_size=512),
    # About 10.6M non-embedding parameters; the Mac demo size.
    "d6": dict(n_layer=6, n_head=6, d_model=384),
    # About 85M non-embedding (GPT-2 small shape); the main kill-test size.
    "d12": dict(n_layer=12, n_head=12, d_model=768),
    # About 302M non-embedding (GPT-2 medium shape); the scale-up rung.
    "d24": dict(n_layer=24, n_head=16, d_model=1024),
}


def _parse_bool(s: str) -> bool:
    if s.lower() in ("1", "true", "yes", "y"):
        return True
    if s.lower() in ("0", "false", "no", "n"):
        return False
    raise argparse.ArgumentTypeError(f"expected a boolean, got {s!r}")


def add_dataclass_args(parser: argparse.ArgumentParser, prefix: str, cls: type) -> None:
    """Add one ``--prefix.field`` flag per dataclass field. Defaults stay None so that
    only flags the user actually passed override presets and config files."""
    hints = get_type_hints(cls)
    for f in fields(cls):
        typ = hints[f.name]
        conv = _parse_bool if typ is bool else typ
        parser.add_argument(
            f"--{prefix}.{f.name}", type=conv, default=None, help=f"default: {f.default}"
        )


def apply_overrides(obj: Any, args: argparse.Namespace, prefix: str) -> None:
    for f in fields(obj):
        value = getattr(args, f"{prefix}.{f.name}", None)
        if value is not None:
            setattr(obj, f.name, value)


def build_run_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", type=str, default=None, help="JSON file with a full RunConfig")
    parser.add_argument("--preset", type=str, default=None, choices=sorted(PRESETS))
    parser.add_argument("--run_name", type=str, default=None)
    parser.add_argument("--runs_dir", type=str, default=None)
    parser.add_argument("--notes", type=str, default=None)
    add_dataclass_args(parser, "model", ModelConfig)
    add_dataclass_args(parser, "molt", MoltConfig)
    add_dataclass_args(parser, "data", DataConfig)
    add_dataclass_args(parser, "train", TrainConfig)
    return parser


def resolve_run_config(args: argparse.Namespace) -> RunConfig:
    """Precedence, lowest to highest: dataclass defaults, --config file, --preset, flags."""
    if args.config:
        cfg = RunConfig.from_dict(json.loads(Path(args.config).read_text()))
    else:
        cfg = RunConfig()
    if args.preset:
        for k, v in PRESETS[args.preset].items():
            setattr(cfg.model, k, v)
    for name in ("run_name", "runs_dir", "notes"):
        if getattr(args, name) is not None:
            setattr(cfg, name, getattr(args, name))
    apply_overrides(cfg.model, args, "model")
    apply_overrides(cfg.molt, args, "molt")
    apply_overrides(cfg.data, args, "data")
    apply_overrides(cfg.train, args, "train")
    validate(cfg)
    return cfg


def validate(cfg: RunConfig) -> None:
    """Fail fast on settings that would silently produce a meaningless run."""
    m, t, d, mo = cfg.model, cfg.train, cfg.data, cfg.molt
    if m.d_model % m.n_head != 0:
        raise ValueError("d_model must be divisible by n_head")
    if (m.d_model // m.n_head) % 2 != 0:
        raise ValueError("head dim must be even for rotary embeddings")
    if d.seq_len > m.max_seq_len:
        raise ValueError(f"data.seq_len {d.seq_len} exceeds model.max_seq_len {m.max_seq_len}")
    if t.batch_tokens % (t.micro_batch * d.seq_len) != 0:
        raise ValueError("train.batch_tokens must be a multiple of micro_batch * seq_len")
    if not 0.0 <= mo.shrink <= 1.0:
        raise ValueError("molt.shrink must be in [0, 1]")
    if not 0.0 <= mo.dormant_share < 1.0:
        raise ValueError("molt.dormant_share must be in [0, 1)")
    if not 0.0 <= mo.growout_frac < 1.0:
        raise ValueError("molt.growout_frac must be in [0, 1)")
    if mo.layers != "all" and not mo.layers.startswith("roundrobin:"):
        raise ValueError("molt.layers must be 'all' or 'roundrobin:N'")
    mo.kinds()  # raises on unknown kinds
    if mo.target != "none" and mo.every <= 0:
        raise ValueError("molt.every must be > 0 when a molt target is set")
    if mo.target == "dormant" and mo.rewarm_steps > mo.every:
        # A later dormant molt would replace the rewarm mask of an earlier one while it is
        # still active, cutting that earlier rewarm short.
        raise ValueError("for target='dormant', molt.rewarm_steps must be <= molt.every")
