"""GPT-style decoder-only Transformer whose parameters are tagged by component kind.

Molting and transplanting both need to select parameters by role (attention, MLP, ...).
To keep that selection in one place, every parameter is classified by ``classify_param``
into exactly one kind:

    embed   token embedding table (wte)
    attn    attention projections of a block (qkv, proj)
    mlp     MLP of a block (fc, proj)
    norm    RMSNorm weights (per block, plus the final norm)
    head    output projection (lm_head)

Classification raises on any unknown name, so adding a parameter without deciding its
kind fails loudly instead of being silently left out of a molt.

Architecture choices (see docs/DECISIONS.md, D-004): pre-norm RMSNorm, rotary position
embeddings, optional parameter-free QK norm, GELU MLP with 4x expansion, no biases,
untied input and output embeddings.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterator
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from molting.config import ModelConfig

KINDS = ("embed", "attn", "mlp", "norm", "head")
_BLOCK_RE = re.compile(r"^blocks\.(\d+)\.(attn|mlp|attn_norm|mlp_norm)\.")


@dataclass(frozen=True)
class ParamInfo:
    """Where a parameter sits in the model."""

    name: str
    kind: str
    layer: int | None  # None for embed, head and the final norm


def classify_param(name: str) -> ParamInfo:
    """Map a parameter name from ``named_parameters()`` to its kind and layer."""
    if name.startswith("wte."):
        return ParamInfo(name, "embed", None)
    if name.startswith("lm_head."):
        return ParamInfo(name, "head", None)
    if name.startswith("final_norm."):
        return ParamInfo(name, "norm", None)
    m = _BLOCK_RE.match(name)
    if m is None:
        raise ValueError(f"cannot classify parameter {name!r}; update classify_param")
    layer, part = int(m.group(1)), m.group(2)
    kind = "norm" if part.endswith("_norm") else part
    return ParamInfo(name, kind, layer)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, (x.size(-1),), self.weight, self.eps)


class Rotary(nn.Module):
    """Rotary position embedding (half-split convention). Has no trainable parameters."""

    def __init__(self, head_dim: int, max_seq_len: int, base: float = 10000.0) -> None:
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        freqs = torch.outer(torch.arange(max_seq_len, dtype=torch.float32), inv_freq)
        self.register_buffer("cos", freqs.cos(), persistent=False)
        self.register_buffer("sin", freqs.sin(), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, H, T, head_dim)
        t = x.size(-2)
        cos = self.cos[:t].to(x.dtype)
        sin = self.sin[:t].to(x.dtype)
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.n_head = cfg.n_head
        self.head_dim = cfg.d_model // cfg.n_head
        self.qk_norm = cfg.qk_norm
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.rotary = Rotary(self.head_dim, cfg.max_seq_len)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, c = x.shape
        q, k, v = self.qkv(x).split(c, dim=2)
        q = q.view(b, t, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(b, t, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(b, t, self.n_head, self.head_dim).transpose(1, 2)
        if self.qk_norm:
            q = F.rms_norm(q, (self.head_dim,))
            k = F.rms_norm(k, (self.head_dim,))
        q, k = self.rotary(q), self.rotary(k)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(b, t, c)
        return self.proj(y)


class MLP(nn.Module):
    """Two-layer MLP. Can record per-unit mean |activation| for dormant-unit detection."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        hidden = cfg.mlp_ratio * cfg.d_model
        self.fc = nn.Linear(cfg.d_model, hidden, bias=False)
        self.proj = nn.Linear(hidden, cfg.d_model, bias=False)
        if cfg.mlp_act not in ("gelu", "relu2"):
            raise ValueError(f"unknown mlp_act {cfg.mlp_act!r}")
        self.act_name = cfg.mlp_act
        self.track_activations = False
        self.last_act_absmean: torch.Tensor | None = None  # (hidden,) when tracking

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.fc(x)
        h = F.gelu(h) if self.act_name == "gelu" else F.relu(h).square()
        if self.track_activations:
            self.last_act_absmean = h.detach().abs().float().mean(dim=tuple(range(h.dim() - 1)))
        return self.proj(h)


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.mlp_norm = RMSNorm(cfg.d_model)
        self.mlp = MLP(cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x))
        x = x + self.mlp(self.mlp_norm(x))
        return x


class GPT(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.wte = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layer))
        self.final_norm = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.reset_all_parameters(generator=None)

    # ----- parameter bookkeeping -------------------------------------------------------

    def param_infos(self) -> Iterator[tuple[ParamInfo, nn.Parameter]]:
        for name, p in self.named_parameters():
            yield classify_param(name), p

    def params_of(
        self, kinds: tuple[str, ...] | set[str], layers: set[int] | None = None
    ) -> list[tuple[ParamInfo, nn.Parameter]]:
        """Parameters of the given kinds. ``layers`` restricts block parameters to those
        layers; non-block parameters (embed, head, final norm) are always included when
        their kind is requested."""
        out = []
        for info, p in self.param_infos():
            if info.kind not in kinds:
                continue
            if layers is not None and info.layer is not None and info.layer not in layers:
                continue
            out.append((info, p))
        return out

    def num_params(self, non_embedding: bool = True) -> int:
        total = 0
        for info, p in self.param_infos():
            if non_embedding and info.kind in ("embed", "head"):
                continue
            total += p.numel()
        return total

    # ----- initialization --------------------------------------------------------------

    def init_std(self, name: str) -> float | None:
        """Init std for a parameter; None means "ones" (norm weights).

        GPT-2 scheme: N(0, 0.02) everywhere, with residual-stream output projections
        scaled by 1/sqrt(2 * n_layer) so the residual variance does not grow with depth.
        """
        info = classify_param(name)
        if info.kind == "norm":
            return None
        if name.endswith("attn.proj.weight") or name.endswith("mlp.proj.weight"):
            return self.cfg.init_std / math.sqrt(2 * self.cfg.n_layer)
        return self.cfg.init_std

    def fresh_value(
        self, name: str, shape: torch.Size, generator: torch.Generator | None
    ) -> torch.Tensor:
        """A freshly initialized CPU float32 tensor for parameter ``name``.

        Drawing on the CPU with an explicit generator makes molts reproducible and
        identical across CUDA, MPS and CPU.
        """
        std = self.init_std(name)
        if std is None:
            return torch.ones(shape)
        return torch.empty(shape).normal_(0.0, std, generator=generator)

    @torch.no_grad()
    def reset_all_parameters(self, generator: torch.Generator | None) -> None:
        for name, p in self.named_parameters():
            p.copy_(self.fresh_value(name, p.shape, generator).to(p.device, p.dtype))

    # ----- forward ---------------------------------------------------------------------

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None, reduction: str = "mean"
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Returns (logits, loss). With ``reduction="none"`` the loss has shape (B, T)."""
        x = self.wte(idx)
        for block in self.blocks:
            x = block(x)
        logits = self.lm_head(self.final_norm(x)).float()
        if targets is None:
            return logits, None
        loss = F.cross_entropy(
            logits.view(-1, logits.size(-1)), targets.reshape(-1), reduction=reduction
        )
        if reduction == "none":
            loss = loss.view_as(targets)
        return logits, loss
