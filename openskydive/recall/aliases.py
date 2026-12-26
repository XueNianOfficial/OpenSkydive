"""Learn addresses for previously unseen two-character bookmark names.

A command adapter supplies BIND(name, foreground, eligible) and READ(name).
Session state contains a matrix only. There is no session name-to-slot map.
"""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from . import WAIT

FIRST = "春夏秋冬东西南北青白红蓝星月晨晚山水云海金银风雪松竹梅兰明清远新"
LAST = "光影林园河湖桥港亭台街城峰谷泉帆岛塔溪岸路湾原川雨露叶石书墨茶舟"
VARIANTS = ("concat", "additive", "product")


def encode_name(name):
    if (
        not isinstance(name, str)
        or len(name) != 2
        or name[0] not in FIRST
        or name[1] not in LAST
    ):
        raise ValueError("unsupported name")
    return FIRST.index(name[0]), LAST.index(name[1])


class AliasMemory(nn.Module):
    """Train symbol embeddings, read scale and a no-match score by task loss."""

    def __init__(self, kind="product", width=16):
        super().__init__()
        if kind not in VARIANTS:
            raise ValueError("unknown memory variant")
        self.kind = kind
        self.width = width
        self.size = 2 * width if kind == "concat" else width * width
        self.first = nn.Embedding(len(FIRST), width)
        self.last = nn.Embedding(len(LAST), width)
        self.null = nn.Parameter(torch.tensor(0.5))
        self.scale = nn.Parameter(torch.tensor(2.0))

    def keys(self, names):
        a = F.normalize(self.first(names[..., 0]), dim=-1)
        b = F.normalize(self.last(names[..., 1]), dim=-1)
        if self.kind == "concat":
            return torch.cat((a, b), dim=-1) * (0.5**0.5)
        return (a.unsqueeze(-1) * b.unsqueeze(-2)).flatten(-2)

    def empty(self, batch):
        return self.null.new_zeros((batch, self.size, WAIT))

    def update(self, state, key, value, eligible):
        if self.kind != "additive":
            value = value - (key[:, None] @ state).squeeze(1)
        new = state + key.unsqueeze(2) * value.unsqueeze(1)
        return torch.where(eligible[:, None, None], new, state)

    def query(self, state, keys):
        if (
            keys.ndim not in (2, 3)
            or len(keys) != len(state)
            or keys.shape[-1] != self.size
        ):
            raise ValueError("expected one or more keys per session")
        if keys.ndim == 2:
            logits = torch.bmm(keys.unsqueeze(1), state).squeeze(1)
        else:
            logits = torch.bmm(keys, state)
        return (
            torch.cat([logits, self.null.expand_as(logits[..., :1])], dim=-1)
            * self.scale.exp()
        )

    def forward(self, names, values, eligible, queries):
        if (
            names.ndim != 3
            or names.shape[-1] != 2
            or queries.ndim not in (2, 3)
            or queries.shape[-1] != 2
            or len(names) != len(queries)
            or values.shape != (*names.shape[:2], WAIT)
            or eligible.shape != names.shape[:2]
            or eligible.dtype != torch.bool
        ):
            raise ValueError("incompatible batch, name or event shapes")
        values = values.to(self.null)
        state = self.empty(len(names))
        for k, v, e in zip(
            self.keys(names).unbind(1),
            values.unbind(1),
            eligible.unbind(1),
            strict=True,
        ):
            state = self.update(state, k, v, e)
        return self.query(state, self.keys(queries))


@dataclass(frozen=True)
class PackedState:
    data: torch.Tensor
    scale: torch.Tensor

    def unpack(self):
        return self.data.float() * self.scale

    @property
    def nbytes(self):
        return self.data.nbytes + self.scale.nbytes


class PackedAliasMemory(AliasMemory):
    """Inference-only int8 storage with one scale per session, FP32 math."""

    def __init__(self, width=32):
        super().__init__("product", width)
        self.requires_grad_(False)
        self.eval()

    def empty(self, batch):
        return PackedState(
            super().empty(batch).to(torch.int8), self.null.new_ones((batch, 1, 1))
        )

    def update(self, state, key, value, eligible):
        if not eligible.any():
            return state
        updated = super().update(state.unpack(), key, value, eligible)
        # No shared batch maximum. Unapproved rows retain their exact previous bytes.
        scale = updated.abs().amax(dim=(1, 2), keepdim=True).clamp_min(1e-8) / 127
        quantized = (updated / scale).round().clamp(-127, 127).to(torch.int8)
        mask = eligible[:, None, None]
        return PackedState(
            torch.where(mask, quantized, state.data),
            torch.where(mask, scale, state.scale),
        )

    def query(self, state, keys):
        return super().query(state.unpack(), keys)


@dataclass
class AliasSession:
    """One CPU inference session. The caller owns receipt and request validation."""

    model: AliasMemory

    def __post_init__(self):
        self.reset()

    def reset(self):
        self.state = self.model.empty(1)

    @torch.inference_mode()
    def bind(self, name, foreground, *, eligible):
        if type(eligible) is not bool:
            raise TypeError("explicit eligibility required")
        if not eligible:
            return
        if not isinstance(foreground, torch.Tensor) or foreground.is_complex():
            raise ValueError("expected real foreground scores")
        key = self.model.keys(torch.tensor([encode_name(name)]))
        if (
            foreground.shape != (WAIT,)
            or not torch.isfinite(foreground).all()
            or not ((foreground >= 0) & (foreground <= 1)).all()
        ):
            raise ValueError("invalid foreground scores")
        self.state = self.model.update(
            self.state, key, foreground.to(self.model.null)[None], torch.tensor([True])
        )

    @torch.inference_mode()
    def read(self, name):
        key = self.model.keys(torch.tensor([[encode_name(name)]]))
        return self.model.query(self.state, key)[0, 0]
