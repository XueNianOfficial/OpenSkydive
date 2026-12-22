"""Causal visual policy. Batched demonstrations and one-frame inference share weights."""

import torch
from torch import nn
from torch.nn import functional as F

from ..motor import ACTIONS
from . import OUT, VARIANTS
from .vision import NAMES

D = 96
HEADS = 4


class RecurrentBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, D * 3))
        self.out = nn.Linear(D, D)
        self.ff = nn.Sequential(
            nn.LayerNorm(D), nn.Linear(D, D * 2), nn.GELU(), nn.Linear(D * 2, D)
        )
        self.register_buffer(
            "slopes",
            torch.tensor([0.0, 0.025, 0.1, 0.4])[:, None, None],
            persistent=False,
        )

    def forward(self, x, cache):
        b, t, d = x.shape
        q, k, v = (
            self.qkv(x).reshape(b, t, 3, HEADS, -1).permute(2, 0, 3, 1, 4).unbind()
        )
        if cache is not None:
            assert t == 1
            k, v = (torch.cat([old, new], 2) for old, new in zip(cache, (k, v)))
        positions = torch.arange(k.size(2), device=x.device)
        age = positions[-t:, None] - positions
        bias = (-self.slopes * age).masked_fill(age < 0, -torch.inf)
        h = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        x = x + self.out(h.transpose(1, 2).reshape(b, t, d))
        return x + self.ff(x), (k, v)


class Policy(nn.Module):
    def __init__(self, kind):
        super().__init__()
        if kind not in VARIANTS:
            raise ValueError(kind)
        self.kind = kind
        self.prev = nn.Embedding(len(ACTIONS) + 1, D)
        self.roles = nn.Parameter(torch.randn(len(NAMES), 32) * 0.2)
        self.focus = nn.Linear(D, 32)
        self.visual = nn.Linear(len(NAMES) * 17, D)
        self.fusion = nn.LayerNorm(D)
        self.gru = nn.GRU(D, D, batch_first=True) if kind != "transformer" else None
        self.block = RecurrentBlock() if kind != "gru" else None
        self.norm = nn.LayerNorm(D)
        self.head = nn.Linear(D, len(ACTIONS) + 4 + 64)

    def forward(self, tokens, prev, state=None):
        h, caches = state or (None, [None, None])
        a = self.prev(prev)
        attention = (self.focus(a) @ self.roles.T + 3 * tokens[..., 0]).softmax(-1)
        visual = self.visual((tokens * (1 + 4 * attention[..., None])).flatten(-2))
        x = self.fusion(a + visual)
        if self.gru is not None:
            x, h = self.gru(x, h)
        updated = []
        if self.block is not None:
            for kv in caches:
                x, new = self.block(x, kv)
                updated.append(new)
        logits, writes, query, key = self.head(self.norm(x)).split(
            [len(ACTIONS), 4, 32, 32], -1
        )
        return logits, writes, query, key, attention, (h, updated)

    @classmethod
    def load(cls, kind):
        net = cls(kind)
        net.load_state_dict(
            torch.load(OUT / f"{kind}.pt", weights_only=True, map_location="cpu")
        )
        return net.eval()


def address(q, k, age):
    # Candidate keys are contextual embeddings, not indices of semantic slots.
    return q @ k.transpose(-2, -1) / 32**0.5 - 0.20 * age
