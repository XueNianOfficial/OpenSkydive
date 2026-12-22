"""One causal decision and three differentiable object writes per screenshot."""

import torch
from torch import nn
from torch.nn import functional as F

from . import ACTIONS, OUT


def memory_weights(g):
    # w[t,s] = g[s] prod_{j=s+1..t}(1-g[j]). No future access.
    log = (1 - g.clamp_max(1 - 1e-6)).log().cumsum(1)
    delta = log[:, :, None, :] - log[:, None, :, :]
    future = torch.ones(g.size(1), g.size(1), device=g.device, dtype=torch.bool).triu(1)
    return (
        delta.masked_fill(future[None, :, :, None], -torch.inf).exp() * g[:, None, :, :]
    )


class Motor(nn.Module):
    def __init__(self, bank, variant="full", width=96):
        super().__init__()
        self.variant = variant
        self.register_buffer("bank", F.normalize(bank.float(), dim=-1))
        sims = torch.einsum("brd,crd->rbc", self.bank, self.bank)
        self.register_buffer("scale", (1 - sims).mean((1, 2)).clamp_min(1e-4))
        self.project = nn.Sequential(
            nn.Linear(bank.shape[0] * bank.shape[1], width),
            nn.LayerNorm(width),
            nn.GELU(),
        )
        self.prev = nn.Embedding(len(ACTIONS) + 1, width)
        self.merge = nn.Linear(2 * width, width)
        self.gru = nn.GRU(width, width, batch_first=True)
        self.layer = nn.TransformerEncoderLayer(
            width,
            4,
            width * 2,
            dropout=0.05,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.keys = nn.Parameter(torch.randn(3, width) / width**0.5)
        self.write = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width))
        self.read = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, len(ACTIONS)))

    def visual(self, x):
        sims = torch.einsum(
            "...rd,nrd->...rn", F.normalize(x.float(), dim=-1), self.bank
        )
        return ((sims - 1) / self.scale[:, None] * 3).exp().flatten(-2)

    def forward(self, features, prev):
        z = self.merge(torch.cat([self.project(features), self.prev(prev)], -1))
        if self.variant not in ("no_gru", "local"):
            z = z + self.gru(z)[0]
        if self.variant not in ("no_attention", "local"):
            mask = torch.ones(
                z.shape[1], z.shape[1], device=z.device, dtype=torch.bool
            ).triu(1)
            for _ in range(2):
                z = self.layer(z, src_mask=mask)
        return self.read(z), self.write(z) @ self.keys.T

    @classmethod
    def load(cls, variant="full", device="cuda"):
        state = torch.load(OUT / f"{variant}.pt", map_location="cpu", weights_only=True)
        m = cls(state["bank"], variant)
        m.load_state_dict(state)
        return m.to(device).eval()
