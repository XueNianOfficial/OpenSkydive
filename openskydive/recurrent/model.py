"""Learned state only. No simulator dependency or explicit location register."""

import torch
from torch import nn

from ..pixels.net import ROOT

OUT = ROOT / "artifacts" / "recurrent"


class Memory(nn.Module):
    def __init__(self, short=False):
        super().__init__()
        # Slot inputs: role probabilities, four exits, observation present.
        self.spatial = nn.GRU(10, 48)
        with torch.no_grad():
            # Long retention prior when the input is blank. Give visible
            # observations an offset so the write gate can still learn quickly.
            self.spatial.bias_ih_l0[48:96].fill_(5 if short else 10)
            if not short:
                self.spatial.weight_ih_l0[48:96, -1].fill_(-1.0)
        self.read = nn.Linear(48, 9)
        self.command = nn.GRU(2, 16)
        self.task = nn.Sequential(nn.Linear(26, 64), nn.GELU(), nn.Linear(64, 5))

    def write(self, observations, previous=None):
        return self.spatial(observations * 8, previous)

    def intent(self, signal, previous=None):
        return self.command(signal * 4, previous)


class RecurrentTransformer(nn.Module):
    """Local multi-head attention, residual MLP and a value bottleneck.

    Each token attends only to accessible adjacent slots. Zero-preserving
    value and output projections keep unseen goals from creating a signal.
    """

    def __init__(self, width=16, heads=2):
        super().__init__()
        self.heads = heads
        self.dim = width // heads
        self.embed = nn.Linear(1, width, bias=False)
        self.q = nn.Linear(width, width)
        self.kv = nn.Linear(width, 2 * width, bias=False)
        self.out = nn.Linear(width, width, bias=False)
        self.ff = nn.Sequential(
            nn.Linear(width, width * 2, bias=False),
            nn.ReLU(),
            nn.Linear(width * 2, width, bias=False),
        )
        self.value = nn.Linear(width, 1, bias=False)

    def forward(self, field, indices, allowed, seeds):
        # Batched, flattened gather indices include each example's offset.
        x = self.embed(field.unsqueeze(-1))
        q = self.q(x).unflatten(-1, (self.heads, self.dim))
        kv = self.kv(x).flatten(0, 1)[indices]
        k, v = kv.unflatten(-1, (self.heads, self.dim * 2)).chunk(2, -1)
        logits = (q.unsqueeze(2) * k).sum(-1) * (8 / self.dim**0.5)
        weights = logits.masked_fill(~allowed[..., None], -1e4).softmax(2)
        y = (weights.masked_fill(~allowed[..., None], 0)[:, :, :, :, None] * v).sum(2)
        z = x + self.out(y.flatten(-2))
        score = self.value(z + self.ff(z)).squeeze(-1).abs()
        return torch.where(seeds, 1.0, score.clamp_max(1.0))


def gather_index(edges):
    offsets = torch.arange(edges.size(0), device=edges.device)[:, None, None]
    return edges.clamp_min(0) + offsets * edges.size(1)
