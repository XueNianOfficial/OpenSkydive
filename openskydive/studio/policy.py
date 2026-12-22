"""Streaming motor and delayed binding prediction. Reuse the stage 11 causal block."""

import torch
from torch import nn
from torch.nn import functional as F

from ..continuum.policy import D, RecurrentBlock
from . import OUT, VARIANTS
from .language import INTENTS

OPS = (
    "move",
    "click",
    "down",
    "up",
    "shift_down",
    "shift_up",
    "ctrl_down",
    "ctrl_up",
    "press_a",
    "char_down",
    "char_up",
    "enter",
    "remember",
    "done",
)
KEY = 32
# Modes include non-command frames and a single moment of observation per binding.
WIDTH = len(INTENTS) + len(OPS) + 1 + 4 + KEY + 2


def embedding(label):
    # Deterministic code for a discovered name, no vocabulary or label table.
    return F.normalize(
        torch.randn(
            KEY,
            generator=torch.Generator().manual_seed(int(label, 36) + 37 ** len(label)),
        ),
        dim=0,
    )


def features(intent, previous, moves, remaining, mouse, held, key, color):
    x = torch.zeros(WIDTH)
    if intent:
        x[INTENTS.index(intent)] = 1.0
    x[len(INTENTS) + (OPS.index(previous) if previous else len(OPS))] = 1.0
    x[-KEY - 6 : -KEY - 2] = torch.tensor([moves, float(remaining > 0), mouse, held])
    x[-KEY - 2 : -2] = key
    x[-2:] = color
    return x


class Core(nn.Module):
    def __init__(self, kind):
        super().__init__()
        if kind not in VARIANTS:
            raise ValueError(kind)
        self.embed = nn.Sequential(nn.Linear(WIDTH, D), nn.LayerNorm(D))
        self.gru = None if kind == "transformer" else nn.GRU(D, D, batch_first=True)
        self.block = None if kind == "gru" else RecurrentBlock()
        self.head = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, len(OPS) + 2))
        self.address = nn.Linear(KEY, KEY, bias=False)
        self.gate = nn.Parameter(torch.tensor(0.0))

    def forward(self, x, state=None):
        h, kv = state or (None, [None, None])
        y = self.embed(x)
        if self.gru is not None:
            y, h = self.gru(y, h)
        updated = []
        if self.block is not None:
            for cache in kv:
                y, new = self.block(y, cache)
                updated.append(new)
        out = self.head(y)
        return out[..., :-2], out[..., -2:], (h, updated)

    def retrieve(self, query, keys, values, context):
        q = F.normalize(self.address(query), dim=-1)
        k = F.normalize(self.address(keys), dim=-1)
        # Newer bindings for the same key supersede earlier versions.
        scores = 24 * (q.unsqueeze(-2) * k).sum(-1)
        age = torch.arange(keys.size(-2) - 1, -1, -1, device=keys.device)
        scores = scores - 2.8 * age.log1p()
        read = (scores.softmax(-1)[..., None] * values).sum(-2)
        return torch.lerp(context, read, self.gate.sigmoid()), scores

    @classmethod
    def load(cls, kind):
        model = cls(kind)
        model.load_state_dict(
            torch.load(OUT / f"{kind}.pt", weights_only=True, map_location="cpu")
        )
        return model.eval()


class State:
    def __init__(self, model, archive=True):
        self.model = model
        self.archive = archive
        self.hidden = None
        self.records = []
        self.tick = 0

    @torch.inference_mode()
    def advance(self, x, store=False, query=False):
        logits, hue, self.hidden = self.model(x[None, None], self.hidden)
        self.tick += 1
        key = x[-KEY - 2 : -2]
        prediction = hue[0, 0]
        scores = []
        if query and self.archive and self.records:
            keys, values = zip(*self.records)
            prediction, s = self.model.retrieve(
                key, torch.stack(keys), torch.stack(values), prediction
            )
            scores = s.tolist()
        if store and self.archive:
            self.records = [(k, v) for k, v in self.records if not torch.equal(k, key)]
            self.records.append((key.clone(), x[-2:].clone()))
        return logits[0, 0], prediction, scores, hue[0, 0]
