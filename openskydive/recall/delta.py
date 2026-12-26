"""Fixed-size associative matrix with a learned delta update and recurrent query."""

import torch
from torch import nn
from torch.nn import functional as F

from . import COMMANDS, WAIT


class DeltaPolicy(nn.Module):
    """Reader probabilities supply values. Write strength and address are learned.

    Command-to-address mapping is shared across sessions. The model never receives
    the reference role index, simulator state, memory target or correct action.
    """

    def __init__(self, width=8, hidden=32, *, erase=True):
        super().__init__()
        self.width = width
        self.erase = erase
        self.key = nn.Linear(len(COMMANDS), width, bias=False)
        self.strength = nn.Linear(len(COMMANDS), 1, bias=False)
        nn.init.zeros_(self.strength.weight)
        self.control = nn.GRU(len(COMMANDS), hidden, batch_first=True)
        self.query = nn.Linear(hidden, width)
        self.wait = nn.Linear(hidden, 1)
        self.log_scale = nn.Parameter(torch.tensor(2.0))

    def forward(self, x, state=None):
        scores, events = x.split((WAIT, len(COMMANDS)), dim=-1)
        if state is None:
            h = None
            matrix = x.new_zeros((len(x), self.width, WAIT))
        else:
            h, matrix = state
        y, h = self.control(events, h)
        queries = F.normalize(self.query(y), dim=-1)
        keys = F.normalize(self.key(events), dim=-1)
        beta = F.hardsigmoid(6 * self.strength(events))
        values = []
        for k, q, b, v in zip(
            keys.unbind(1),
            queries.unbind(1),
            beta.unbind(1),
            scores.unbind(1),
            strict=True,
        ):
            prior = (k.unsqueeze(1) @ matrix).squeeze(1)
            matrix = matrix + k.unsqueeze(2) * (
                b * (v - prior if self.erase else v)
            ).unsqueeze(1)
            values.append((q.unsqueeze(1) @ matrix).squeeze(1))
        logits = torch.stack(values, dim=1)
        return self.log_scale.exp() * torch.cat([logits, self.wait(y)], -1), (h, matrix)
