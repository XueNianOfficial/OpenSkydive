"""Event-driven goal binding + persistent recurrent neural graph planner."""
from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class Memory:
    selected: tuple = (None, None, None)
    active: int | None = None

    @property
    def goal(self):
        return None if self.active is None else self.selected[self.active]

    def event(self, kind, node=None):
        if kind in (0, 1, 2):
            if node is None or node < 0:
                raise ValueError('A binding needs an explicit user selection')
            stored = list(self.selected)
            stored[kind] = node
            return Memory(tuple(stored), self.active)
        if kind in (3, 4) and node is None:
            return Memory(self.selected, kind - 3)
        raise ValueError('Unknown event or invalid selection')

    def receipt(self, location):
        if self.active not in (0, 1) or self.goal != location:
            raise ValueError('Unexpected pickup confirmation')
        return Memory(self.selected, 2)


def neighbors(x, edges):
    batch = torch.arange(x.size(0), device=x.device)[:, None, None]
    return x[batch, edges.clamp_min(0)]


class Planner(nn.Module):
    """One update moves information one edge. No distances or labels at inference."""
    def __init__(self, width=16):
        super().__init__()
        self.input_head = nn.Sequential(nn.LayerNorm(2560), nn.Linear(2560, 64),
                                        nn.GELU(), nn.Linear(64, 5))
        self.source = nn.Parameter(torch.ones(width) * .35)
        self.message = nn.Sequential(nn.Linear(width, width, bias=False), nn.ReLU(),
                                     nn.Linear(width, width, bias=False), nn.ReLU())
        self.value = nn.Linear(width, 1, bias=False)

    def seed(self, edges, goals):
        mask = F.one_hot(goals, edges.size(1)).bool().unsqueeze(-1)
        return mask, mask * self.source

    def step(self, edges, mask, state):
        msg = neighbors(self.message(state), edges)
        incoming = msg.masked_fill((edges < 0).unsqueeze(-1), 0).amax(dim=2)
        return torch.where(mask, self.source, incoming)

    def scores(self, edges, state):
        v = self.value(state).squeeze(-1)
        return neighbors(v, edges).masked_fill(edges < 0, -1e4)

    def unroll(self, edges, goals, depth):
        mask, h = self.seed(edges, goals)
        for _ in range(depth):
            h = self.step(edges, mask, h)
        return h
