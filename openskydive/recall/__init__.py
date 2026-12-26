"""Isolated Relay memory and plan-revision experiments. No native I/O."""

from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from ..continuum.policy import D, RecurrentBlock
from ..relay import APPS, BUTTONS

OUT = Path(__file__).resolve().parents[2] / "artifacts" / "recall"
KINDS = ("frame", "gru", "transformer", "hybrid")
READONLY = "hybrid_readonly"
COMMANDS = (
    "",
    "记为工作窗口",
    "记为备用窗口",
    "改去工作窗口",
    "改去备用窗口",
    "暂停",
    "继续",
)
WAIT = len(APPS)


def observe(reader, rgb):
    from ..relay.model import read_grid, shrink

    # No simulator metadata or crop enters the policy.
    x = torch.from_numpy(shrink(rgb)).unsqueeze(0)
    scores, cells = read_grid(reader(x))
    return scores[0], cells[0]


def load_reader(path):
    from ..relay.model import Reader

    net = Reader()
    net.load_state_dict(
        torch.load(path, map_location="cpu", weights_only=True)["reader"]
    )
    return net.eval().requires_grad_(False)


def vector(scores, commands):
    return torch.cat(
        (
            scores[..., len(BUTTONS) : len(BUTTONS) + WAIT],
            F.one_hot(commands, len(COMMANDS)).float(),
        ),
        dim=-1,
    )


class Policy(nn.Module):
    """Predict the current proposal at every observation without an external slot table."""

    def __init__(self, kind):
        super().__init__()
        if kind not in KINDS:
            raise ValueError(kind)
        self.kind = kind
        self.embed = nn.Sequential(
            nn.Linear(WAIT + len(COMMANDS), D), nn.LayerNorm(D), nn.GELU()
        )
        self.gru = nn.GRU(D, D, batch_first=True) if kind in ("gru", "hybrid") else None
        self.block = RecurrentBlock() if kind in ("transformer", "hybrid") else None
        self.head = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, WAIT + 1))

    def forward(self, x, state=None):
        h, caches = state or (None, (None, None))
        z = self.embed(x)
        if self.gru is not None:
            z, h = self.gru(z, h)
        updated = []
        if self.block is not None:
            for cache in caches:
                z, kv = self.block(z, cache)
                updated.append(kv)
        return self.head(z), (h, updated)


def visual_command(gate, scores, command):
    """Optional standing instruction: a successful save marks the working window.

    Explicit user events take priority. Returns an event, never an action.
    """
    writes = gate(scores).argmax(-1).bool() & (command == 0)
    return torch.where(writes, torch.ones_like(command), command)


class Session:
    """One bounded episode per session. Retain only neural state, no labels or action history."""

    def __init__(self, model, limit=256, *, readonly_idle=False, save_gate=None):
        self.save_gate = save_gate
        self.readonly_idle = readonly_idle
        self.model = model
        self.limit = limit
        self.reset()

    def reset(self):
        self.state = None
        self.tick = 0

    @torch.inference_mode()
    def advance(self, scores, command):
        if self.tick >= self.limit:
            raise RuntimeError("episode limit reached, reset required")
        event = torch.tensor(COMMANDS.index(command))
        if self.save_gate is not None:
            event = visual_command(self.save_gate, scores, event)
        x = vector(scores, event)
        logits, new = self.model(x[None, None], self.state)
        if not self.readonly_idle or event.item():
            self.state = new
        self.tick += 1
        return logits[0, 0]
