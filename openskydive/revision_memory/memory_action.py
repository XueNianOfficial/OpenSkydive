"""Two-frame M4 write policies and synthetic history-only interference."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .memory import FEATURES, FrameModel, OnlineWriter, _check_batch
from .memory_action_pilot import attenuate
from .memory_episode import make_episode

ACTION_FORMAT = "openskydive.action-value.v4"
ACTION_ARMS = ("action_pair", "coverage_pair", "action_ordered", "coverage_ordered")
ACTION_SEEDS = (69401, 69402, 69403)
CONTEXTS = ("clear", "faded", "overlay")


def overlay(p, seed):
    """Move a small opaque panel without consulting either event or the user's target."""
    rng = np.random.default_rng(np.random.SeedSequence([802617, int(seed)]))
    h, w = p.frames.shape[-2:]
    width, height = int(rng.integers(14, 29)), int(rng.integers(8, 19))
    duration = int(rng.integers(6, 17))
    start = int(rng.integers(0, len(p.frames)-duration+1))
    x0, y0 = int(rng.integers(w-width+1)), int(rng.integers(h-height+1))
    dx, dy = int(rng.choice((-3, -2, -1, 1, 2, 3))), int(rng.integers(-1, 2))
    frames = p.frames.copy()
    for k in range(duration):
        x = min(w-width, max(0, x0+k*dx))
        y = min(h-height, max(0, y0+k*dy))
        panel = frames[start+k, :, y:y+height, x:x+width]
        panel[:] = np.array([73, 93, 123], np.uint8)[:, None, None]
        panel[:, :2] = np.array([117, 134, 161], np.uint8)[:, None, None]
    return replace(p, frames=frames)


def make_action_episode(seed: int, history: int, split="train", condition="clear"):
    p = make_episode(seed, history, split)
    if condition == "clear":
        return p
    if condition == "faded":
        return attenuate(p, seed)
    if condition == "overlay":
        return overlay(p, seed)
    raise ValueError("Invalid interference condition")


class ActionNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.trunk = FrameModel().trunk
        self.potential = nn.Linear(FEATURES, 1)
        self.role = nn.Linear(FEATURES, 2)
        self.residual = nn.Sequential(nn.Linear(3*FEATURES, 48), nn.SiLU(), nn.Linear(48, 1))

    encode = FrameModel.encode

    def forward(self, images, i, j, *, pair):
        h = self.encode(images)
        q = self.potential(h).squeeze(-1).sigmoid()
        roles = self.role(h)
        score = roles[:, i, 0]+roles[:, j, 1]+.25*(q[:, i]+q[:, j])
        if pair:
            a, b = h[:, i], h[:, j]
            score = score+self.residual(torch.cat([a, b, (a-b).abs()], dim=-1)).squeeze(-1)
        return score, q


class ActionWriter(OnlineWriter):
    def __init__(self, method, nets, batch, device):
        if method not in ACTION_ARMS:
            raise ValueError("Unknown M4 writer")
        super().__init__("learned", {"joint": nets[method]}, batch, device)
        self.use_pair = method.endswith("_pair")

    def _rank(self, image, ticks):
        scores, _ = self.net(image, [0, 0, 1], [1, 2, 2], pair=self.use_pair)
        return scores


class ActionBundle:
    """No reader is bundled. Pair all methods with M2 49201 for action evaluation."""
    def __init__(self, nets, device="cpu"):
        self.device = torch.device(device)
        self.nets = {k: v.to(self.device).eval() for k, v in nets.items()}

    def new_writer(self, method="action_pair", batch=1):
        return ActionWriter(method, self.nets, batch, self.device)

    def batch_select(self, frames, elapsed_ms, method="action_pair"):
        frames, elapsed_ms = map(np.asarray, (frames, elapsed_ms))
        _check_batch(frames, elapsed_ms)
        writer = self.new_writer(method, len(frames))
        for t in range(frames.shape[1]):
            writer.push(frames[:, t], elapsed_ms[:, t])
        return writer.indices.cpu().numpy().copy()

    def select(self, frames, elapsed_ms, method="action_pair"):
        return self.batch_select(np.asarray(frames)[None], np.asarray(elapsed_ms)[None], method)[0]


def load_action_writer(path: Path | str, device="cpu"):
    states = torch.load(path, map_location="cpu", weights_only=True)
    if states.get("format") != ACTION_FORMAT or set(states["nets"]) != set(ACTION_ARMS):
        raise ValueError("Unknown M4 checkpoint")
    nets = {}
    for name, state in states["nets"].items():
        model = ActionNet()
        model.load_state_dict(state, strict=True)
        nets[name] = model
    return ActionBundle(nets, device)
