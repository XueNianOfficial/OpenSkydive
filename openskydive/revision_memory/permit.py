"""A veto on release in the synthetic editor. No access to the simulator or its labels."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .control import ESC, UP, WAIT

FORMAT = "openskydive.permit.v1"
SEEDS = (89601, 89602, 89603)
MODELS = ("rgb", "locked", "pair")
ARMS = ("none", "tick7", "sensor", "pixel", "green", "transition", *MODELS)


class PixelNet(nn.Module):
    """Same small scorer at each pixel. No spatial coordinates, padding or position bias."""

    def __init__(self, arm):
        super().__init__()
        if arm not in MODELS:
            raise ValueError("Unknown learned arm")
        self.arm = arm
        self.net = nn.Sequential(nn.Linear(6 if arm == "pair" else 3, 8), nn.ReLU(), nn.Linear(8, 1))

    def forward(self, rgb, reference=None):
        image = torch.cat((rgb, reference), dim=1) if self.arm == "pair" else rgb
        pixels = image.flatten(2).transpose(1, 2).contiguous().float().div_(255.)
        top = self.net(pixels).squeeze(-1).amax(1)
        return -top if self.arm == "locked" else top


def _images(x, n=None):
    a = np.asarray(x)
    if (a.ndim != 4 or a.shape[1:] != (3, 48, 80) or not len(a) or a.dtype != np.uint8
            or (n is not None and len(a) != n)):
        raise ValueError("Expected RGB uint8 [B,3,48,80]")
    return a


def _tensor(x):
    return torch.from_numpy(x if x.flags.writeable and x.flags.c_contiguous else x.copy())


class Gate:
    def __init__(self, arm, models=()):
        if arm not in ARMS or len(models) != (len(SEEDS) if arm in MODELS else 0):
            raise ValueError("Invalid permit configuration")
        self.arm, self.models = arm, tuple(models)

    @torch.inference_mode()
    def members(self, rgb, reference=None):
        if not self.models:
            raise ValueError("No learned members for a rule")
        x = _tensor(_images(rgb))
        ref = _tensor(_images(reference, len(x))) if self.arm == "pair" else None
        return torch.stack([model(x, ref).sigmoid() for model in self.models]).numpy()

    def probability(self, rgb, reference, ticks, sensor):
        frame = _images(rgb)
        n = len(frame)
        if self.arm in MODELS:
            return self.members(frame, reference).mean(0)
        if self.arm == "none":
            return np.ones(n, np.float32)
        if self.arm == "tick7":
            now = np.asarray(ticks)
            if now.shape not in ((), (n,)) or now.dtype.kind not in "iu" or (now < 0).any():
                raise ValueError("Expected nonnegative tick numbers")
            return (np.broadcast_to(now, (n,)) >= 7).astype(np.float32)
        if self.arm == "sensor":
            state = np.asarray(sensor)
            if state.shape != (n,) or not np.isfinite(state).all():
                raise ValueError("Expected finite permit logits [B]")
            return (state >= 0).astype(np.float32)
        if self.arm == "pixel":
            return ((frame[:, 0, 4, 40] < 90) & (frame[:, 1, 4, 40] > 200)).astype(np.float32)
        red, green, blue = frame.transpose(1, 0, 2, 3).astype(np.int16)
        allow = green - np.maximum(red, blue) > 60
        if self.arm == "transition":
            r0, g0, b0 = _images(reference, n).transpose(1, 0, 2, 3).astype(np.int16)
            allow &= (r0 - g0 > 20) & (g0 - b0 > 35)
        return allow.any((1, 2)).astype(np.float32)

    def __call__(self, rgb, reference, ticks, sensor):
        scores = self.probability(rgb, reference, ticks, sensor)
        if not np.isfinite(scores).all():
            raise ValueError("Invalid permit probability")
        return scores >= .5

    def filter(self, actions, rgb, reference, ticks, sensor):
        """Return the issued actions. Callers feed this result back on the next tick."""
        out = np.array(actions, copy=True)
        if (out.shape != (len(rgb),) or out.dtype.kind not in "iu"
                or (out < WAIT).any() or (out > ESC).any()):
            raise ValueError("Expected a legal action vector")
        out[(out == UP) & ~self(rgb, reference, ticks, sensor)] = WAIT
        return out


def load_permit(folder, arm):
    """For rules use folder=None. Loading the learned arms checks the three immutable files."""
    if arm not in MODELS:
        return Gate(arm)
    folder = Path(folder)
    report = json.loads((folder / "trained.json").read_text(encoding="utf-8"))
    if report["format"] != FORMAT or report["seeds"] != list(SEEDS):
        raise ValueError("Unexpected permit report")
    models = []
    for seed in SEEDS:
        path = folder / f"{seed}.pt"
        if hashlib.sha256(path.read_bytes()).hexdigest() != report["weights"][path.name]:
            raise ValueError("Permit file checksum mismatch")
        data = torch.load(path, weights_only=True, map_location="cpu")
        if data["format"] != FORMAT or data["seed"] != seed or data["lock"] != report["lock"]:
            raise ValueError("Incompatible permit weights")
        net = PixelNet(arm)
        net.load_state_dict(data["nets"][arm], strict=True)
        models.append(net.eval())
    return Gate(arm, models)
