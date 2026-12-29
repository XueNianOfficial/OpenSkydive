"""M3 read-only ablations. No writer, simulator, labels or object geometry imports."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .memory import FrameModel, SHAPE, _check_batch, _tensor

READER_FORMAT = "openskydive.spatial-reader.v3"
READER_SEEDS = (59301, 59302, 59303)
READER_ARMS = ("flat", "flat_aug", "relative", "relative_aug")


class FlatReader(nn.Module):
    """The original per-frame direction reader, without the unused pair classifier."""
    def __init__(self):
        super().__init__()
        base = FrameModel()
        self.trunk, self.single, self.direction = base.trunk, base.single, base.direction

    encode = FrameModel.encode
    directions = FrameModel.directions

    def forward(self, images, current, *, direction_only=False):
        h = self.encode(images)
        d = self.directions(h, self.encode(current))
        return d if direction_only else (self.single(h).squeeze(-1), d)


class RelativeReader(nn.Module):
    """Attend to local image differences. The signed horizontal moment supplies left/right."""
    def __init__(self):
        super().__init__()
        self.trunk = FrameModel().trunk[:9]
        self.single = nn.Sequential(nn.Conv2d(32, 61, 1), nn.SiLU(), nn.Conv2d(61, 1, 1))
        self.attention = nn.Sequential(nn.Conv2d(96, 128, 1), nn.SiLU(),
                                       nn.Conv2d(128, 120, 1), nn.SiLU(), nn.Conv2d(120, 1, 1))
        self.sharpness = nn.Parameter(torch.tensor(6.0))
        self.register_buffer("x", torch.linspace(-0.9, 0.9, steps=10))

    def encode(self, images):
        x = images.reshape(-1, *SHAPE).float()/255
        return self.trunk(x).reshape(*images.shape[:-3], 32, 6, 10)

    def direction_from_map(self, scores):
        """One normalized spatial field, no left and right object slots."""
        mass = scores.flatten(1).softmax(dim=1).reshape(-1, 6, 10)
        moment = (mass*self.x).sum((1, 2))
        side = F.softplus(self.sharpness)*moment
        return torch.stack((-side, side), dim=-1)

    def forward(self, images, current, *, direction_only=False):
        b, t = images.shape[:2]
        h = self.encode(images)
        ref = self.encode(current)[:, None].expand_as(h)
        local = torch.cat((h, ref, (h-ref).abs()), dim=2).flatten(0, 1)
        scores = self.attention(local)
        direction = self.direction_from_map(scores).reshape(b, t, 2)
        if direction_only:
            return direction
        quality = self.single(h.flatten(0, 1)).flatten(1)
        pooled = torch.logsumexp(quality, dim=1)-math.log(quality.shape[1])
        return pooled.reshape(b, t), direction


def make_reader_net(arm):
    if arm not in READER_ARMS:
        raise ValueError("Unsupported reader arm")
    return RelativeReader() if arm.startswith("relative") else FlatReader()


class Reader:
    """Accept the same causal snapshot format as the M2 deployment API."""
    def __init__(self, net, device="cpu"):
        self.device = torch.device(device)
        self.net = net.to(self.device).eval()

    @torch.inference_mode()
    def batch_read(self, cache, times_ms, current):
        images, stamps, fork = map(np.asarray, (cache, times_ms, current))
        _check_batch(images, stamps)
        if images.shape[1] != 2 or np.any(stamps[:, 0] >= stamps[:, 1]):
            raise ValueError("Read exactly two chronologically ordered cached images")
        if fork.dtype != np.uint8 or fork.shape != (len(images), *SHAPE):
            raise ValueError("Expected a uint8 RGB fork image per stream")
        directions = self.net(_tensor(images, self.device), _tensor(fork, self.device),
                              direction_only=True)
        result = directions.cpu().numpy().copy()
        if not np.isfinite(result).all():
            raise FloatingPointError("Nonfinite direction logits")
        return result

    def read(self, cache, times_ms, current):
        return self.batch_read(np.asarray(cache)[None], np.asarray(times_ms)[None],
                               np.asarray(current)[None])[0]


def load_reader(path: Path | str, arm: str, device="cpu") -> Reader:
    checkpoint = torch.load(path, weights_only=True, map_location="cpu")
    if checkpoint.get("format") != READER_FORMAT or set(checkpoint["nets"]) != set(READER_ARMS):
        raise ValueError("Invalid M3 checkpoint")
    net = make_reader_net(arm)
    net.load_state_dict(checkpoint["nets"][arm], strict=True)
    return Reader(net, device)
