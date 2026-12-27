"""Offline candidate: partition only the width of one original Reader input.

The candidates use the full receptive field. Only the ineligible negative
control drops it. No previous grid, command or task label is available.
"""

from concurrent.futures import wait
from dataclasses import dataclass
from itertools import pairwise

import torch
from torch import nn

from ..paired.evidence import require
from ..relay import CLASSES, HEIGHT, WIDTH
from ..relay.model import Reader

STEP = 16
HALO = 3
COLUMNS = WIDTH // 2 // STEP
ROWS = HEIGHT // 2 // STEP
SPLITS = {1: (0, 30), 2: (0, 15, 30), 3: (0, 11, 19, 30), 4: (0, 9, 15, 21, 30)}


@dataclass(frozen=True)
class Stripe:
    first: int
    last: int
    left: int
    right: int

    def take(self, x):
        return x[:, :, self.left * STEP : self.right * STEP, :]

    def trim(self, grid):
        require(
            grid.shape == (1, CLASSES, ROWS, self.right - self.left)
            and grid.device.type == "cpu"
            and grid.dtype == torch.float32,
            "wrong stripe output",
        )
        return grid[:, :, :, self.first - self.left : self.last - self.left]


def pieces(n, *, omit_halo=False):
    require(type(n) is int and n in SPLITS, "unknown grid partition")
    require(
        type(omit_halo) is bool and (not omit_halo or n == 4),
        "invalid negative control",
    )
    cuts = SPLITS[n]
    halo = 0 if omit_halo else HALO
    return tuple(
        Stripe(a, b, max(0, a - halo), min(COLUMNS, b + halo))
        for a, b in pairwise(cuts)
    )


def geometry(reader):
    """Reject new spatial operators or a changed stride before using a halo."""
    require(
        type(reader) is Reader
        and type(reader.body) is nn.Sequential
        and len(reader.body) == 25,
        "expected original Reader",
    )
    stride, radius = 1, 0
    for i, layer in enumerate(reader.body):
        require(not layer.training, "training mode is not local")
        if i % 3 == 0:
            k = 1 if i == 24 else 3
            s = 2 if i in (0, 6, 12, 18) else 1
            require(
                type(layer) is nn.Conv2d
                and layer.kernel_size == (k, k)
                and layer.stride == (s, s)
                and layer.dilation == (1, 1)
                and layer.padding == (k // 2, k // 2)
                and layer.padding_mode == "zeros",
                "unexpected convolution",
            )
            radius += stride * (k // 2)
            stride *= s
        elif i % 3 == 1:
            require(
                type(layer) is nn.BatchNorm2d
                and layer.track_running_stats
                and layer.running_mean is not None
                and layer.running_var is not None,
                "non-local normalization",
            )
        else:
            require(type(layer) is nn.SiLU, "new spatial operator")
    require(stride == STEP and radius == 45 <= STEP * HALO, "inadequate halo")
    return stride, radius


def forward(x, n, worker, executor=None, *, omit_halo=False):
    """Caller computes the first stripe; drain every other worker even on error."""
    require(
        x.shape == (1, HEIGHT // 2, WIDTH // 2, 3)
        and x.dtype == torch.uint8
        and x.device.type == "cpu"
        and x.is_contiguous(),
        "expected one full, resized RGB input",
    )
    blocks = pieces(n, omit_halo=omit_halo)

    def one(block):
        with torch.inference_mode():
            grid, record = worker(block.take(x))
            return block.trim(grid), record

    jobs = []
    if executor is None:
        outputs = [one(block) for block in blocks]
    else:
        require(n > 1, "redundant worker pool")
        try:
            for block in blocks[1:]:
                jobs.append(executor.submit(one, block))
            outputs = [one(blocks[0]), *(future.result() for future in jobs)]
        finally:
            if jobs:
                wait(jobs)
    grids, records = zip(*outputs, strict=True)
    return (grids[0] if n == 1 else torch.cat(grids, dim=3)), list(records)
