"""M5 reuses the M2 causal writer with either its trained direction path or a frozen M3 reader."""
from __future__ import annotations

from pathlib import Path

import torch

from .memory_reader import READER_FORMAT, READER_SEEDS, Reader, FlatReader
from .memory_shared import SharedMemory, SharedNet

ROBUST_FORMAT = "openskydive.robust-memory.v5"
ROBUST_SEEDS = (79501, 79502, 79503)
ROBUST_ARMS = ("clean", "writer_aug", "full_aug")


class RobustMemory(SharedMemory):
    def __init__(self, writer, device, reader):
        super().__init__(writer, device, ablation=False)
        self.fixed_reader = reader

    def batch_read(self, cache, times_ms, current):
        if self.fixed_reader is None:
            return super().batch_read(cache, times_ms, current)
        return self.fixed_reader.batch_read(cache, times_ms, current)


def load_robust(path: Path | str, arm: str, device="cpu", *, fixed_reader=None):
    if arm not in ROBUST_ARMS:
        raise ValueError("Unknown M5 arm")
    if arm == "writer_aug" and fixed_reader is None:
        raise ValueError("writer_aug was trained without direction labels. Supply the paired M3 reader.")
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data.get("format") != ROBUST_FORMAT or set(data["nets"]) != set(ROBUST_ARMS):
        raise ValueError("Unknown M5 checkpoint format")
    k = ROBUST_SEEDS.index(data["seed"])
    model = SharedNet()
    model.load_state_dict(data["nets"][arm], strict=True)
    reader = None
    if fixed_reader is not None:
        old = torch.load(fixed_reader, map_location="cpu", weights_only=True)
        if old.get("format") != READER_FORMAT or old.get("seed") != READER_SEEDS[k]:
            raise ValueError("Pair M3 and M5 by initialization order")
        net = FlatReader()
        net.load_state_dict(old["nets"]["flat_aug"], strict=True)
        reader = Reader(net, device)
    return RobustMemory(model, device, reader)
