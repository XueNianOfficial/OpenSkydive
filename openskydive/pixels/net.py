"""Learned RGB patch perception and subgoal selection. No simulator imports."""

from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts" / "pixels"


class PixelModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 20, 5, stride=3, padding=2),
            nn.ReLU(),
            nn.Conv2d(20, 32, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(32 * 8 * 8, 96),
            nn.ReLU(),
        )
        self.labels = nn.Linear(96, 14)
        # Select a destination, interact, or stop from command, place and inventory.
        self.task = nn.Sequential(nn.Linear(12, 48), nn.ReLU(), nn.Linear(48, 5))

    def perceive(self, tiles):
        h = self.encoder(tiles.float().permute(0, 3, 1, 2) / 127.5 - 1)
        return self.labels(h).split((5, 5, 4), -1)

    def subgoal(self, desired, location, cargo):
        x = torch.cat(
            [F.one_hot(desired, 2), F.one_hot(location, 5), F.one_hot(cargo, 5)], -1
        )
        return self.task(x.float())
