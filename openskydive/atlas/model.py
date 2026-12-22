"""Language-to-patch attention and soft updates of visual associative memory."""

import torch
from torch import nn
from torch.nn import functional as F

from . import OUT

D = 96


class Pointer(nn.Module):
    def __init__(self, names):
        super().__init__()
        self.register_buffer("names", names)
        self.language = nn.Linear(names.shape[1], D, bias=False)
        self.arrow = nn.Parameter(torch.randn(1, D))
        self.teacher = nn.Sequential(
            nn.LayerNorm(2560), nn.Linear(2560, 192), nn.GELU(), nn.Linear(192, D)
        )
        layers = []
        c = 3
        for d in (24, 32, 48, 80, 96):
            layers.extend(
                [nn.Conv2d(c, d, 3, 2, 1, bias=False), nn.BatchNorm2d(d), nn.SiLU()]
            )
            if d in (32, 48, 80, 96):
                layers.extend(
                    [
                        nn.Conv2d(d, d, 3, padding=1, bias=False),
                        nn.BatchNorm2d(d),
                        nn.SiLU(),
                    ]
                )
            c = d
        layers.append(nn.Conv2d(D, D, 1))
        self.student = nn.Sequential(*layers)

    def queries(self):
        centered = self.names - self.names.mean(0)
        words = self.language(F.layer_norm(centered, (centered.size(1),)))
        return F.normalize(torch.cat([words, self.arrow]), dim=-1)

    def frozen_tokens(self, z):
        return F.normalize(self.teacher(z.float()).flatten(1, 2), dim=-1)

    def tokens(self, rgb):
        v = self.student(rgb.permute(0, 3, 1, 2).float() / 127.5 - 1)
        return F.normalize(v.flatten(2).transpose(1, 2), dim=-1)

    @staticmethod
    def scores(queries, keys):
        return 28 * (queries @ keys.transpose(-1, -2))

    @classmethod
    def load(cls, device="cuda"):
        data = torch.load(OUT / "pointer.pt", map_location="cpu", weights_only=True)
        m = cls(data["names"])
        m.load_state_dict(data)
        return m.to(device).eval()


class Update(nn.Module):
    def __init__(self, mean):
        super().__init__()
        self.register_buffer("mean", mean)
        self.readout = nn.Linear(mean.numel(), 1)

    def forward(self, x):
        return self.readout(F.normalize(x - self.mean, dim=-1)).squeeze(-1)

    @classmethod
    def load(cls):
        data = torch.load(OUT / "update.pt", weights_only=True, map_location="cpu")
        m = cls(data["mean"])
        m.load_state_dict(data)
        return m.eval()


class Archive:
    def __init__(self, mode="learned"):
        self.items = {}
        self.mode = mode

    def write(self, key, value, gate):
        if self.mode == "always":
            gate = 1.0
        if self.mode == "first":
            gate = float(key not in self.items)
        old, weight = self.items.get(key, (torch.zeros_like(value), 0.0))
        # Evidence is accumulated continuously; a mention need not erase the past.
        self.items[key] = (torch.lerp(old, value, gate), (1 - gate) * weight + gate)

    def read(self, key):
        if key not in self.items or self.items[key][1] < 0.5:
            raise LookupError(key)
        return F.normalize(self.items[key][0], dim=0)
