"""Screen-wide spatial query attention with coarse attention and native-pixel refinement."""

import torch
from torch import nn
from torch.nn import functional as F

NAMES = (
    "mail",
    "stock",
    "desk",
    "files",
    "facts",
    "table",
    "ticket",
    "pending",
    "update",
    "retry",
    "done",
    "review",
    "transfer",
    "split",
    "recall",
    "dock",
)
SIZE = 32


def gray(a):
    return a[..., 0].float() * 0.65 + a[..., 1].float() * 0.35


class Retina(nn.Module):
    def __init__(self, examples):
        super().__init__()
        self.register_buffer("examples", examples)
        refs = gray(examples) / 255
        self.register_buffer("ref", refs.flatten(1))
        coarse = F.avg_pool2d(refs[:, None], 2)
        self.register_buffer(
            "filters", torch.cat([2 * coarse, -torch.ones_like(coarse)], 1) / 256
        )
        self.register_buffer("bias", -coarse.square().mean((1, 2, 3)))
        self.register_buffer("energy", refs.var((1, 2)).clamp_min(0.008))

        def grid(lo, hi):
            return torch.cartesian_prod(torch.arange(lo, hi), torch.arange(lo, hi))

        self.register_buffer("area", grid(-16, 16))
        self.register_buffer("shift", grid(-1, 2))

    def forward(self, rgb):
        # Match keys everywhere, including translated windows. No positional channels.
        g = gray(rgb) / 255
        h, w = g.shape[-2:]
        small = F.avg_pool2d(g[:, None], 2)
        heat = F.conv2d(torch.cat([small, small.square()], 1), self.filters, self.bias)
        heat = heat / self.energy[None, :, None, None]
        peaks, xs = heat.max(-1)
        ys = peaks.topk(8).indices
        base = torch.stack([ys, xs.gather(-1, ys)], -1) * 2 + 16
        candidates = (base[..., None, :] + self.shift).flatten(2, 3)
        pixels = candidates[..., None, :] + self.area
        offsets = (pixels[..., 0] * w + pixels[..., 1]).clamp(0, h * w - 1)
        patches = g.flatten(1).gather(1, offsets.flatten(1)).view(offsets.shape)
        scores = (
            -(patches - self.ref[None, :, None]).square().mean(-1)
            / self.energy[None, :, None]
        )
        best, sub = scores.max(-1)
        centers = candidates.gather(
            2, sub[..., None, None].expand(-1, -1, 1, 2)
        ).squeeze(2)
        # Attention-weighted features across local key hypotheses.
        attn = (scores * 18).softmax(-1)
        pooled = (attn[..., None] * patches).sum(-2)
        tokens = F.avg_pool2d(pooled.view(-1, 1, 32, 32), 8).reshape(
            len(g), len(NAMES), 16
        )
        p = torch.exp(best.clamp_max(0) * 4)
        features = torch.cat([p[..., None], tokens * p[..., None]], -1)
        return features, centers.flip(-1), p
