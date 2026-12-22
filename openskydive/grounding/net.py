"""Fully convolutional click-location model. No absolute position features."""

from itertools import permutations

import torch
from torch import nn
from torch.nn import functional as F

from . import OUT, ROLES

STEP = 4


class Grounder(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        channels = 48
        for width, dilation in [
            (48, 1),
            (48, 1),
            (64, 1),
            (64, 2),
            (64, 2),
            (64, 3),
            (64, 2),
            (48, 1),
        ]:
            layers.extend(
                [
                    nn.Conv2d(
                        channels,
                        width,
                        3,
                        padding=dilation,
                        dilation=dilation,
                        bias=False,
                    ),
                    nn.BatchNorm2d(width),
                    nn.SiLU(),
                ]
            )
            channels = width
        self.head = nn.Sequential(*layers, nn.Conv2d(channels, len(ROLES), 1))

    def forward(self, images):
        z = F.pixel_unshuffle(images.permute(0, 3, 1, 2), STEP)
        z = z.contiguous(memory_format=torch.channels_last)
        return self.head(z.float() / 127.5 - 1).float()

    @classmethod
    def load(cls, device="cuda"):
        net = cls()
        net.load_state_dict(
            torch.load(OUT / "pointer.pt", map_location="cpu", weights_only=True)
        )
        return net.eval().to(device=device, memory_format=torch.channels_last)


def heatmaps(model, images, panel):
    scores = model(images)
    if panel == "desk":
        first = ROLES.index("site0")
        for maps in scores:
            maps[first : first + 4] = assign_stations(maps[first : first + 4])
    return scores


def assign_stations(scores):
    """The four station labels must identify four distinct buttons."""
    height, width = scores.shape[1:]
    peak = scores.amax(0)
    keep = F.max_pool2d(peak[None], 25, 1, 12)[0] == peak
    candidates = peak.masked_fill(~keep, -torch.inf).flatten().topk(4).indices
    cy, cx = candidates // width, candidates % width
    ys = torch.arange(height, device=scores.device)
    xs = torch.arange(width, device=scores.device)
    vicinity = ((ys[None, :, None] - cy[:, None, None]).abs() <= 6) & (
        (xs[None, None, :] - cx[:, None, None]).abs() <= 6
    )
    totals = scores[:, None].masked_fill(~vicinity[None], -torch.inf).amax((2, 3))
    options = torch.tensor(list(permutations(range(4))), device=scores.device)
    best = totals[torch.arange(4, device=scores.device), options].sum(1).argmax()
    return scores.masked_fill(~vicinity[options[best]], -torch.inf)


def predict(maps, role, y_hint=None):
    plane = maps[ROLES.index(role)]
    if y_hint is not None:
        ys = torch.arange(plane.shape[0], device=plane.device) * STEP + STEP // 2
        plane = plane.masked_fill((ys - y_hint).abs()[:, None] > 24, -torch.inf)
    val, idx = plane.flatten().max(0)
    y, x = divmod(int(idx), plane.shape[1])
    return (x * STEP + STEP // 2, y * STEP + STEP // 2, round(float(val), 3))
