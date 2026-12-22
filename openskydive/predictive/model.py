"""Learn a screen transition from action and visual features, without graph access."""

import torch
from torch import nn
from torch.nn import functional as F

from ..pixels.net import ROOT

OUT = ROOT / "artifacts" / "predictive"
STAY = 4


def texture(tiles):
    """Brightness-independent grayscale thumbnails for visual correspondence."""
    x = tiles[:, 2::4, 2::4].float().mean(-1).flatten(1)
    return (x - x.mean(1, keepdim=True)) / 64


def features(tiles, role, ports):
    # Background tiles have no meaningful connections.
    return torch.cat((role, ports * (1 - role[:, 0:1]), texture(tiles)), 1)


class Transition(nn.Module):
    def __init__(self):
        super().__init__()
        # Each candidate action predicts a distribution over source patches
        # or an unknown region for every target patch.
        self.transport = nn.Sequential(
            nn.Linear(5, 48), nn.GELU(), nn.Linear(48, 25 * 26)
        )
        self.cargo = nn.Sequential(nn.Linear(15, 48), nn.GELU(), nn.Linear(48, 5))

    def forward(self, visual, inventory, action):
        control = F.one_hot(action, 5).float()
        logits = self.transport(control).reshape(-1, 25, 26)
        moved = logits[:, :, :25].softmax(-1) @ visual
        state = self.cargo(torch.cat((visual[:, 12, :5], inventory, control), -1))
        unseen = logits[:, :, 25] - torch.logsumexp(logits[:, :, :25], -1)
        return moved, state, unseen


def load_transition():
    from safetensors.torch import load_file

    model = Transition().eval()
    model.load_state_dict(load_file(OUT / "transition.safetensors"))
    return model
