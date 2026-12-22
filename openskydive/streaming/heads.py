import torch
from torch import nn
from torch.nn import functional as F

DEPTHS = (8, 16, 32)


def readout(h, end, tail):
    """Read the assistant prefix, user terminator and local instruction features."""
    b = torch.arange(h.size(0), device=h.device)
    window = end[:, None] - tail - torch.arange(1, 7, device=h.device)
    return torch.cat(
        (h[b, end], h[b, end - tail], h[b[:, None], window].float().mean(1)), dim=-1
    ).float()


class Probe(nn.Module):
    def __init__(self, dim=2560 * 3):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("scale", torch.ones(dim))
        self.classifier = nn.Linear(dim, 3)

    def norm(self, x):
        return F.normalize(x.unflatten(-1, (3, -1)), dim=-1).flatten(-2)

    def forward(self, x):
        return self.classifier(((self.norm(x) - self.mean) / self.scale).clamp(-5, 5))
