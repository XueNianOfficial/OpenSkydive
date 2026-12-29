"""Change the channel widths only. Keep the exact V1 forward, history and cache semantics."""

from __future__ import annotations

import hashlib

from torch import nn

from openskydive.desktop_policy.model import Policy, Pyramid, Text, Memory, Heads
from .protocol import WIDTHS, PARAMETERS, require


class ScalePolicy(Policy):
    def __init__(self, size):
        nn.Module.__init__(self)
        require(size in WIDTHS, "unknown scale")
        self.size = size
        width, neck, dim, blocks = WIDTHS[size]
        self.visual = Pyramid(width, neck, blocks)
        self.language = Text(dim)
        self.memory = Memory(neck, dim)
        self.heads = Heads(neck, dim)
        require(sum(p.numel() for p in self.parameters()) == PARAMETERS[size], "parameter count drift")


def inventory(net):
    total = sum(p.numel() for p in net.parameters())
    trainable = sum(p.numel() for p in net.parameters() if p.requires_grad)
    fixed = net.language.embedding.embedding_dim + net.memory.action.embedding_dim
    require(total == trainable, "unexpected frozen branch")
    return dict(total=total, requires_grad=trainable, structural_padding=fixed,
                excluding_padding=trainable - fixed,
                modules={name: sum(p.numel() for p in layer.parameters())
                         for name, layer in net.named_children()})


def initial_digest(net):
    """Run on the initialized CPU model, before memory format or device conversion."""
    sha = hashlib.sha256()
    for name, value in net.state_dict().items():
        sha.update(f"{name}|{value.dtype}|{tuple(value.shape)}|".encode("ascii"))
        sha.update(memoryview(value.detach().contiguous().numpy()))
    return sha.hexdigest()
