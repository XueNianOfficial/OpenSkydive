"""Compile a resume command into a policy over all four-bit visual masks."""

import numpy as np
import torch

from . import resume_model as rm


@torch.inference_mode()
def tables(net: rm.ResumePolicy, data: np.ndarray, memory: str) -> np.ndarray:
    """Return [episode, arrival, mask] action IDs, zero outside resume events.

    Slow bindings follow ResumeStream. The stack ablation uses the same
    parameters but discards suspended states. Each resume branches into 16
    independent one-step fast GRUs from zero. Bit zero is the first button.
    No picture is consumed here. The caller must wait for both compilation
    and eligible visual evidence before selecting a table entry.
    """
    if memory not in ("stack", "flat"):
        raise ValueError("unknown memory mode")
    if data.ndim != 3 or data.shape[2] != 12:
        raise ValueError("expected [episodes, arrivals, 12]")

    zero = net.project.weight.new_zeros(1, 1, net.slow.hidden_size)
    masks = zero.new_tensor(
        [[(mask >> bit) & 1 for bit in range(4)] for mask in range(16)]
    ).unsqueeze(1)
    result = np.zeros((*data.shape[:2], 16), dtype=np.uint8)
    for i, row in enumerate(data):
        parents = [] if memory == "stack" else None
        current = None
        for j, pulse in enumerate(row[:, 8:].tolist()):
            kind = rm._kind(pulse)
            if kind == rm.IDLE:
                continue
            fresh = None
            if kind in (rm.BIND, rm.INTERRUPT, rm.REVISE):
                binding = zero.new_tensor(row[j, 4:].tolist()).view(1, 1, 8)
                fresh, _ = net.slow(binding)
            current = rm._transition(kind, current, fresh, parents)
            if kind == rm.RESUME:
                active = net.project(zero if current is None else current)
                inputs = torch.cat((masks, active.expand(16, -1, -1)), dim=-1)
                h, _ = net.fast(inputs)
                result[i, j] = net.head(h[:, 0]).argmax(-1).cpu().numpy()
    return result
