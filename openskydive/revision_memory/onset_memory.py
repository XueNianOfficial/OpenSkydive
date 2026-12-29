"""Two-frame causal writer. Keep an estimated onset in place of each private frame index."""
from __future__ import annotations

import numpy as np
import torch

from .memory import SHAPE, _tensor


def _rank_and_inherit(net, images, onset):
    """One existing M5 forward. Propagate only direct matches from an earlier candidate."""
    i, j = [0, 0, 1], [1, 2, 2]
    h, code = net.describe(images)
    different = net.complement(code)[:, i, j].sigmoid()
    q = net.single(h).squeeze(-1).sigmoid()
    score = q[:, i] + q[:, j]
    eligible = (q[:, i] > 0.5) & (q[:, j] > 0.5)
    best = (score - 0.75 * eligible * (1-different)).argmax(1)
    col = torch.stack(((best == 2).long(), 1+(best != 0).long()), 1)
    same = eligible & (different < 0.5)
    a, b, c = onset.unbind(1)
    # Use the unmodified b here. A matched B and B matched C does not imply A matched C.
    prior_b = torch.where(same[:, 0], torch.minimum(a, b), b)
    from_a = torch.where(same[:, 1], a, c)
    from_b = torch.where(same[:, 2], b, c)
    prior_c = torch.minimum(c, torch.minimum(from_a, from_b))
    return col, torch.stack((a, prior_b, prior_c), 1)


class OnsetWriter:
    def __init__(self, net, batch, device):
        if not isinstance(batch, int) or batch < 1:
            raise ValueError("Expected a positive batch size")
        self.device = torch.device(device)
        self.net = net
        self.images = torch.zeros((batch, 2, *SHAPE), dtype=torch.uint8, device=device)
        self.stamps = torch.full((batch, 2), -1, dtype=torch.long, device=device)
        self.onsets = torch.full_like(self.stamps, -1)
        self.clock = torch.zeros_like(self.stamps)
        self.step_count = 0

    def state_bytes(self):
        """Batch total, using the same accounting convention as the baseline."""
        return sum(x.numel()*x.element_size() for x in (self.images, self.stamps, self.onsets, self.clock))

    @torch.inference_mode()
    def reset(self):
        self.images.zero_()
        self.stamps.fill_(-1)
        self.onsets.fill_(-1)
        self.clock.zero_()
        self.step_count = 0

    @torch.inference_mode()
    def push(self, frame, time_ms):
        frame, time_ms = np.asarray(frame), np.asarray(time_ms)
        batch = self.images.size(0)
        if frame.shape != (batch, *SHAPE) or frame.dtype != np.uint8:
            raise ValueError("Expected RGB uint8 [B,3,48,80]")
        if time_ms.shape != (batch,) or time_ms.dtype.kind not in "iu":
            raise ValueError("Expected integer milliseconds [B]")
        t = self.step_count
        incoming = _tensor(frame, self.device)
        absolute = _tensor(time_ms.astype(np.int64, copy=False), self.device)
        if t == 0:
            self.clock[:, 0] = absolute
        elapsed = absolute - self.clock[:, 0]
        if t and bool((elapsed <= self.clock[:, 1]).any()):
            raise ValueError("Display timestamps must increase")
        if t < 2:
            self.images[:, t].copy_(incoming)
            self.stamps[:, t] = elapsed
            self.onsets[:, t] = elapsed
        else:
            images = torch.cat((self.images, incoming[:, None]), 1)
            stamps = torch.cat((self.stamps, elapsed[:, None]), 1)
            onset = torch.cat((self.onsets, elapsed[:, None]), 1)
            col, propagated = _rank_and_inherit(self.net, images, onset)
            row = torch.arange(batch, device=self.device)[:, None]
            self.images.copy_(images[row, col])
            self.stamps.copy_(stamps[row, col])
            self.onsets.copy_(propagated[row, col])
        self.clock[:, 1] = elapsed
        self.step_count += 1

    def snapshot(self):
        if self.step_count < 2:
            raise ValueError("Two inputs are required for a snapshot")
        return tuple(x.detach().cpu().numpy().copy() for x in (self.images, self.stamps, self.onsets))


class OnsetMemory:
    """Wrap an existing learned M5 model. The caller still reads directions on original image stamps."""
    def __init__(self, memory):
        self.memory = memory

    def new_writer(self, method="learned", batch=1):
        if method != "learned":
            raise ValueError("Onset propagation requires the learned M5 pair score")
        return OnsetWriter(self.memory.nets["direct"], batch, self.memory.device)

    def read(self, cache, times_ms, current):
        return self.memory.read(cache, times_ms, current)

    def batch_read(self, cache, times_ms, current):
        return self.memory.batch_read(cache, times_ms, current)
