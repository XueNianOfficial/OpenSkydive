"""A joint writer and reader for event durations that can change at any time."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import torch
from torch import nn

from .memory import FrameModel, Memory, OnlineWriter, SHAPE, FEATURES, _tensor
from .scenario import visible_token

MIXED_FORMAT = "openskydive.shared-memory.v2"
MIXED_SEEDS = (49201, 49202, 49203)
MIXED_METHODS = ("learned", "additive", "gap", "time", "diff", "tag",
                 "change", "pixel", "recent", "full")


class SharedNet(nn.Module):
    """One trunk, per-frame quality, a spatial fingerprint, and a direction readout."""
    def __init__(self):
        super().__init__()
        encoder = FrameModel()
        self.trunk, self.single, self.direction = encoder.trunk, encoder.single, encoder.direction
        self.fingerprint = nn.Conv2d(16, 2, 1)

    encode = FrameModel.encode
    directions = FrameModel.directions

    def describe(self, images):
        raw = images.reshape(-1, *SHAPE).float()/255
        local = self.trunk[:3](raw)
        h = self.trunk[3:](local)
        code = self.fingerprint(local).flatten(1)
        return h.reshape(*images.shape[:-3], FEATURES), code.reshape(*images.shape[:-3], -1)

    @staticmethod
    def complement(code):
        # Squared Euclidean distance between learned local feature maps, without
        # materialising every [batch, T, T, spatial] pair during training.
        dot = torch.bmm(code, code.transpose(1, 2))
        norm = dot.diagonal(dim1=1, dim2=2)
        distance = (norm[:, :, None] + norm[:, None, :] - 2*dot).clamp_min(0)
        return 5 * (torch.log1p(distance) - np.log(2.0))


class SharedWriter(OnlineWriter):
    """Same 23,088-byte persistent tensor state per stream as the primary experiment."""
    def __init__(self, method, net, batch, device):
        if method not in MIXED_METHODS[:6]:
            raise ValueError("Unknown model score")
        super().__init__("learned", {"joint": net}, batch, device)
        self.score_method = method

    @torch.inference_mode()
    def push(self, frame, time_ms):
        # The physical-time comparator needs the incoming timestamp during rank only.
        if self.score_method != "time" or self.step_count < 2:
            return super().push(frame, time_ms)
        self._now = _tensor(np.asarray(time_ms, dtype=np.int64), self.device) - self.clock[:, 0]
        try:
            super().push(frame, time_ms)
        finally:
            del self._now

    def _rank(self, image, ticks):
        i, j = [0, 0, 1], [1, 2, 2]
        method = self.score_method
        if method == "learned":
            h, code = self.net.describe(image)
            different = self.net.complement(code)[:, i, j].sigmoid()
        else:
            h = self.net.encode(image)
            if method == "gap":
                different = (ticks[:, j] - ticks[:, i] >= 2).float()
            elif method == "time":
                all_ms = torch.cat((self.stamps, self._now[:, None]), 1)
                different = (all_ms[:, j] - all_ms[:, i] >= 80).float()
            elif method == "diff":
                different = (image[:, i].float()-image[:, j].float()).abs().mean((2, 3, 4)).clamp(max=1)
            elif method == "tag":
                values = []
                for frames in image.cpu().numpy():
                    tokens = [visible_token(x) for x in frames]
                    values.append([int(tokens[a] is not None and tokens[b] is not None
                                       and tokens[a][1] != tokens[b][1]) for a, b in zip(i, j)])
                different = torch.tensor(values, dtype=torch.float32, device=self.device)
            elif method != "additive":
                raise ValueError("Unknown complementary score")
        q = self.net.single(h).squeeze(-1).sigmoid()
        score = q[:, i]+q[:, j]
        if method == "additive":
            return score
        eligible = (q[:, i] > 0.5) & (q[:, j] > 0.5)
        return score - 0.75 * eligible * (1-different)


class SharedMemory(Memory):
    def __init__(self, net, device, ablation):
        # Memory.batch_read looks up the common reader under this key.
        super().__init__({"direct": net}, device)
        self.ablation = ablation

    def new_writer(self, method="learned", batch=1):
        if method in ("change", "pixel", "recent"):
            return super().new_writer(method, batch)
        if self.ablation and method == "learned":
            raise ValueError("The no-pair model requires method='additive'")
        return SharedWriter(method, self.nets["direct"], batch, self.device)


def load_shared(path: str | Path, device="cpu", *, ablation=False):
    checkpoint = torch.load(path, weights_only=True, map_location="cpu")
    if checkpoint.get("format") != MIXED_FORMAT:
        raise ValueError("Unsupported shared memory")
    net = SharedNet()
    net.load_state_dict(checkpoint["nets"]["no_pair" if ablation else "joint"], strict=True)
    return SharedMemory(net, device, ablation)
