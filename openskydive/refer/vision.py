"""Two remembered thumbnails and a learned empty choice. RGB-only actor.

This module never imports a generator, a scene type, or a target oracle. Candidate
patches come from dense search over the current screen. OpenCV is used for
numeric image processing only.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


FORMAT = "refer.vision.v1"
METHODS = ("learned", "ncc", "static", "no_history", "no_overlay", "no_reject")
SHAPE = (224, 384, 3)
K = 5


@dataclass(frozen=True)
class Memory:
    method: str
    patches: np.ndarray | None
    centers: np.ndarray | None
    circle: np.int8 | None

    @property
    def payload_bytes(self):
        return sum(int(a.nbytes) for a in (self.patches, self.centers, self.circle) if a is not None)


@dataclass(frozen=True)
class Prediction:
    xy: tuple[int, int] | None
    confidence: float
    margin: float = 0.


def _rgb(x):
    if not isinstance(x, np.ndarray) or x.shape != SHAPE or x.dtype != np.uint8:
        raise ValueError("Expected uint8 RGB [224,384,3]")
    return x


def _proposals(boxes):
    x = np.asarray(boxes)
    if (x.shape != (2, 4) or x.dtype.kind not in "iu" or (x[:, :2] < 8).any()
            or (x > np.array([344, 184, 376, 216])).any()
            or (x[:, 2:] < x[:, :2]).any() or (x[:, 2:]-x[:, :2] != 32).any()):
        raise ValueError("Two past 32x32 boxes with an 8px marker margin are required")
    return (x[:, :2] + 16).astype(np.int16)


def _crop(image, centers, radius):
    out = np.stack([image[y-radius:y+radius, x-radius:x+radius] for x, y in centers])
    out.setflags(write=False)
    return out


def bind_inputs(before, overlay, proposals, flat):
    """When flat=True the networks and retained patches see only the composite."""
    centers = _proposals(proposals)
    before = _rgb(before)
    ink = None
    if overlay is not None:
        if overlay.shape != (*SHAPE[:2], 4) or overlay.dtype != np.uint8:
            raise ValueError("Expected straight-alpha uint8 RGBA [224,384,4]")
        if flat:
            layer = overlay.astype(np.uint16)
            a = layer[..., 3:]
            before = ((before.astype(np.uint16)*(255-a)+layer[..., :3]*a+127)//255).astype(np.uint8)
        ink = _crop(before if flat else overlay[..., 3:], centers, 24)
    return centers, _crop(before, centers, 16), ink


def _chw(raw):
    return torch.from_numpy(np.ascontiguousarray(raw) if raw.flags.writeable else raw.copy()).movedim(-1, -3)


class Marker(nn.Module):
    """Joint circle choice from two past marker crops, without proposal coordinates."""
    def __init__(self, channels):
        super().__init__()
        self.net = nn.Sequential(nn.AvgPool2d(4), nn.Flatten(), nn.Linear(144*channels, 24),
                                 nn.Tanh(), nn.Linear(24, 1))

    def forward(self, crops):
        # The same scoring function is used for either proposal.
        b = len(crops)
        return self.net(crops.float().flatten(0, 1)/255.).reshape(b, 2)


class Retriever(nn.Module):
    """Shared descriptor, pair score, and a learned empty alternative."""
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 12, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(12, 20, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(20, 24, 3, stride=2, padding=1), nn.SiLU(),
            nn.Flatten(), nn.Linear(24*4*4, 48),
        )
        self.pair = nn.Sequential(nn.Linear(100, 48), nn.SiLU(), nn.Linear(48, 1))
        self.empty = nn.Sequential(nn.Linear(5, 12), nn.SiLU(), nn.Linear(12, 1))

    def forward(self, images, correlation):
        # images is [batch, 1+K, RGB, 32, 32]. Use no absolute position channels.
        x = images.flatten(0, 1).float()/255.
        mean = x.mean((-2, -1), keepdim=True)
        x = (x-mean) / (x.var((-2, -1), unbiased=False, keepdim=True)+.0025).sqrt()
        z = F.normalize(self.encoder(x), dim=1).reshape(len(images), K+1, -1)
        q, k = z[:, :1], z[:, 1:]
        pair = torch.cat(((q-k).abs(), q*k, correlation), dim=-1)
        scores = self.pair(pair).squeeze(-1)
        first, second = scores.topk(2).values.unbind(-1)
        best, runner = correlation.amax(-1).topk(2).values.unbind(-1)
        rejection = self.empty(torch.stack((first, second, first-second, best, best-runner), -1))
        return torch.cat((scores, rejection), -1)


class VisionNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.alpha = Marker(1)
        self.flat = Marker(3)
        self.search = Retriever()


def _peaks(heat, count=K):
    work = heat.copy()
    points = []
    for _ in range(count):
        _, _, _, (x, y) = cv2.minMaxLoc(work)
        points.append((x, y))
        work[max(0, y-24):y+25, max(0, x-24):x+25] = -np.inf
    return np.asarray(points, np.int32)


def candidates(patch, now):
    """Return top distinct centers from four dense normalized-correlation maps.

    Zero-variance templates do not supply usable evidence. OpenCV would otherwise
    report a perfect match at every location for a constant query.
    """
    gray = cv2.cvtColor(now, cv2.COLOR_RGB2GRAY)
    zoomed = cv2.resize(patch[2:-2, 2:-2], (32, 32), interpolation=cv2.INTER_CUBIC)
    maps = []
    for template in (patch, zoomed):
        for source, ref in ((now, template), (gray, cv2.cvtColor(template, cv2.COLOR_RGB2GRAY))):
            if np.var(ref.astype(np.float32), axis=(0, 1)).max() < 1e-4:
                maps.append(np.full((193, 353), -1., np.float32))
            else:
                maps.append(cv2.matchTemplate(source, ref, cv2.TM_CCOEFF_NORMED))
    volume = np.stack(maps)
    corners = _peaks(volume.max(0))
    correlation = volume[:, corners[:, 1], corners[:, 0]].T.copy()
    centers = corners + 16
    images = np.concatenate((patch[None], _crop(now, centers, 16)))
    return centers, images, correlation


def _salient(now, query):
    # The current-only ablation retains no position, marker, or thumbnail.
    gray = cv2.cvtColor(now, cv2.COLOR_RGB2GRAY).astype(np.float32)
    mean = cv2.blur(gray, (32, 32))
    variance = cv2.blur(gray**2, (32, 32))-mean**2
    xy = _peaks(variance[16:-15, 16:-15], count=2)[query] + 16
    return Prediction(tuple(map(int, xy)), 0.)


def values(logits, correlation, method):
    """Select the strongest nonempty candidate and its ambiguity margin."""
    if method == "ncc":
        probs = (correlation.max(-1)+1.)*.5
    else:
        probs = torch.softmax(logits, -1).cpu().numpy()
    ranked = (-probs[:, :K]).argsort(axis=1, kind="stable")
    row = np.arange(len(ranked))
    winner = ranked[:, 0]
    best = probs[row, winner]
    gap = best-probs[row, ranked[:, 1]]
    empty = np.zeros(len(probs), bool) if method == "ncc" else probs[:, K] >= best
    return winner, best, gap, empty


class Vision:
    def __init__(self, model, thresholds):
        self.model = model.eval()
        self.thresholds = thresholds

    @torch.inference_mode()
    def bind(self, before, overlay, proposals, method="learned", *, asked=None):
        """Bind the two historical proposals before looking at the new layout.

        For direct instructions pass overlay=None or explicitly asked=False.
        In the latter case even a stale overlay buffer is ignored. No validity
        bit is inferred from an annotation's pixels in the flat-image arm.
        """
        if asked is not None:
            if not isinstance(asked, (bool, np.bool_)):
                raise ValueError("The questioning flag must be boolean")
            if not asked:
                overlay = None
        if method not in METHODS:
            raise ValueError("Unknown visual method")
        if method == "no_history":
            return Memory(method, None, None, None)
        flat = method == "no_overlay"
        centers, patches, ink = bind_inputs(before, overlay, proposals, flat)
        circle = np.int8(-1)
        if ink is not None:
            net = self.model.flat if flat else self.model.alpha
            scores = net(_chw(ink[None]))[0]
            if scores[0] != scores[1]:
                circle = np.int8(scores.argmax().item())
        if method == "static":
            centers.setflags(write=False)
            return Memory(method, None, centers, circle)
        return Memory(method, patches, None, circle)

    @torch.inference_mode()
    def locate(self, memory, now, shape, by_order=False):
        if shape not in (0, 1):
            raise ValueError("Expected circle/square or first/second")
        _rgb(now)
        name = memory.method
        if name == "no_history":
            return _salient(now, int(shape))
        if not by_order and memory.circle < 0:
            return Prediction(None, 0.)
        j = int(shape) ^ (0 if by_order else int(memory.circle))
        if name == "static":
            return Prediction(tuple(map(int, memory.centers[j])), 1.)
        centers, images, corr = candidates(memory.patches[j], now)
        logits = None
        if name != "ncc":
            logits = self.model.search(_chw(images[None]), torch.from_numpy(corr[None]))
        win, s, gap, empty = values(logits, corr[None], name)
        accepted = True
        if name != "no_reject":
            minimum, separation = self.thresholds[name]
            # Match the float64 calibration grid even at float32 boundaries.
            accepted = bool(not empty[0] and float(s[0]) >= minimum and float(gap[0]) >= separation)
        xy = tuple(map(int, centers[win[0]])) if accepted else None
        return Prediction(xy, float(s[0]), float(gap[0]))


def load_vision(path: Path | str, device="cpu"):
    if str(device) != "cpu":
        raise ValueError("This experiment is registered for CPU inference only")
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data.get("format") != FORMAT:
        raise ValueError("Unknown visual checkpoint")
    net = VisionNet()
    net.load_state_dict(data["weights"], strict=True)
    if any(not torch.isfinite(p).all() for p in net.parameters()):
        raise ValueError("Nonfinite visual weights")
    thresholds = data["thresholds"]
    if (set(thresholds) != {"learned", "ncc", "no_overlay"}
            or any(len(v) != 2 or not np.isfinite(v).all() for v in thresholds.values())):
        raise ValueError("Invalid acceptance thresholds")
    return Vision(net, thresholds)
