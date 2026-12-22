"""Variable-cardinality region discovery and one shared glyph reader."""

import string
from dataclasses import dataclass

import cv2
import numpy as np
import torch
from torch import nn

from . import OUT

ALPHABET = string.ascii_uppercase + string.digits


class Glyph(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(32 * 5 * 4, 96),
            nn.ReLU(),
            nn.Linear(96, len(ALPHABET)),
        )

    def forward(self, x):
        return self.net(x.float() / 255)


def normalize(ink):
    x, y, w, h = cv2.boundingRect(ink)
    if not w or not h:
        raise ValueError("empty glyph")
    return cv2.resize(ink[y : y + h, x : x + w], (16, 20), interpolation=cv2.INTER_AREA)


@dataclass
class Object:
    label: str
    box: list
    color: list
    confidence: float

    @property
    def center(self):
        x, y, w, h = self.box
        return [x + w // 2, y + h // 2]


def propose(rgb, previous=None, fresh=None):
    # Chroma separates objects from neutral paper. Outline, count, size, location
    # and hue are not given to the policy. Return even objects without text.
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    mask = cv2.inRange(hsv, (0, 105, 65), (179, 255, 255))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if min(w, h) < 19 or cv2.contourArea(c) < 650:
            continue
        if previous is not None:
            # Exact ROI equality only. Never re-use a stale label after a
            # change in appearance. Always rediscover screen coordinates.
            signature = (
                w,
                h,
                np.ascontiguousarray(rgb[y : y + h, x : x + w]).tobytes(),
            )
            if signature in previous:
                fresh[signature] = previous[signature]
                yield [x, y, w, h], *previous[signature]
                continue
        region = hsv[y : y + h, x : x + w]
        # Ignore background beyond a nonrectangular boundary.
        inside = np.zeros((h, w), np.uint8)
        cv2.drawContours(inside, [c - (x, y)], 0, 255, -1)
        high = cv2.inRange(region, (0, 0, 184), (179, 83, 255)) & inside
        ink = cv2.erode(inside, np.ones((5, 5), np.uint8)) & high
        letters = []
        cols = (ink != 0).sum(0) > 1
        ink[:, ~cols] = 0
        # Split connected runs adaptively, including joined pairs.
        edges = np.diff(np.r_[0, cols, 0].astype(np.int8))
        for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
            if b - a < 3 or cv2.countNonZero(ink[:, a:b]) < 18:
                continue
            _, _, width, height = cv2.boundingRect(ink[:, a:b])
            if height < 7:
                continue
            # Estimate the main line height from row occupancy, so tails
            # below the baseline do not shrink the estimated character count.
            if width > 1.25 * height:
                occupancy = (ink != 0).sum(1)
                main = int(np.count_nonzero(occupancy >= occupancy.max() * 0.34))
                height = max(height * 0.76, min(height, main))
            length = max(1, round(width / (0.826 * height)))
            for piece in np.array_split(ink[:, a:b], length, axis=1):
                if cv2.countNonZero(piece) >= 16:
                    letters.append(normalize(piece))
        hist = cv2.calcHist(
            [region], [0], mask[y : y + h, x : x + w] & inside, [180], [0, 180]
        )
        angle = np.argmax(hist) * np.pi / 90
        color = [float(np.cos(angle)), float(np.sin(angle))]
        if previous is not None:
            fresh[signature] = (color, letters)
        yield [x, y, w, h], color, letters


class Discover:
    def __init__(self):
        cv2.setNumThreads(1)
        self.cache = {}
        self.last_pixels = None
        self.last_logits = None
        self.net = Glyph().eval()
        self.net.load_state_dict(
            torch.load(OUT / "glyph.pt", weights_only=True, map_location="cpu")
        )

    @torch.inference_mode()
    def __call__(self, rgb):
        fresh = {}
        regions = list(propose(rgb, self.cache, fresh))
        self.cache = fresh
        letters = [v for _, _, chars in regions for v in chars]
        pixels = np.stack(letters) if letters else np.empty((0, 20, 16), np.uint8)
        if self.last_pixels is None or not np.array_equal(pixels, self.last_pixels):
            self.last_logits = (
                self.net(torch.from_numpy(pixels)[:, None])
                if letters
                else torch.empty(0, len(ALPHABET))
            )
            self.last_pixels = pixels
        logits = self.last_logits
        confidence, idx = logits.softmax(-1).max(-1)
        words = []
        offset = 0
        for box, color, chars in regions:
            end = offset + len(chars)
            word = "".join(ALPHABET[i] for i in idx[offset:end].tolist())
            words.append(
                Object(
                    word,
                    box,
                    color,
                    float(confidence[offset:end].min()) if chars else 0.0,
                )
            )
            offset = end
        return words, logits.tolist()
