"""Deterministic source grouping and a bounded, explicit near-duplicate criterion."""

from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from dataclasses import dataclass

import cv2
import numpy as np

from .common import digest

SPLITS = {"train": 0.8, "dev": 0.1, "test": 0.1}
SEED = "desktop/20261228/v1"


class Groups:
    def __init__(self):
        self.parents: dict[str, str] = {}

    def find(self, source: str) -> str:
        parent = self.parents.setdefault(source, source)
        while parent != self.parents[parent]:
            parent = self.parents[parent]
        while self.parents[source] != source:
            previous = self.parents[source]
            self.parents[source] = parent
            source = previous
        return parent

    def join(self, a: str, b: str) -> bool:
        x, y = self.find(a), self.find(b)
        if x != y:
            self.parents[max(x, y)] = min(x, y)
            return True
        return False


@dataclass(slots=True)
class Visual:
    source: str
    bits: int
    tiny: np.ndarray
    luminance: float


def descriptor(source: str, frame: np.ndarray) -> Visual:
    gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    tiny = cv2.resize(gray, (48, 28), interpolation=cv2.INTER_AREA)
    small = cv2.resize(tiny, (17, 8), interpolation=cv2.INTER_AREA)
    bits = int.from_bytes(np.packbits(small[:, 1:] > small[:, :-1]).tobytes())
    return Visual(source, bits, tiny, cv2.mean(tiny)[0])


def similar(a: Visual, b: Visual) -> bool:
    return (
        abs(a.luminance - b.luminance) <= 0.75
        and (a.bits ^ b.bits).bit_count() <= 3
        and cv2.norm(a.tiny, b.tiny, cv2.NORM_L1) <= a.tiny.size * 0.75
        and cv2.norm(a.tiny, b.tiny, cv2.NORM_INF) <= 24
    )


class VisualIndex:
    """Four exact 32-bit bands guarantee a candidate for every <=3 bit difference."""

    def __init__(self, groups: Groups):
        self.groups = groups
        self.exact: dict[str, str] = {}
        self.visuals: list[Visual] = []
        self.bands: dict[tuple[int, int], list[int]] = defaultdict(list)
        self.counts = Counter()

    def add(self, source: str, frame: np.ndarray) -> str:
        fingerprint = hashlib.sha256(memoryview(frame)).hexdigest()
        self.counts["frames"] += 1
        if fingerprint in self.exact:
            other = self.exact[fingerprint]
            self.counts["repeated_exact_frames"] += 1
            self.counts["exact_cross_source_hits"] += other != source
            self.counts["exact_component_merges"] += self.groups.join(other, source)
            return fingerprint
        self.exact[fingerprint] = source
        current = descriptor(source, frame)
        slot = len(self.visuals)
        possible = set()
        for i in range(4):
            key = (i, (current.bits >> (32 * i)) & 0xffffffff)
            possible.update(self.bands[key])
            self.bands[key].append(slot)
        # Keep all distinct descriptors so bridge matches cannot escape grouping.
        for idx in possible:
            previous = self.visuals[idx]
            if previous.source == source or self.groups.find(previous.source) == self.groups.find(source):
                continue
            if similar(previous, current):
                self.groups.join(previous.source, source)
                self.counts["near_component_merges"] += 1
        self.visuals.append(current)
        return fingerprint


def assign(groups: Groups, sizes: dict[str, Counter]) -> dict[str, str]:
    """Balance OS by rows, video applications by independent recordings, without labels."""
    weights = defaultdict(Counter)
    total = Counter()
    for source, amount in sizes.items():
        weights[groups.find(source)].update(amount)
        total.update(amount)
    counts = {s: Counter() for s in SPLITS}
    result = {}
    order = sorted(weights, key=lambda g: (
        -max(n / total[k] for k, n in weights[g].items()), digest(SEED + g)
    ))
    for group in order:
        amount = weights[group]

        def cost(split: str) -> tuple[float, str]:
            # Increment in sum((count-target)^2 / target), omitting a split-independent term.
            loss = sum((n * n + 2 * n * counts[split][k]) / (total[k] * SPLITS[split])
                       for k, n in amount.items())
            return loss, digest(SEED + group + split)

        chosen = min(SPLITS, key=cost)
        result[group] = chosen
        counts[chosen].update(amount)
    return result
