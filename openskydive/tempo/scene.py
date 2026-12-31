"""New Tempo episodes on the T3 two-card editor. Metadata is judge-only.

Policies get past RGB (six paired observations), a 24-frame stream plus elapsed
times, then current RGB. Never pass a Split, Prefix, band or seed to a policy.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from itertools import product

import numpy as np

from ..revision_memory.clock_scene import _event, _intervals
from ..revision_memory.scenario import (
    T, TICK_MS, Layout, Prefix, _base, _edge, _flash, _pointer, _rect,
)

RECEIPTS = (1, 3, 5, 7)
DELAYS = (2, 4, 6)
RATES = (1 / 6, 1 / 2, 5 / 6)
STREAMS = tuple(product((1, 2), (0, 1)))
BRANCHES = tuple(product((1, 2), (0, 1), (False, True)))
SIZES = {"train": 240, "dev": 32, "formal": 144}
GRID = {
    "train": (tuple(range(38, 43)), (23, 24, 25)),
    "dev": ((37, 43), (23, 24, 25)),
    "formal": (tuple(range(38, 43)), (22, 26)),
}


@dataclass(frozen=True)
class Deck:
    name: str
    nonce: int


_PUBLIC = {"train": Deck("train", 2890257), "dev": Deck("dev", 2890261)}


def _validate(i, split):
    deck = _PUBLIC.get(split, split)
    if (not isinstance(deck, Deck) or deck.name not in SIZES
            or not isinstance(i, (int, np.integer)) or not 0 <= i < SIZES[deck.name]):
        raise ValueError("Require an in-range scene and an available split")
    return deck


def _rng(deck, i, purpose):
    return np.random.default_rng(np.random.SeedSequence([deck.nonce, i, purpose]))


@lru_cache(maxsize=4)
def _twins(deck):
    n = SIZES[deck.name]
    return _rng(deck, 0, 1).permutation(np.tile(np.arange(4), n // 4))


def _timelines(deck, i, groups):
    # Vary one complete event in time. The other one, endpoints and RGB
    # are fixed. Opposite nearest-onset targets at each registered receipt.
    rng = _rng(deck, i, 2)
    same, flip = divmod(int(_twins(deck)[i]), 2)
    early = -950 - int(rng.integers(6, 38))
    late = -650 + int(rng.integers(6, 36))
    half = int(rng.integers(70, 103))
    if same == 0:
        u = early - half
        anchors = ((u, 2 * late - u), (u, 2 * early - u))
    else:
        v = late + half
        anchors = ((2 * late - v, v), (2 * early - v, v))
    start, end = -int(rng.integers(1900, 2601)), -int(rng.integers(12, 33))
    (a, b), (c, d) = ((event[0], event[-1]) for event in groups)
    first = _event(rng, b-a, min(v-u for u, v in anchors) - 4*(c-b))
    second = _event(rng, d-c, end - max(v for _, v in anchors) - 4*(T-1-d))
    clocks = []
    for u, v in anchors:
        delta = np.concatenate((
            _intervals(rng, a, u-start), first,
            _intervals(rng, c-b, v-u-int(first.sum())), second,
            _intervals(rng, T-1-d, end-v-int(second.sum())),
        ))
        t = np.r_[np.int32(start), start + np.cumsum(delta, dtype=np.int32)]
        if len(t) != T or t[a] != u or t[c] != v or t[-1] != end:
            raise AssertionError("Clock anchors changed")
        t.flags.writeable = False
        clocks.append(t)
    return clocks[flip], clocks[1-flip]


def _layout(deck, i):
    rng = _rng(deck, i, 3)
    x, y = GRID[deck.name]
    return Layout(int(rng.choice(x)), int(rng.choice(y)), int(rng.integers(2)), int(rng.integers(2)))


@lru_cache(maxsize=16)
def _family(deck, i):
    rng = _rng(deck, i, 4)
    layout = _layout(deck, i)
    lag = int(rng.integers(1, 4))
    swap = int(rng.integers(2, 6))
    gate = int(rng.integers(5, 8))
    w, h = map(int, rng.integers(1, 5, 2))
    gap = int(rng.integers(9))
    start = int(rng.integers(1, T-w-h-gap))
    stop = start+w
    groups = (tuple(range(start, stop)), tuple(range(stop+gap, stop+gap+h)))
    marks = tuple(map(int, rng.choice(4, 2, replace=False)))
    clocks = _timelines(deck, i, groups)
    source = np.repeat(_base(layout, False, False)[None], T, axis=0)
    down = int(rng.integers(4))
    commands = [0] * T
    commands[down:down+4] = [5, 6, 6, 6]
    held, up = False, 0
    for tick, rgb in enumerate(source):
        cmd = commands[tick-lag] if tick >= lag else 0
        held |= cmd == 5
        up += int(cmd == 6 and held)
        x, y = layout.x + int(rng.choice((-24, 24))), layout.y
        kind = rng.integers(5)
        if kind == 1:
            _edge(rgb, x, y, (173, 105, 214))
        elif kind == 2:
            _rect(rgb, x-9, y-9, int(rng.integers(5, 18)), 2, (248, 213, 59))
        elif kind == 3:
            _rect(rgb, x-6, y+8, 12, 2, (248, 213, 59))
        _rect(rgb, 13, 3, int(rng.integers(3, 20)), 2, (88, 142, 176))
        _rect(rgb, int(rng.integers(52, 73)), 2, 5, 4, (209, 141, 65))
        _pointer(rgb, layout.x, 42-round((42-layout.y)*up/3), held)
    if not held or up != 3 or any(commands[-lag:]):
        raise AssertionError("Preparation queue not drained")
    current = _base(layout, False, False).copy()
    _pointer(current, layout.x, layout.y, held)
    for a in (source, current):
        a.flags.writeable = False
    return source, current, clocks, layout, groups, marks, lag, swap, gate, tuple(commands)


def make_scene(i, h, c, split="train") -> Prefix:
    deck = _validate(i, split)
    if h not in (1, 2) or c not in (0, 1):
        raise ValueError("Require opposite directions and two clocks")
    data, current, clocks, layout, groups, marks, lag, swap, gate, commands = _family(deck, int(i))
    frames = data.copy()
    sides = divmod(int(h), 2)
    for ticks, side, marker in zip(groups, sides, marks, strict=True):
        for t in ticks:
            _flash(frames[t], layout, side, marker)
    frames.flags.writeable = False
    return Prefix(frames, clocks[c], current, int(i), int(h), deck.name, layout,
                  (groups[0][0], groups[1][0]), sides, groups, lag, swap, gate, True, commands)


def past_images(i, band, split="train"):
    """Six prior rounds with the same UI, each parked at the fork through tick 7."""
    deck = _validate(i, split)
    if band not in range(len(RATES)):
        raise ValueError("Unknown history stratum")
    layout = _layout(deck, int(i))
    rng = _rng(deck, int(i), 100 + int(band))
    swaps = rng.random(6) < RATES[band]
    before = np.repeat(_base(layout, False, False)[None], 6, axis=0)
    after = np.stack([_base(layout, bool(swap), True) for swap in swaps])
    for batch in (before, after):
        for rgb in batch:
            _pointer(rgb, layout.x, layout.y, True)
        batch.flags.writeable = False
    return before, after


def target(p: Prefix, receipt_tick: int) -> int:
    if receipt_tick not in RECEIPTS:
        raise ValueError("Unregistered receipt")
    delta = [abs(int(p.times_ms[t]) - (receipt_tick * TICK_MS - 1000)) for t in p.cue_indices]
    if delta[0] == delta[1]:
        raise ValueError("Ambiguous time target")
    return int(delta[1] < delta[0])
