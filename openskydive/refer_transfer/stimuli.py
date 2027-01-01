"""Independent transfer stimuli. No real application or user input is involved."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from ..refer.canvas import CASES, Frame, _box, _overlay, _redraw, _render
from .data import exact

SEEDS = {"agentnet": 1102202701, "video": 1102202702}
MODES = ("thumbnail", "screen", "screen_exact", "natural")
Point = tuple[int, int]


@dataclass(frozen=True)
class Truth:
    status: str
    goal: Point | None

    def assigned(self, xy):
        if self.goal is None or xy is None:
            return False
        x, y = self.goal
        return x-16 <= xy[0] < x+16 and y-16 <= xy[1] < y+16


@dataclass(frozen=True)
class Trial:
    """Scorer only. The actor receives each permitted part of frame separately."""
    frame: Frame
    mode: str
    case: str
    flip: bool
    goals: tuple[Truth, Truth]

    def for_shape(self, shape):
        return self.goals[int(shape) ^ int(self.flip)]


def _truth(before, now, patch, natural):
    places = exact(now, patch)
    if len(places) == 1:
        point = places[0]
        return Truth("still" if point == before else "moved", point)
    if natural:
        return Truth("repeated" if places else "unknown", None)
    return Truth("ambiguous" if places else "absent", None)


def _trial_frames(earlier, later, centers, color, mode, case, truth):
    proposals = np.array([_box(p) for p in centers[:2]], dtype=np.int16)
    for flip in (False, True):
        layer = _overlay(proposals, int(flip), color)
        frame = Frame(earlier, layer, proposals, later)
        for a in (frame.before, frame.overlay, frame.proposals, frame.now):
            a.setflags(write=False)
        yield Trial(frame, mode, case, flip, truth)


def _arrange(case, affected):
    indices = list(range(7))
    if case == "move":
        indices[:4] = [2, 3, 0, 1]
    elif case == "swap":
        indices[:2] = [1, 0]
    elif case == "remove":
        indices[affected] = None
    elif case == "replace":
        indices[affected] = 6
    elif case == "alias":
        indices[2] = affected
    elif case != "stay":
        raise ValueError("Unsupported visual change")
    return indices


def _paste(earlier, centers, content):
    now = earlier.copy()
    for (x, y), tile in zip(centers, content, strict=True):
        dest = now[y-16:y+16, x-16:x+16]
        if tile is None:
            dest[...] = np.median(dest, axis=(0, 1))
        else:
            dest[...] = tile
    return now


def stimuli(source, rank, earlier, later, selected):
    """Vary only controlled regions. Never alter the natural observations."""
    centers, tiles = selected
    key = SEEDS[source]
    rng = np.random.default_rng(np.random.SeedSequence([key, rank, 13]))
    theme = int(rng.integers(3))
    panel = [(x+int(rng.integers(-11, 12)), y+int(rng.integers(-5, 6)))
             for y in (68, 157) for x in (97, 210, 325)]
    rng.shuffle(panel)
    color = ((249, 98, 61), (52, 96, 228), (154, 53, 209))[int(rng.integers(3))]
    affected = int(rng.integers(2))
    redrawn = _redraw(tiles, key, rank)
    thumbnails = _render(theme, panel, tiles[:6])
    for case in CASES:
        slots = _arrange(case, affected)
        for mode in MODES[:-1]:
            patches = tiles if mode == "screen_exact" else redrawn
            content = [None if j is None else patches[j] for j in slots]
            if mode == "thumbnail":
                dots, before = panel, thumbnails
                after = _render(theme, panel, content[:6])
            else:
                dots, before = centers, earlier
                after = _paste(earlier, centers, content)
            goals = []
            for j in (0, 1):
                target = _truth(dots[j], after, patches[j], natural=False)
                if j not in slots and target.status != "absent":
                    # A different patch happens to look identical. The old
                    # target was removed. It cannot authorize this placement.
                    target = Truth("ambiguous", None)
                if j in slots and target.goal is not None and target.goal != dots[slots.index(j)]:
                    raise AssertionError("Visual reconstruction changed relative positions")
                goals.append(target)
            yield from _trial_frames(before, after, dots, color, mode, case, tuple(goals))
    natural = tuple(_truth(centers[j], later, tiles[j], natural=True) for j in (0, 1))
    yield from _trial_frames(earlier, later, centers, color, "natural", "pair", natural)
