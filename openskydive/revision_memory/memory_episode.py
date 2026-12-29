"""Independently sampled variable-duration RGB streams for the shared-memory study."""
from __future__ import annotations

from functools import lru_cache
import numpy as np

from .benchmark import PixelController
from .scenario import (
    HORIZON, Episode, Layout, Prefix, _base, _edge, _flash, _pointer, _rect, visible_token,
)

DOMAINS = ("train", "dev", "regular", "contact", "long", "rate", "style", "late")
LENGTH = 24


@lru_cache(64)
def _schedule(scene: int, domain: str):
    rng = np.random.default_rng(np.random.SeedSequence([928801, DOMAINS.index(domain), scene]))
    style = domain == "style"
    x = int(rng.choice([-4, -3, 3, 4])) if style else int(rng.integers(-2, 3))
    y = int(rng.choice([-4, -3, 3, 4])) if style else int(rng.integers(-1, 2))
    layout = Layout(40+x, 24+y, int(rng.integers(2)), int(rng.integers(2)) + 2*int(style))
    lag, swap, gate = int(rng.integers(1, 4)), int(rng.integers(2, 5)), int(rng.integers(5, 8))
    widths = rng.integers(5, 8, 2) if domain == "long" else rng.integers(1, 5, 2)
    gap = 0 if domain == "contact" else int(rng.integers(9))
    start = int(rng.integers(1, LENGTH-gap-int(widths.sum())))
    stop = start + int(widths[0])
    groups = (tuple(range(start, stop)), tuple(range(stop+gap, stop+gap+int(widths[1]))))
    assert groups[1][-1] < LENGTH-1
    marks = tuple(int(x) for x in rng.choice(4, 2, replace=False))
    n = LENGTH + (int(rng.integers(1, 17)) if domain == "late" else 0)
    low, high = 12, 120
    if domain == "rate":
        low, high = (4, 10) if rng.integers(2) else (140, 270)
    deltas = rng.integers(low, high+1, n)
    times = -np.cumsum(deltas[::-1], dtype=np.int32)[::-1].copy()

    source = np.repeat(_base(layout, False, False)[None], n, axis=0)
    down = int(rng.integers(4))
    commands = [0]*n
    commands[down:down+4] = [5, 6, 6, 6]
    held, up = False, 0
    for t, im in enumerate(source):
        operation = commands[t-lag] if t >= lag else 0
        if operation == 5:
            held = True
        if operation == 6 and held:
            up += 1
        xx, yy = layout.x + int(rng.choice((-24, 24))), layout.y
        if (kind := int(rng.integers(5))) == 1:
            _edge(im, xx, yy, (173, 105, 214))
        elif kind == 2:
            _rect(im, xx-9, yy-9, int(rng.integers(5, 18)), 2, (248, 213, 59))
        elif kind == 3:
            _rect(im, xx-6, yy+8, 12, 2, (248, 213, 59))
        _rect(im, 13, 3, int(rng.integers(3, 20)), 2, (88, 142, 176))
        _rect(im, int(rng.integers(52, 73)), 2, 5, 4, (209, 141, 65))
        _pointer(im, layout.x, 42-round((42-layout.y)*up/3), held)
    fork = _base(layout, False, False).copy()
    _pointer(fork, layout.x, layout.y, held)
    prepared = held and up == 3 and not any(commands[-lag:])
    for array in (source, times, fork):
        array.flags.writeable = False
    return source, times, fork, layout, groups, marks, lag, swap, gate, prepared, tuple(commands)


def make_episode(seed: int, history: int, split: str = "train") -> Prefix:
    """Only frame stream and elapsed clock are public. The current image arrives at fork."""
    if split not in DOMAINS or int(seed) < 0 or int(history) not in range(4):
        raise ValueError("Invalid mixed-duration stream")
    src, times, current, layout, groups, marks, lag, swap, gate, prep, cmds = _schedule(int(seed), split)
    frames = src.copy()
    sides = divmod(int(history), 2)
    for group, side, mark in zip(groups, sides, marks):
        for index in group:
            _flash(frames[index], layout, side, mark)
    return Prefix(frames, times.copy(), current.copy(), int(seed), int(history), split, layout,
                  (groups[0][0], groups[1][0]), sides, groups, lag, swap, gate, prep, cmds)


def _pixel_rollout(p: Prefix, i: int, j: int) -> float:
    result = []
    for request in range(4):
        for swap in (False, True):
            env = Episode(p, request, swap)
            actor = PixelController(p.frames[[i, j]], p.times_ms[[i, j]], request)
            previous = None
            for _ in range(HORIZON):
                previous = actor(env.rgb(), env.t*50, previous)
                env.advance(previous)
            result.append(env.finish().success)
    return float(np.mean(result))


def proxy_matrix(p: Prefix) -> np.ndarray:
    """Offline only. Reuse the outcome of a representative action sequence per visual reading."""
    n = len(p.frames)
    values = np.full((n, n), -1, dtype=np.float32)
    seen = {}
    tokens = [visible_token(frame) for frame in p.frames]
    for i, a in enumerate(tokens):
        for j in range(i+1, n):
            b = tokens[j]
            key = None if a is None or b is None or a[1] == b[1] else (a[0], b[0])
            if key not in seen:
                seen[key] = _pixel_rollout(p, i, j)
            values[i, j] = values[j, i] = seen[key]
    return values


def targets(matrix: np.ndarray):
    scores = np.asarray(matrix)
    if (scores.ndim != 2 or scores.shape[0] != scores.shape[1] or
            not np.array_equal(scores, scores.T) or not np.all(np.diag(scores) == -1)):
        raise ValueError("Expected symmetric off-diagonal reward matrix")
    values = (scores == scores.max()).astype(np.float32)
    return values.max(axis=1), values
