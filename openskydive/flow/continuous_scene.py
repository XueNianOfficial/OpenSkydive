"""Independent renewal times, command pulses and camera clocks for offline Flow."""

from bisect import bisect_right
from dataclasses import dataclass
from random import Random

import numpy as np

from . import resume_cases
from .deadline_stream import _timeline
from .delivery_trace import HORIZON_US

SEED = 85389
MEANS = (12000, 48000, 192000)


@dataclass(frozen=True)
class Scene:
    # Each event redraws one mark. The complete timeline is private to the simulator.
    events: tuple
    masks: tuple
    hidden: tuple

    def mask(self, at):
        if not 0 <= at < HORIZON_US:
            raise ValueError("outside scene")
        if any(start <= at < end for start, end in self.hidden):
            return 0
        return self.masks[bisect_right(self.events, at) - 1]

    def first(self, start, stop, target):
        """Scoring only. A target can appear at an unmask or a redraw."""
        bit = 1 << (target - 1)
        if self.mask(start) & bit:
            return start
        changes = self.events[
            bisect_right(self.events, start) : bisect_right(self.events, stop)
        ]
        check = sorted(
            (*changes, *(end for _, end in self.hidden if start < end < stop))
        )
        return next((at for at in check if at < stop and self.mask(at) & bit), None)


def generate(pair, mean, hidden, *, seed=SEED):
    if mean not in MEANS:
        raise ValueError("unregistered renewal mean")
    changes = []
    for bit in range(4):
        rng = Random(f"continuous:{seed}:{pair}:mark:{bit}")
        at = 0.0
        while at < HORIZON_US:
            changes.append((at, bit, rng.random() < 0.72))
            at += rng.expovariate(1 / mean)
    marks = {}
    mask = 0
    for at, bit, on in sorted(changes):
        mask = mask | (1 << bit) if on else mask & ~(1 << bit)
        marks[at] = mask
    return Scene(tuple(marks), tuple(marks.values()), tuple(hidden))


def commands(*, seed=SEED):
    """Return pulses, separate scoring identities and occlusions, in microseconds."""
    base, _ = resume_cases._generate("occluded", seed)
    for i, row in enumerate(base):
        pair = i // 2
        timing = Random(f"continuous:{seed}:{pair}:commands")
        blackout = Random(f"continuous:{seed}:{pair}:blackout")
        visible = row.copy()
        visible[:, :4] = 1
        requested = resume_cases._targets(visible)
        pulses, goals, hidden = {}, {}, []
        for j in np.flatnonzero(row[:, 8:].any(axis=-1)).tolist():
            at = j * 16000 + timing.randint(-7500, 7500) if j else 0
            pulses[at] = tuple(row[j, 4:].tolist())
            if row[j, 11]:
                goals[at] = int(requested[j])
                hidden.append((at, at + blackout.randint(0, 48000)))
        yield pulses, goals, hidden


def side_tracks(four, *, seed=SEED):
    """One independently phase-shifted, unaccelerated alternate clock per pair."""
    if len(four) != 8:
        raise ValueError("expected eight layouts")
    result = []
    for pair in range(resume_cases.PAIRS):
        offset = Random(f"continuous:{seed}:{pair}:phase").randint(-20000, 20000)
        alternate = four[(pair + 3) % 8]
        result.append(
            [(s + offset, t + offset) for s, t in alternate if s + offset >= 0]
        )
    return result


class Camera:
    """Return a table prediction for the freshest drawing delivered by a cutoff."""

    def __init__(self, track, scene, table):
        self.ready, self.sources = _timeline(track, HORIZON_US)
        self.scene = scene
        self.table = table

    def at(self, cutoff):
        n = int(self.ready.searchsorted(cutoff, side="right"))
        if not n:
            return None
        source = int(self.sources[n])
        return source, int(self.ready[n - 1]), self.read(source)

    def read(self, source):
        return self.table[self.scene.mask(source)]


def pack(cameras, programs):
    """Pulse before observation on ties. No hidden state, phase or future labels."""
    batches = []
    for camera, program in zip(cameras, programs, strict=True):
        times = sorted(set(camera.ready.tolist()) | set(program))
        data = np.zeros((len(times), 12), dtype=np.float32)
        sources = np.full(len(times), -1, dtype=np.int64)
        boundary = 0
        for j, now in enumerate(times):
            if now in program:
                data[j, 4:] = program[now]
                if data[j, 11]:
                    boundary = now
            current = camera.at(now)
            if current is not None and current[0] >= boundary:
                sources[j], _, data[j, :4] = current
        batches.append((data, times, sources))
    size = max(len(row[1]) for row in batches)
    shape = (len(batches), size)
    data = np.zeros((*shape, 12), dtype=np.float32)
    times = np.full(shape, -1, dtype=np.int64)
    sources = times.copy()
    for i, (obs, clock, stamp) in enumerate(batches):
        n = len(clock)
        data[i, :n], times[i, :n], sources[i, :n] = obs, clock, stamp
    return data, times, sources
