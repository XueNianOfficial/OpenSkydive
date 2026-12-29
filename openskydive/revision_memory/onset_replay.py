"""T3 offline motor intervention on T1 admissions. Does not open scores, text or labels."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .clock_scene import make_clock_scene
from .control import load_controller
from .language_run import CONTROL
from .memory_robust import load_robust
from .onset_memory import OnsetMemory
from .time_gate import TRAINED, VISUAL, load_gate, relative_ms
from .time_run import BATCH, BRANCHES, ClockBatch, HORIZON, LABELS, RECEIPTS, STREAMS

METHODS = ("learned", "nearest", "offset", "onset")
OFFSET_MS = 32


@dataclass(frozen=True)
class Cache:
    images: np.ndarray
    stamps: np.ndarray
    onsets: np.ndarray


@dataclass(frozen=True)
class Frozen:
    # Only the simulator uses scenes. No query has been delivered yet.
    scenes: tuple
    cache: tuple[Cache, ...]


class Selector:
    def __init__(self, net):
        self.net = net

    def evaluate(self, cache, receipt_tick, delay_ns=0):
        if delay_ns != 0:
            raise ValueError("A replay uses the original arrival tick as the query reference")
        real = relative_ms(np.stack([x.stamps for x in cache]), receipt_tick)
        # An inherited onset can tie or cross its neighbor, so do not sort or reorder it.
        onsets = np.stack([x.onsets for x in cache]).astype(np.float64)
        onset_delta = onsets - 50 * receipt_tick + 1000
        deltas = np.stack([real, real, real-OFFSET_MS, onset_delta])
        if not np.isfinite(deltas).all():
            raise ValueError("Invalid temporal observations")
        # Preserve T1's 3 x stream count batch shape. Only the first batch block is used.
        votes = self.net.votes(np.concatenate([real, real, real]))[:len(cache)]
        choices = np.abs(deltas).argmin(-1)
        choices[0] = votes.mean(1).argmax(-1)
        return choices, deltas, votes


class Runtime:
    def __init__(self, memory, factory, gate):
        self.memory = OnsetMemory(memory)
        self.factory = factory
        self.selector = Selector(gate)

    def prepare(self, seed, split="dev"):
        scenes = tuple(make_clock_scene(seed,h,c,split) for h,c in STREAMS)
        writer = self.memory.new_writer(batch=len(scenes))
        for ticks, images in zip(zip(*(p.elapsed_ms for p in scenes), strict=True),
                                 zip(*(p.frames for p in scenes), strict=True), strict=True):
            writer.push(np.stack(images), np.asarray(ticks))
        data, stamps, onsets = writer.snapshot()
        # The fork time enters only after streaming finishes.
        origin = np.array([int(p.times_ms[0]) for p in scenes])[:, None]
        stamps += origin
        onsets += origin
        if (not (stamps[:,0] < stamps[:,1]).all() or (stamps >= 0).any()
                or (onsets > stamps).any() or (onsets < origin).any()):
            raise ValueError("Out-of-range retained timestamps")
        for a in (data, stamps, onsets):
            a.setflags(write=False)
        cache = tuple(Cache(*items) for items in zip(data, stamps, onsets, strict=True))
        return Frozen(scenes, cache)

    def replay(self, frozen, receipt_tick, available_tick, prediction):
        if (receipt_tick not in RECEIPTS or prediction not in LABELS
                or (available_tick is not None and
                    (not isinstance(available_tick, (int,np.integer)) or not receipt_tick <= available_tick < HORIZON))):
            raise ValueError("Invalid semantic admission")
        group = ClockBatch(self.memory, self.factory, (frozen.scenes, frozen.cache, 0), receipt_tick)
        for tick in range(HORIZON):
            if tick == available_tick:
                group.step(self.selector, prediction, 0)
            else:
                group.step(self.selector)
        # Never route a time decision before admission or for a non-time message.
        diagnostic = group.decisions is None
        result = self.selector.evaluate(frozen.cache, receipt_tick) if diagnostic else group.decisions
        choices, deltas, _ = result
        rows = []
        for index in range(BATCH):
            method, physical = divmod(index, len(BRANCHES))
            h, c, swap = BRANCHES[physical]
            stream = physical//2
            obs = frozen.cache[stream]
            row = dict(role=METHODS[method], history=h, clock=c, swap=swap, receipt_tick=group.receipt,
                       available_tick=group.ready, pending=[entry[7] for entry in group.log],
                       goal=None if group.goals is None else int(group.goals[method,stream]),
                       selection=int(choices[method,stream]), diagnostic_only=diagnostic,
                       delta_ms=deltas[method,stream].tolist(), initial_read=group.readout[stream].tolist(),
                       cache_ms=obs.stamps.tolist(), onset_ms=obs.onsets.tolist())
            for position, field in enumerate(("proposals","guarded","actions")):
                row[field] = [int(entry[position][index]) for entry in group.log]
            rows.append(row)
        return rows


def make_runtime(weights=TRAINED):
    return Runtime(load_robust(VISUAL, "full_aug"), load_controller(CONTROL), load_gate(weights))
