"""Foreground controller and reproducible fixed-delay replays. No language truth labels."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from time import perf_counter_ns

import numpy as np

from .scenario import Episode, FIRST, SECOND, HOLD, CANCEL, WAIT, HORIZON, TICK_MS, make_prefix

INTENTS = {"first": FIRST, "second": SECOND, "hold": HOLD, "cancel": CANCEL,
           "keep": FIRST, "unsure": None}
MODES = ("continue", "freeze")
BRANCHES = ((1, False), (1, True), (2, False), (2, True))
RECEIPTS = (4, 2)
PERIOD_NS = 1_000_000 * TICK_MS


@dataclass
class Revision:
    """Only accept completion of the latest request. A stale result cannot resume action."""
    generation: int = 0
    pending: bool = False
    prediction: str = "first"

    def receive(self):
        self.generation += 1
        self.pending = True
        return self.generation

    def resolve(self, generation: int, prediction: str) -> bool:
        if generation != self.generation or not self.pending:
            return False
        if prediction not in INTENTS:
            raise ValueError("Unknown intent")
        self.pending = False
        self.prediction = prediction
        return True

    def defer(self, mode):
        if mode not in MODES:
            raise ValueError("Unknown pending policy")
        return (self.pending and mode == "freeze") or self.prediction == "unsure"


def freeze(memory, seed):
    """One chronological write per prefix. Only relative elapsed time enters the writer."""
    out = {}
    for history in (1, 2):
        prefix = make_prefix(seed, history, "dev")
        writer = memory.new_writer("learned", batch=1)
        for image, stamp in zip(prefix.frames, prefix.elapsed_ms):
            writer.push(image[None], np.asarray([stamp], dtype=np.int64))
        images, elapsed, _ = writer.snapshot()
        # Once the fork is observed, the elapsed time from origin to fork is public.
        tick_ms = int(-prefix.times_ms[0])
        stored = images[0], elapsed[0].astype(np.int64) - tick_ms
        if stored[1].shape != (2,) or not stored[1][0] < stored[1][1] < 0:
            raise ValueError("Expected two pre-fork cache timestamps")
        out[history] = (prefix, *stored)
    return out


class Cohort:
    """Four concurrent branches. No future target or semantic result passed at construction."""
    def __init__(self, memory, factory, frozen, receipt_tick: int, mode: str):
        if receipt_tick not in RECEIPTS or mode not in MODES:
            raise ValueError("Unsupported receipt time or dispatch mode")
        self.memory, self.factory = memory, factory
        self.mode, self.receipt = mode, receipt_tick
        self.envs = [Episode(frozen[h][0], FIRST, swap=s) for h, s in BRANCHES]
        self.images = np.stack([frozen[h][1] for h, _ in BRANCHES])
        self.stamps = np.stack([frozen[h][2] for h, _ in BRANCHES])
        self.intent = Revision()
        self.ready = None
        self.motor = None
        self.previous = np.zeros(len(BRANCHES), dtype=np.int64)
        self.log = []
        self.t = 0

    def decide(self, prediction=None, *, observe_clock=True):
        """Admit a result before this tick's proposal. Always feed back what was actually sent."""
        tick = self.t
        if not 0 <= tick < HORIZON:
            raise ValueError("Finished cohort")
        start = perf_counter_ns() if observe_clock else 0
        rgb = np.stack([e.rgb() for e in self.envs])
        if tick == 0:
            self.readout = self.memory.batch_read(self.images, self.stamps, rgb)
            self.motor = self.factory.batch_from_logits(self.readout, [FIRST]*len(BRANCHES))
        if tick == self.receipt:
            self.token = self.intent.receive()
        if prediction is not None:
            if tick < self.receipt or not self.intent.resolve(self.token, prediction):
                raise ValueError("Early or repeated result")
            self.ready = tick
            request = INTENTS[prediction]
            if request is not None:
                self.motor.revise([request]*len(BRANCHES))
        guarded = self.motor(rgb, np.full(len(BRANCHES), tick*TICK_MS), self.previous)
        dispatch = np.zeros_like(guarded) if self.intent.defer(self.mode) else guarded
        sent = perf_counter_ns() if observe_clock else 0
        for env, command in zip(self.envs, dispatch):
            # Truth is never installed in these environments. A separate judge replays sends.
            env.advance(int(command))
        done = perf_counter_ns() if observe_clock else 0
        self.log.append((self.motor.last_proposal.copy(), guarded, dispatch, self.motor.last_scores.copy(),
                         start, sent, done, self.intent.pending))
        self.previous = dispatch.copy()
        self.t += 1

    def episodes(self, arrival_ns=0, *, details=True):
        if self.t != HORIZON:
            raise ValueError("An unfinished foreground trace cannot be scored")
        out = []
        for i, (history, swap) in enumerate(BRANCHES):
            row = dict(history=history, swap=swap, receipt_tick=self.receipt, available_tick=self.ready)
            for j, name in enumerate(("proposals", "guarded", "actions")):
                row[name] = [int(v[j][i]) for v in self.log]
            if details:
                row.update(scores=[v[3][i].tolist() for v in self.log], initial_read=self.readout[i].tolist(),
                           cache_ms=self.stamps[i].tolist(), pending=[v[7] for v in self.log],
                           start_ns=[v[4]-arrival_ns for v in self.log],
                           sent_ns=[v[5]-arrival_ns for v in self.log],
                           advanced_ns=[v[6]-arrival_ns for v in self.log])
            out.append(row)
        return out


@lru_cache(maxsize=4)
def _offline_frozen(memory, seed):
    return freeze(memory, seed)


@lru_cache(maxsize=48)
def _offline_batch(memory, factory, seed, receipt_tick, available_tick, prediction, mode):
    if prediction not in INTENTS or (available_tick is not None and available_tick < receipt_tick):
        raise ValueError("Bad prediction or receipt schedule")
    batch = Cohort(memory, factory, _offline_frozen(memory, seed), receipt_tick, mode)
    for t in range(HORIZON):
        batch.decide(prediction if t == available_tick else None, observe_clock=False)
    return batch.episodes(details=False)


def replay(memory, factory, *, seed, history, swap, receipt_tick, available_tick, prediction, mode):
    """Regenerate a single branch at a supplied adoption tick. Inputs come from the dev simulator."""
    rows = _offline_batch(memory, factory, seed, receipt_tick, available_tick, prediction, mode)
    row = rows[BRANCHES.index((history, bool(swap)))]
    return {k: list(v) if isinstance(v, list) else v for k, v in row.items()}
