"""Instrument one outer forward per real encode; leave the original pooling and actor intact."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from copy import copy
from hashlib import sha256
from itertools import combinations
from queue import SimpleQueue
from threading import Barrier, local
from time import perf_counter_ns

from torch import nn

from ..paired.evidence import digest, require, write
from ..paired.exposure import stamp_ns
from ..stripe_study import stripes, timing, workers
from ..stripe_study.run import grid_bytes
from .plan import ARMS

ROLE = local()
HELPERS = ("alpha", "beta", "gamma")


class SessionClock:
    """Use the episode's own monotonic origin for all concurrent intervals."""

    def __init__(self):
        self.at = None

    def __call__(self):
        if self.at is None:
            return perf_counter_ns()
        return round(self.at() * 1_000_000)


class PageReader(nn.Module):
    """The normal episode hooks now time a full grid, never an individual stripe."""

    def __init__(self, arm, worker, helpers):
        super().__init__()
        require(arm in ARMS and helpers is not None, "unsupported live Reader")
        self.arm = arm
        self.worker = worker
        self.helpers = helpers
        self.grids = []
        self.traces = None
        self.teams = None

    def wrap(self, vision, journal):
        """Called by online.run.episode immediately before installing outer hooks."""
        require(
            vision.reader is self and self.traces is None and not self.grids,
            "Reader reused across sessions",
        )
        self.worker.clock.at = journal.at
        self.traces = journal.reader_stripes = []
        self.teams = journal.reader_teams = []
        return vision

    def _part(self, x):
        grid, trace = self.worker(x)
        return grid, (getattr(ROLE, "slot", "caller"), trace)

    def forward(self, x):
        require(self.traces is not None, "missing session")
        if self.arm == "H":
            grid, pair = self._part(x)
            parts = [pair]
        else:
            grid, parts = stripes.forward(x, 4, self._part, self.helpers)
        self.teams.append([role for role, _ in parts])
        self.traces.append([trace for _, trace in parts])
        self.grids.append(grid)
        return grid

    def dump(self, directory, session):
        """Hash and save after the actor has finished and the producer has drained."""
        keys = []
        for grid in self.grids:
            raw = grid_bytes(grid)
            key = sha256(raw).hexdigest()
            path = directory / (key + ".f32")
            if not path.exists():
                with path.open("xb") as f:
                    f.write(raw)
            require(digest(path) == key, "different saved grid")
            keys.append(key)
        write(directory / (session + ".json"), keys)
        self.grids.clear()
        self.worker.clock.at = None
        return keys


def adapted(models, arm, worker, helpers):
    """Only the episode-local copy gets a wrapper; Effect and Receipt stay shared."""
    actor = copy(models)
    actor.vision = copy(models.vision)
    reader = PageReader(arm, worker, helpers).eval()
    actor.vision.reader = reader
    return actor, reader


@contextmanager
def helpers():
    """Assign opaque pool-local roles once. A helper may run several short tasks."""
    slots = SimpleQueue()
    for label in HELPERS:
        slots.put(label)

    def initialize():
        ROLE.slot = slots.get_nowait()

    with ThreadPoolExecutor(max_workers=3, initializer=initialize) as executor:
        yield executor


async def probe(worker, executor):
    """Exercise the default asyncio worker and all three real helpers concurrently."""
    barrier = Barrier(4, timeout=10)
    loop = asyncio.get_running_loop()
    futures = [
        loop.run_in_executor(pool, worker.sentinel, barrier)
        for pool in (None, executor, executor, executor)
    ]
    results = await asyncio.gather(*futures, return_exceptions=True)
    for value in results:
        if isinstance(value, BaseException):
            raise value
    require(
        results
        == [
            {"active": [0, 16], "normal": [16, 16], "exception": [16, 16]}
            for _ in range(4)
        ],
        "unexpected worker probe",
    )
    return results


def worker_for(models):
    return workers.Bound(models.vision.reader, SessionClock())


def measured(row, arm, keys):
    """Bind the per-stripe clocks to the original outer hook and non-cache RGB."""
    require(arm in ARMS, "unknown live Reader arm")
    spans = row["timings"]["cpu_reader"]
    traces = row["reader_stripes"]
    records = {}
    prev = 0
    for obs, span, trace, team, key in zip(
        (o for o in row["readings"] if o["reason"] != "cache"),
        spans,
        traces,
        row["reader_teams"],
        keys,
        strict=True,
    ):
        seq = obs["seq"]
        t = [
            stamp_ns(x)
            for x in (
                obs["start"],
                span["start"],
                span["end"],
                obs["end"],
            )
        ]
        require(
            type(seq) is int
            and seq == obs["source"]
            and seq not in records
            and set(span) == {"start", "end"}
            and prev <= t[0] <= t[1] < t[2] <= t[3]
            and type(key) is str
            and len(key) == 64
            and all(c in "0123456789abcdef" for c in key),
            "incorrect outer timing or grid binding",
        )
        prev = t[-1]
        # Project just the real outer interval into the existing union sweep.
        # No synthetic handoff intervals are reported as live measurements.
        partition = timing.segments(
            {
                "arm": arm,
                "workers": trace,
                "times": [t[1]] * 3 + [t[2]] * 3,
            }
        )
        require(
            type(team) is list
            and len(team) == len(trace)
            and team[0] == "caller"
            and all(role in HELPERS for role in team[1:])
            and all(
                team[a] != team[b]
                or trace[a]["end"] <= trace[b]["start"]
                or trace[b]["end"] <= trace[a]["start"]
                for a, b in combinations(range(len(team)), 2)
            ),
            "inconsistent worker roles",
        )
        records[seq] = {
            "grid": key,
            "workers": trace,
            "team": team,
            "before_ns": t[1] - t[0],
            "after_ns": t[3] - t[2],
            "forward_ns": t[2] - t[1],
            "union_ns": partition["model_union"],
            "sum_ns": partition["model_sum"],
            "full_ns": partition["full_width"],
            "cycles": sum(w["cycles"] for w in trace),
        }
    require(records, "missing real Reader calls")
    return records
