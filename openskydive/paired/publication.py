"""Optionally timestamp the producer's actual signal and an independent passive read."""

import asyncio
from math import isfinite

from .evidence import require


class Publication(asyncio.Event):
    """Instrument only the existing signal. The producer and its throttling stay intact."""

    def __init__(self, eyes, *, passive=False, lifecycle=False):
        super().__init__()
        require(eyes.worker is None, "install before starting the producer")
        self.eyes = eyes
        self.j = eyes.journal
        self.passive = passive
        self.lifecycle = lifecycle
        self.closing_at = None
        self.last = 0
        self.observed = asyncio.Event()
        self.finished = False

    def set(self):
        super().set()
        if self.lifecycle and self.eyes.closing and self.closing_at is None:
            # DuplexEyes.__aexit__ wakes waiters before draining its worker.
            self.closing_at = self.j.at()
        obs = self.eyes.latest
        if obs is None or obs.frame.seq <= self.last:
            return
        require(
            not self.lifecycle or (not self.eyes.closing and self.closing_at is None),
            "new publication after close",
        )
        row = self.j.readings[-1]
        require(row["seq"] == obs.frame.seq, "publication provenance")
        row["published_at"] = self.j.at()
        if self.lifecycle:
            row["signal_generation"] = self.eyes._fresh_generation
            row["signal_closing"] = self.eyes.closing
        self.last = obs.frame.seq
        if self.passive:
            self.observed.set()

    async def watch(self):
        """Record the latest published prediction, without requesting fresh vision."""
        require(self.passive, "passive consumption is disabled")
        while True:
            await self.observed.wait()
            self.observed.clear()
            latest = self.eyes.latest
            if (
                latest is not None
                and latest.frame.seq == self.last
                and self.j.readings[-1]["seq"] == self.last
                and "observed_at" not in self.j.readings[-1]
            ):
                self.j.readings[-1]["observed_at"] = self.j.at()
            if self.finished:
                return

    def finish(self):
        """Wake a passive watcher after the producer has drained, even on idle shutdown."""
        require(not self.finished, "producer already drained")
        if self.lifecycle:
            require(
                self.closing_at is not None
                and self.eyes.closing
                and self.eyes.worker.done()
                and not self.eyes.worker.cancelled()
                and self.eyes.worker.exception() is None,
                "producer has not drained cleanly",
            )
            latest = self.eyes.latest
            require((latest.frame.seq if latest else 0) == self.last, "unmarked latest")
            discarded = [o["seq"] for o in self.j.readings if "published_at" not in o]
            self.j.producer_end = {
                "closing_at": self.closing_at,
                "drained_at": self.j.at(),
                "generation": self.eyes._fresh_generation,
                "latest": self.last,
                "unpublished": discarded,
            }
        self.finished = True
        self.observed.set()


def _time(value):
    require(type(value) in (int, float) and isfinite(value), "invalid publication time")
    return value


def verify_publications(row, *, passive=False, lifecycle=False):
    """A completed encode can be discarded at close. It never supplies a read."""
    published = {}
    prior = float("-inf")
    earlier_observation = float("-inf")
    end = row.get("producer_end")
    require(("producer_end" in row) == lifecycle, "unexpected lifecycle evidence")
    discarded = []
    generation = 0
    if lifecycle:
        require(
            isinstance(end, dict)
            and row["end"] <= _time(end["closing_at"]) <= _time(end["drained_at"])
            and type(end["generation"]) is int
            and end["generation"] >= 0,
            "invalid producer shutdown",
        )
    for i, r in enumerate(row["readings"]):
        require(
            prior <= r.get("entry", r["start"]) <= r["start"] <= r["end"],
            "publication order",
        )
        if lifecycle:
            require(
                type(r["generation"]) is int
                and -1 <= r["generation"] <= end["generation"],
                "encoding generation beyond shutdown",
            )
        if "published_at" not in r:
            require(
                lifecycle
                and i == len(row["readings"]) - 1
                and r["reason"] != "cache"
                and r["start"] <= end["closing_at"] <= r["end"] <= end["drained_at"]
                and not {
                    "observed_at",
                    "signal_generation",
                    "signal_closing",
                }.intersection(r),
                "missing publication without an in-flight shutdown",
            )
            discarded.append(r["seq"])
            continue
        stamp = _time(r["published_at"])
        require(
            r["end"] <= stamp and earlier_observation <= stamp,
            "publication order",
        )
        require(
            ("signal_generation" in r) == lifecycle
            and ("signal_closing" in r) == lifecycle,
            "unexpected signal metadata",
        )
        if lifecycle:
            current = r["signal_generation"]
            require(
                type(current) is int
                and generation <= current <= end["generation"]
                and r["generation"] <= current
                and r["signal_closing"] is False
                and stamp <= end["closing_at"],
                "invalid signal lifetime",
            )
            generation = current
        if "observed_at" in r:
            require(
                passive and stamp <= _time(r["observed_at"]), "unexpected passive read"
            )
            earlier_observation = r["observed_at"]
        published[r["seq"]] = r
        prior = stamp
    if lifecycle:
        require(
            discarded == end["unpublished"]
            and end["latest"] == max(published, default=0),
            "invalid unpublished result",
        )
    for rd in (*row["reads"], *row["rejects"]):
        r = published.get(rd["seq"])
        require(
            r is not None and r["published_at"] <= rd["end"], "read before publication"
        )
        if lifecycle:
            require(
                not r["signal_closing"]
                and r["signal_generation"] == r["generation"] == rd["generation"]
                and r["source"] == rd["source"]
                and rd["end"] <= end["closing_at"],
                "stale or closing publication used",
            )
