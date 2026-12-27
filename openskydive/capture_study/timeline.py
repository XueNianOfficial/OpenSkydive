"""Host timestamps for a single sequential screenshot producer."""

from bisect import bisect_left, bisect_right
from itertools import pairwise

from ..paired.evidence import require
from ..paired.exposure import stamp_ns
from ..transient.report import timing

LIMIT = 30_000_000


class Timeline:
    """Frame IDs start at one. Measure the wait as well as the acquisition."""

    def __init__(self, frames):
        self.start = tuple(stamp_ns(f["start"]) for f in frames)
        self.end = tuple(stamp_ns(f["end"]) for f in frames)
        require(
            frames
            and all(
                type(f["seq"]) is int and f["seq"] == i for i, f in enumerate(frames, 1)
            )
            and all(0 <= s <= t for s, t in zip(self.start, self.end, strict=True))
            and all(t <= s for t, s in zip(self.end[:-1], self.start[1:], strict=True)),
            "expected serial capture in original order",
        )

    def latest(self, at):
        """A tie counts as a return, including an intervening newer frame."""
        return bisect_right(self.end, at)

    def split(self, at):
        """First capture starting at/after a boundary; previous work stays charged."""
        i = bisect_left(self.start, at)
        require(
            0 <= at and i < len(self.start), "no capture starting at or after boundary"
        )
        previous = self.end[i - 1] if i else 0
        remaining = max(0, previous - at)
        wait = self.start[i] - at
        return {
            "seq": i + 1,
            "in_flight": remaining > 0,
            "remaining": remaining,
            "gap": wait - remaining,
            "wait": wait,
            "capture": self.end[i] - self.start[i],
            "return": self.end[i] - at,
        }


def summary(samples):
    require(
        samples
        and all(
            s["remaining"] + s["gap"] == s["wait"]
            and s["wait"] + s["capture"] == s["return"]
            and min(s["remaining"], s["gap"], s["capture"]) >= 0
            and s["in_flight"] is (s["remaining"] > 0)
            for s in samples
        ),
        "incomplete capture split",
    )
    return {
        "n": len(samples),
        "in_flight": sum(s["in_flight"] for s in samples),
        **{
            k: timing([s[k] for s in samples])
            for k in ("remaining", "gap", "wait", "capture", "return")
        },
    }


def proposals(clock, wakes):
    """Filter a full stream online, without boundaries, pixel labels or layout.

    These are diagnostics only. A coordinate change requires a previous open
    proposal for the same goal and generation. A missing route breaks the pair.
    """
    streams = {k: [] for k in ("all", "latest", "moved")}
    previous = None
    for w in wakes:
        d = w["decision"]
        seq, source = w["seq"], w["source"]
        newest = clock.latest(stamp_ns(d["at"]))
        require(
            type(source) is type(seq) is int
            and 1 <= source <= seq <= newest
            and w["read"]["cached"] is (seq != source),
            "inconsistent delivery",
        )
        if d["kind"] != "missing":
            streams["all"].append(w)
        current = None
        if d["kind"] == "open":
            current = (w["generation"], d["goal"], d["xy"])
            if source == seq == newest:
                streams["latest"].append(w)
                if (
                    previous
                    and current[:2] == previous[:2]
                    and current[2] != previous[2]
                ):
                    streams["moved"].append(w)
        previous = current
    require(
        all(
            a["seq"] < b["seq"]
            and stamp_ns(a["decision"]["at"]) <= stamp_ns(b["decision"]["at"])
            for a, b in pairwise(wakes)
        ),
        "out-of-order proposals",
    )
    return streams
