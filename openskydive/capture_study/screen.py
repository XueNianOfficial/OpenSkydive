"""Reconstruct the read-only screen used before requesting a capture slot.

Only relative clocks and three threshold flags enter the public evidence.
The independent in-process cold gate starts its own clock after launch.
"""

from decimal import Decimal
from math import isfinite

from ..paired.evidence import require

SECOND = 1_000_000_000
MINIMUM = 120 * SECOND
MAX_GAP = 2 * SECOND


def project(samples):
    values = []
    for row in samples:
        require(
            type(row) is list
            and len(row) == 4
            and all(type(v) in (int, float) and isfinite(v) and v >= 0 for v in row)
            and row[1] <= 100,
            "invalid screen sample",
        )
        at, busy, free, temp = row
        t = Decimal(str(at)) * SECOND
        require(t == int(t), "invalid screen clock resolution")
        values.append([int(t), busy > 15, free < 24576, temp >= 80])
    return values


def summarize(rows):
    """One-based inclusive indices; a gap breaks a streak and drops its last sample."""
    require(type(rows) is list and len(rows) >= 2, "missing screen series")
    previous = first = longest = reached = None
    high = low = hot = gaps = usable = max_gap = best = 0
    for i, row in enumerate(rows, 1):
        require(
            type(row) is list
            and len(row) == 4
            and type(row[0]) is int
            and row[0] >= 0
            and (previous is None or row[0] > previous)
            and all(type(b) is bool for b in row[1:]),
            "invalid screen time or flags",
        )
        t, busy, short, warm = row
        gap = t - previous if previous is not None else 0
        max_gap = max(max_gap, gap)
        high += busy
        low += short
        hot += warm
        reset = first is not None and gap > MAX_GAP
        gaps += reset
        if busy or short or warm or reset:
            first = None
        else:
            usable += 1
            if first is None:
                first = i
            length = t - rows[first - 1][0]
            if longest is None or length > best:
                best, longest = length, [first, i]
            if reached is None and length >= MINIMUM:
                reached = i
        previous = t
    return {
        "samples": len(rows),
        "high_utilization": high,
        "low_free": low,
        "high_temperature": hot,
        "gap_resets": gaps,
        "max_gap_ns": max_gap,
        "usable": usable,
        "longest_range": longest,
        "longest_ns": best,
        "first_eligible": reached,
        "final_streak": len(rows) - first + 1 if first is not None else 0,
    }


def completed(rows, *, limit_seconds=1800):
    """Reject truncated logs, data after stopping, and late eligibility."""
    stats = summarize(rows)
    require(
        type(limit_seconds) is int and 120 <= limit_seconds <= 7200,
        "invalid passive limit",
    )
    limit = limit_seconds * SECOND
    at = stats["first_eligible"]
    require(
        rows[-2][0] <= limit
        and (
            (at == len(rows) and rows[-1][0] <= limit)
            or (at is None and rows[-1][0] > limit)
        ),
        "screen ended outside its stopping rule",
    )
    return stats
