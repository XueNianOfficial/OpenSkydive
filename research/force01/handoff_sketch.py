"""Arithmetic sketch for a future handoff. No clock, process, file or device access."""

from dataclasses import dataclass
from itertools import pairwise

SECOND = 1_000_000_000
FRESH = 3 * SECOND
SPAN = 30 * SECOND
LIMIT = 60 * SECOND


def require(ok):
    if not ok:
        raise ValueError("inconsistent artificial event history")


@dataclass(frozen=True)
class Sample:
    """Host receipt time in ns relative to the previous exit check at zero."""

    at: int
    light: bool = True
    space: bool = True
    healthy: bool = True

    def __post_init__(self):
        require(
            type(self.at) is int
            and type(self.light) is type(self.space) is type(self.healthy) is bool
        )

    @property
    def violations(self):
        return tuple(
            kind
            for kind, good in (
                ("busy", self.light),
                ("space", self.space),
                ("health", self.healthy),
            )
            if not good
        )


def legacy(samples):
    """Record what the original interval rule would say at this boundary."""
    first = None
    for i, row in enumerate(samples):
        if row.violations or (i and row.at - samples[i - 1].at > FRESH):
            first = None
        elif first is None:
            first = row.at
    return None if first is None else samples[-1].at - first


@dataclass(frozen=True)
class Observation:
    at: int
    cursor: int
    kind: str
    span: int | None
    qualified_at: int | None
    reasons: tuple[str, ...]
    status: str


class Handoff:
    """A row, a watchdog observation or a proposed registration advances the sketch.

    Callers serialize both row visibility and decisions. A conflicting cursor or
    clock invalidates the history. A stop cannot be withdrawn. Qualification
    permits one final check only and never carries over to a later opportunity.
    """

    def __init__(self, before, *, previous_sealed):
        require(
            type(before) is tuple
            and before
            and all(type(p) is Sample and p.at <= 0 for p in before)
            and all(a.at < b.at for a, b in pairwise(before))
            and type(previous_sealed) is bool
        )
        self.initial_span = legacy(before)
        self.interval_met = self.initial_span is not None and self.initial_span >= SPAN
        self._last = before[-1].at
        self._first = None
        self._qualified = None
        self._history = []
        self._cursor = len(before)
        reasons = tuple(
            reason
            for reason, failed in (
                ("seal", not previous_sealed),
                ("gap", self._last < -FRESH),
                ("health", not before[-1].healthy),
            )
            if failed
        )
        self._record(0, "boundary", reasons, "stop" if reasons else "wait")

    @property
    def history(self):
        return tuple(self._history)

    def _record(self, at, kind, reasons, status):
        span = None if self._first is None else self._last - self._first
        item = Observation(
            at, self._cursor, kind, span, self._qualified, reasons, status
        )
        self._history.append(item)
        return item

    def _step(self, at, kind, cursor, conditions, row):
        prev = self._history[-1]
        require(prev.status in {"wait", "ready"})
        require(type(at) is int and type(cursor) is int and type(conditions) is bool)
        # No zero-time rows can be appended after the exit check; each clock
        # observation describes the complete prefix through its timestamp.
        if (
            at < prev.at
            or (row is not None and at == prev.at)
            or cursor != self._cursor + int(row is not None)
        ):
            return self._record(at, kind, ("history",), "stop")
        hard = tuple(
            name
            for name, failure in (
                ("timeout", at >= LIMIT),
                ("gap", at - self._last > FRESH),
                ("conditions", not conditions),
                ("premature", kind == "commit" and self._qualified is None),
            )
            if failure
        )
        bad = ()
        if row is not None:
            self._last = at
            self._cursor = cursor
            bad = row.violations
            if bad or hard:
                self._first = None
            elif self._first is None:
                self._first = at
            if bad and self._qualified is not None:
                hard += ("lost",)
        if hard or "health" in bad:
            return self._record(at, kind, hard + bad, "stop")
        if (
            self._qualified is None
            and self._first is not None
            and self._last - self._first >= SPAN
        ):
            self._qualified = at
        status = "wait" if self._qualified is None else "ready"
        if kind == "commit":
            status = "accepted"
        return self._record(at, kind, bad, status)

    def receive(self, row, cursor):
        require(type(row) is Sample)
        return self._step(row.at, "row", cursor, True, row)

    def check(self, at, cursor, *, conditions, commit=False):
        require(type(commit) is bool)
        kind = "commit" if commit else "watch"
        return self._step(at, kind, cursor, conditions, None)
