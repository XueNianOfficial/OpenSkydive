"""One proposed inter-session wait, driven entirely by supplied integer clocks.

The input is a serialized history. A row becomes visible in the same order in
which the caller passes it here. This module owns no monitor, lock or process.
"""

from dataclasses import dataclass
from itertools import pairwise
from re import fullmatch

SECOND = 1_000_000_000
FRESH = 3 * SECOND
SPAN = 30 * SECOND
LIMIT = 60 * SECOND
TRANSITIONS = 23
FAULTS = ("monitor", "seal", "identity", "supervision", "budget")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def nonnegative(value):
    return type(value) is int and value >= 0


def point(at, cursor):
    require(nonnegative(at) and nonnegative(cursor) and cursor > 0, "invalid point")


@dataclass(frozen=True, slots=True)
class Row:
    """Whole-board flags in the original order, with a one-based host cursor."""

    at: int
    cursor: int
    light: bool
    space: bool
    healthy: bool

    def __post_init__(self):
        point(self.at, self.cursor)
        require(
            type(self.light) is type(self.space) is type(self.healthy) is bool,
            "invalid flags",
        )


@dataclass(frozen=True, slots=True)
class Boundary:
    """Previous exit check, independently supplied receipt and outer budget."""

    index: int
    previous: str
    at: int
    cursor: int
    before: int

    def __post_init__(self):
        point(self.at, self.cursor)
        require(
            type(self.index) is int
            and 1 <= self.index <= TRANSITIONS
            and type(self.previous) is str
            and fullmatch("[0-9a-f]{64}", self.previous)
            and nonnegative(self.before),
            "invalid transition or receipt",
        )


@dataclass(frozen=True, slots=True)
class Guard:
    """A watchdog or final check. `written` is the end of an actual intent append.

    A refused check leaves it absent. A late append is retained, then vetoed.
    An indeterminate append cannot provide a verified history.
    """

    at: int
    cursor: int
    register: bool = False
    faults: tuple[str, ...] = ()
    written: int | None = None

    def __post_init__(self):
        point(self.at, self.cursor)
        require(
            type(self.register) is bool
            and type(self.faults) is tuple
            and all(type(k) is str for k in self.faults)
            and self.faults == tuple(k for k in FAULTS if k in self.faults),
            "invalid external conditions",
        )
        if self.written is not None:
            require(
                self.register and nonnegative(self.written) and self.at <= self.written,
                "unbound intent append",
            )


@dataclass(frozen=True, slots=True)
class Decision:
    event: Row | Guard
    span: int | None
    first_ready: int | None
    reasons: tuple[str, ...]
    state: str

    def __post_init__(self):
        require(
            type(self.event) in (Row, Guard)
            and (self.span is None or nonnegative(self.span))
            and (self.first_ready is None or nonnegative(self.first_ready))
            and type(self.reasons) is tuple
            and all(type(k) is str for k in self.reasons)
            and type(self.state) is str
            and self.state in ("wait", "ready", "stop", "accepted"),
            "invalid recorded decision",
        )


@dataclass(frozen=True, slots=True)
class Transcript:
    boundary: Boundary
    old_span: int | None
    decisions: tuple[Decision, ...]

    def __post_init__(self):
        require(
            type(self.boundary) is Boundary
            and (self.old_span is None or nonnegative(self.old_span))
            and type(self.decisions) is tuple
            and self.decisions
            and all(type(d) is Decision for d in self.decisions),
            "invalid transcript",
        )


def old_interval(prefix):
    """Original duration test at the exit boundary, including the gap exclusion."""
    start = None
    previous = None
    for row in prefix:
        gap = previous is not None and row.at - previous > FRESH
        if gap or not (row.light and row.space and row.healthy):
            start = None
        elif start is None:
            start = row.at
        previous = row.at
    return None if start is None else previous - start


class Interval:
    """Consume a single artificial handoff; any contradictory input invalidates it."""

    def __init__(self, boundary, prefix):
        require(
            type(boundary) is Boundary
            and type(prefix) is tuple
            and len(prefix) == boundary.cursor
            and all(type(r) is Row and r.cursor == i for i, r in enumerate(prefix, 1))
            and all(a.at < b.at for a, b in pairwise(prefix))
            and 0 <= boundary.at - prefix[-1].at <= FRESH
            and prefix[-1].healthy,
            "unauditable previous exit",
        )
        self._boundary = boundary
        self._old = old_interval(prefix)
        self._last = prefix[-1]
        self._at = boundary.at
        self._start = None
        self._ready = None
        self._log = []
        self._invalid = False

    def observe(self, event):
        require(not self._invalid, "invalidated history")
        require(
            not self._log or self._log[-1].state in ("wait", "ready"),
            "terminal decision",
        )
        self._invalid = True
        require(type(event) in (Row, Guard), "unknown observation")
        is_row = type(event) is Row
        require(
            (event.at > self._at if is_row else event.at >= self._at)
            and event.cursor == self._last.cursor + int(is_row),
            "clock or cursor conflict",
        )
        faults = []
        if event.at >= self._boundary.at + LIMIT:
            faults.append("timeout")
        if event.at >= self._boundary.before:
            faults.append("outer_limit")
        if event.at - self._last.at > FRESH:
            faults.append("gap")
        self._at = event.at
        if is_row:
            self._last = event
            if not event.healthy:
                faults.append("health")
            if not event.light:
                faults.append("busy")
            if not event.space:
                faults.append("space")
            if not (event.healthy and event.light and event.space) or "gap" in faults:
                self._start = None
                if self._ready is not None:
                    faults.append("lost")
            elif self._start is None:
                self._start = event.at
        else:
            faults.extend(event.faults)
            if event.register and self._ready is None:
                faults.append("premature")
            require(
                (event.written is not None) == (event.register and not faults),
                "missing or unauthorized intent",
            )
            if event.written is not None:
                self._at = event.written
                if event.written >= self._boundary.at + LIMIT:
                    faults.append("late_timeout")
                if event.written >= self._boundary.before:
                    faults.append("late_outer_limit")
                if event.written - self._last.at > FRESH:
                    faults.append("late_gap")

        span = None if self._start is None else self._last.at - self._start
        if any(k not in ("busy", "space") for k in faults):
            state = "stop"
        elif not is_row and event.register:
            state = "accepted"
        else:
            if self._ready is None and span is not None and span >= SPAN:
                self._ready = event.cursor
            state = "wait" if self._ready is None else "ready"
        decision = Decision(event, span, self._ready, tuple(faults), state)
        self._log.append(decision)
        self._invalid = False
        return decision

    def finish(self):
        require(
            not self._invalid
            and self._log
            and self._log[-1].state in ("stop", "accepted"),
            "incomplete decision trail",
        )
        return Transcript(self._boundary, self._old, tuple(self._log))
