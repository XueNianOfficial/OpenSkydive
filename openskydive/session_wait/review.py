"""Reconcile artificial handoffs against a separate ledger of host observations.

No calls into the running decision rule. This checks the *supplied* streams.
The parent must authenticate their completeness and verify previous Jobs.
"""

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from itertools import groupby, pairwise

from .interval import Boundary, Guard, Row, Transcript, nonnegative, require


@dataclass(frozen=True, slots=True)
class Intent:
    """Independent copy of an intent, including writes later vetoed."""

    index: int
    previous: str
    cursor: int
    checked: int
    written: int

    def __post_init__(self):
        require(
            all(
                nonnegative(n)
                for n in (self.index, self.cursor, self.checked, self.written)
            )
            and type(self.previous) is str,
            "invalid intent",
        )


@dataclass(frozen=True, slots=True)
class Witness:
    """Facts obtained outside the handoff transcript for one reached boundary."""

    boundary: Boundary
    guards: tuple[Guard, ...]
    intent: Intent | None

    def __post_init__(self):
        require(
            type(self.boundary) is Boundary
            and type(self.guards) is tuple
            and all(type(g) is Guard for g in self.guards)
            and (self.intent is None or type(self.intent) is Intent),
            "invalid witness",
        )


@dataclass(frozen=True, slots=True)
class Wait:
    """Durations relative to the exit check. Cursors refer to the host stream."""

    index: int
    old_span_ns: int | None
    observations: int
    resets: tuple[tuple[int, tuple[str, ...]], ...]
    ready_cursor: int | None
    before_run_ns: int | None
    qualifying_span_ns: int | None
    to_ready_ns: int | None
    after_ready_ns: int | None
    elapsed_ns: int
    overrun_ns: int
    final_span_ns: int | None
    wrote_intent: bool
    accepted: bool
    reasons: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Summary:
    waits: tuple[Wait | None, ...]
    elapsed_ns: int
    waiting_ns: int
    outside_waits_ns: int


def _breaks(board, i):
    r = board[i]
    tests = (
        ("gap", i > 0 and r.at > board[i - 1].at + 3_000_000_000),
        ("health", not r.healthy),
        ("busy", not r.light),
        ("space", not r.space),
    )
    return tuple(key for key, failed in tests if failed)


def _intervals(board, times, b, stop):
    """Partition the new rows into contiguous runs; locate the first full prefix."""
    start = b.cursor
    while start > 0 and not _breaks(board, start - 1):
        start -= 1
    old = None if start == b.cursor else times[b.cursor - 1] - times[start]
    ready = None
    spans = {b.cursor: None}
    resets = {}
    for good, entries in groupby(
        range(b.cursor, stop), lambda i: not _breaks(board, i)
    ):
        indices = list(entries)
        if not good:
            for i in indices:
                spans[i + 1] = None
                resets[i + 1] = _breaks(board, i)
            continue
        left, right = indices[0], indices[-1] + 1
        for i in indices:
            spans[i + 1] = times[i] - times[left]
        j = bisect_left(times, times[left] + 30_000_000_000, left, right)
        if (
            ready is None
            and j < right
            and times[j] < min(b.at + 60_000_000_000, b.before)
        ):
            ready = j + 1
    return old, spans, resets, ready


def _compare_events(board, times, witness, trace):
    """Every supplied guard sees the whole prefix, including rows at its timestamp."""
    b = witness.boundary
    require(
        trace.boundary == b
        and b.cursor == bisect_right(times, b.at)
        and board[b.cursor - 1].healthy
        and b.at - times[b.cursor - 1] <= 3_000_000_000,
        "different or unverified boundary",
    )
    events = tuple(d.event for d in trace.decisions)
    end = events[-1]
    final = end.written if type(end) is Guard and end.written is not None else end.at
    stop = bisect_right(times, final)
    require(
        events[0].at >= b.at
        and all(a.at <= z.at for a, z in pairwise(events))
        and tuple(e for e in events if type(e) is Row) == board[b.cursor : stop]
        and tuple(e for e in events if type(e) is Guard) == witness.guards,
        "missing, substituted or unordered observation",
    )
    used = b.cursor
    for e in events:
        if type(e) is Row:
            used += 1
        require(e.cursor == used == bisect_right(times, e.at), "wrong visible prefix")
    if type(end) is Guard and end.written is not None:
        require(
            stop == end.cursor
            and witness.intent
            == Intent(b.index, b.previous, stop, end.at, end.written),
            "intent differs or a row entered during registration",
        )
    else:
        require(witness.intent is None, "unclaimed intent")
    return stop, final


def _limits(at, sample, b):
    return tuple(
        reason
        for reason, hit in (
            ("timeout", at - b.at >= 60_000_000_000),
            ("outer_limit", at >= b.before),
            ("gap", at - sample > 3_000_000_000),
        )
        if hit
    )


def _check(witness, trace, board, times):
    b = witness.boundary
    stop, final = _compare_events(board, times, witness, trace)
    old, spans, resets, ready = _intervals(board, times, b, stop)
    require(old == trace.old_span, "different original duration")
    for i, d in enumerate(trace.decisions):
        e = d.event
        first = ready if ready is not None and ready <= e.cursor else None
        last = times[e.cursor - 1]
        reasons = _limits(e.at, last, b)
        registered = False
        if type(e) is Row:
            if e.cursor in resets:
                reasons += resets[e.cursor]
                if first is not None:
                    reasons += ("lost",)
        else:
            reasons += e.faults
            if e.register and first is None:
                reasons += ("premature",)
            registered = e.register and not reasons
            require(registered == (e.written is not None), "intent contradicts check")
            if registered:
                reasons += tuple("late_" + r for r in _limits(e.written, last, b))

        if set(reasons).difference(("busy", "space")):
            expected = "stop"
        elif registered:
            expected = "accepted"
        else:
            expected = "ready" if first is not None else "wait"
        require(
            (d.reasons, d.state, d.first_ready, d.span)
            == (reasons, expected, first, spans[e.cursor])
            and (expected in ("accepted", "stop")) == (i + 1 == len(trace.decisions)),
            "different decision, missed first stop or incomplete wait",
        )

    at = None if ready is None else times[ready - 1]
    span = None if ready is None else spans[ready]
    return Wait(
        index=b.index,
        old_span_ns=old,
        observations=stop - b.cursor,
        resets=tuple(resets.items()),
        ready_cursor=ready,
        before_run_ns=at - span - b.at if at is not None else None,
        qualifying_span_ns=span,
        to_ready_ns=at - b.at if at is not None else None,
        after_ready_ns=final - at if at is not None else None,
        elapsed_ns=final - b.at,
        overrun_ns=max(0, final - min(b.at + 60_000_000_000, b.before)),
        final_span_ns=spans[stop],
        wrote_intent=witness.intent is not None,
        accepted=trace.decisions[-1].state == "accepted",
        reasons=trace.decisions[-1].reasons,
    )


def review(board, witnesses, transcripts, *, start, end):
    """Check all reached transitions. No claim about session completion or effects."""
    require(
        nonnegative(start)
        and nonnegative(end)
        and start <= end
        and type(board) is tuple
        and all(
            type(row) is Row and row.cursor == i and start <= row.at <= end
            for i, row in enumerate(board, 1)
        )
        and all(a.at < z.at for a, z in pairwise(board))
        and type(witnesses) is type(transcripts) is tuple
        and len(witnesses) == len(transcripts) <= 23,
        "invalid series clock, board or transition count",
    )
    times = tuple(row.at for row in board)
    receipts = set()
    waits = []
    previous_end = start
    for i, (external, recorded) in enumerate(
        zip(witnesses, transcripts, strict=True), 1
    ):
        require(
            type(external) is Witness and type(recorded) is Transcript,
            "expected authenticated witness and transcript",
        )
        b = external.boundary
        require(
            b.index == i
            and b.previous not in receipts
            and previous_end <= b.at <= end
            and (not waits or (waits[-1].accepted and b.at > previous_end)),
            "missing exit, duplicate receipt, overlap or continuation after stop",
        )
        wait = _check(external, recorded, board, times)
        previous_end = b.at + wait.elapsed_ns
        require(previous_end <= end, "wait after series exit")
        receipts.add(b.previous)
        waits.append(wait)
    total = sum(w.elapsed_ns for w in waits)
    return Summary(
        tuple(waits) + (None,) * (23 - len(waits)),
        end - start,
        total,
        end - start - total,
    )
