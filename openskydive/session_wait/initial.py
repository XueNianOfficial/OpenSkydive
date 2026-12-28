"""Reconcile the first-admission loop with separate CPU and receiver observations.

All times are integer nanoseconds from the monitor origin. The loop evidence is
recorded when the operations happen. A close time never supplies a missing test
of the loop limit. No device, files, sleep or host clock are used here.
"""

from bisect import bisect_right
from dataclasses import dataclass

from .interval import FRESH, SECOND, SPAN, nonnegative, require
from .streams import Check, Sample, pin, valid_pin

MAX_CHECKS = 180
LIMIT = MAX_CHECKS * SECOND
TERMINALS = ("joint", "remaining", "exhausted", "late", "unhealthy", "stale")


@dataclass(frozen=True, slots=True)
class Cpu:
    """Read time, idle ticks and total ticks from the same system sample."""

    at: int
    idle: int
    total: int

    def __post_init__(self):
        require(
            all(nonnegative(t) for t in (self.at, self.idle, self.total))
            and self.idle <= self.total,
            "invalid cumulative CPU reading",
        )

    def delta(self, before):
        elapsed = self.at - before.at
        idle, ticks = self.idle - before.idle, self.total - before.total
        require(elapsed > 0 and 0 <= idle <= ticks and ticks > 0, "invalid CPU change")
        return elapsed, idle, ticks


@dataclass(frozen=True, slots=True)
class Iteration:
    """One actual pre-sleep decision. An insufficient budget has no later sample."""

    index: int
    at: int
    cursor: int
    sleep: bool
    sample: Cpu | None
    check: int | None

    def __post_init__(self):
        require(
            nonnegative(self.index)
            and 1 <= self.index <= MAX_CHECKS
            and nonnegative(self.at)
            and nonnegative(self.cursor)
            and type(self.sleep) is bool
            and (
                (
                    type(self.sample) is Cpu
                    and nonnegative(self.check)
                    and self.check > 0
                )
                if self.sleep
                else self.sample is self.check is None
            ),
            "incomplete loop record",
        )


@dataclass(frozen=True, slots=True)
class Initial:
    """The terminal decision precedes any request to stop the monitor."""

    opening: str
    baseline: Cpu
    steps: tuple[Iteration, ...]
    reason: str
    decided: int
    cursor: int

    def __post_init__(self):
        require(
            valid_pin(self.opening)
            and type(self.baseline) is Cpu
            and type(self.steps) is tuple
            and 1 <= len(self.steps) <= MAX_CHECKS
            and all(type(s) is Iteration for s in self.steps)
            and type(self.reason) is str
            and self.reason in TERMINALS
            and nonnegative(self.decided)
            and nonnegative(self.cursor),
            "invalid initial admission history",
        )


@dataclass(frozen=True, slots=True)
class Finding:
    at: int
    channel: str
    serial: int
    causes: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class InitialReview:
    reason: str
    checks: int
    decided: int
    last_check: int | None
    first_reset: Finding | None
    first_fatal: Finding | None
    max_entry_gap: int
    max_cpu_gap: int
    max_check_gap: int
    first_stall: Finding | None
    received: int
    visible_at_decision: int
    visible_at_stop: int

    @property
    def verified(self):
        """Only the initial loop. Later health and monitor closure are checked separately."""
        return (
            self.reason in ("joint", "remaining", "exhausted")
            and self.decided <= LIMIT
            and self.first_stall is None
        )


def _readings(board):
    """Recompute the historical suffix including exclusion of the row after a gap."""
    spans, resets, times = [], [], []
    first = None
    for n, row in enumerate(board, 1):
        require(
            type(row) is Sample
            and row.serial == n
            and (not times or row.at > times[-1]),
            "unordered receiver samples",
        )
        causes = tuple(
            code
            for code, hit in (
                ("gap", bool(times) and row.at - times[-1] > FRESH),
                ("health", row.temperature >= 85 or row.free < 12288),
                ("busy", row.busy > 15),
                ("space", row.free < 20480),
            )
            if hit
        )
        times.append(row.at)
        if causes:
            first = None
            resets.append(Finding(row.at, "board", n, causes))
        elif first is None:
            first = row.at
        spans.append(None if first is None else row.at - first)
    return times, spans, resets


def _status(check, sample, span, good):
    if check.at > LIMIT:
        return "late"
    if check.at - sample.at > FRESH:
        return "stale"
    if sample.temperature >= 85 or sample.free < 12288:
        return "unhealthy"
    if good >= 15 and span is not None and span >= SPAN:
        return "joint"
    if check.index == MAX_CHECKS:
        return "exhausted"
    return None


def _first_loss(times, resets, checks, joint, stopping):
    """Find the first bad post-admission row or stale observation, including writes."""
    issues = [
        v
        for v in resets
        if joint < v.at <= stopping and ("gap" in v.causes or "health" in v.causes)
    ]
    for c in checks:
        require(
            joint <= c.at <= stopping
            and c.cursor == bisect_right(times, c.at)
            and (
                c.written is None
                or (
                    c.written <= stopping and c.cursor == bisect_right(times, c.written)
                )
            ),
            "inconsistent post-admission check",
        )
        last = times[c.cursor - 1]
        if c.at - last > FRESH:
            issues.append(Finding(c.at, "checks", c.serial, ("stale",)))
        elif c.written is not None and c.written - last > FRESH:
            issues.append(Finding(c.written, "checks", c.serial, ("late_gap",)))
    final = bisect_right(times, stopping)
    if stopping - times[final - 1] > FRESH:
        issues.append(Finding(stopping, "stopping", final, ("stale",)))
    # Same-time rows precede guards. The stop request comes last.
    return min(issues, key=lambda item: item.at, default=None)


def inspect_initial(history, board, checks, *, opened, recorded, stopping):
    """Check supplied, separately sealed loop observations against receiver records.

    A stall is reported even when an authentic final loop test found too little
    time. Late or unsafe checks are diagnostic only. Post-admission health uses
    every received row through the stop request, excluding the later drain.
    """
    require(
        type(history) is Initial
        and valid_pin(recorded)
        and valid_pin(opened)
        and history.opening == opened
        and pin(history) == recorded
        and nonnegative(stopping)
        and type(board) is type(checks) is tuple
        and board
        and all(type(c) is Check and c.serial == i for i, c in enumerate(checks, 1)),
        "unbound loop or receiver",
    )
    times, spans, resets = _readings(board)
    n = good = 0
    reason = fatal = last = None
    anchor = history.baseline
    end = last_entry = anchor.at
    gaps = {"entry": 0, "cpu": anchor.at, "check": 0}
    stalls = []

    def gap(channel, at, since, index):
        distance = at - since
        gaps[channel] = max(gaps[channel], distance)
        if distance > FRESH:
            stalls.append(Finding(at, channel, index, ("stall",)))

    gap("cpu", anchor.at, 0, 0)
    for i, step in enumerate(history.steps, 1):
        require(
            reason is None
            and step.index == i
            and step.at >= end
            and step.cursor == bisect_right(times, step.at)
            and step.sleep == (step.at + SECOND <= LIMIT),
            "continued, missing or inaccurate loop decision",
        )
        gap("entry", step.at, last_entry, i)
        last_entry = step.at
        if not step.sleep:
            require(i == len(history.steps), "loop continued after refusal")
            reason = "remaining" if step.at <= LIMIT else "late"
            end = step.at
            break
        require(n < len(checks), "missing cold check")
        c = checks[n]
        elapsed, idle, ticks = step.sample.delta(anchor)
        require(
            c.phase == "cold"
            and c.index == i
            and c.serial == step.check
            and step.at + SECOND <= step.sample.at <= c.at
            and c.cursor == bisect_right(times, c.at)
            and c.cpu == (elapsed, idle, ticks),
            "different visible prefix, CPU sample, sleep or check",
        )
        gap("cpu", step.sample.at, anchor.at, i)
        gap("check", c.at, last or 0, i)
        anchor = step.sample
        n += 1
        end = last = c.at
        ok = (
            900_000_000 <= elapsed <= 1_250_000_000
            and 100 * (ticks - idle) <= 35 * ticks
        )
        good = good + 1 if ok else 0
        reason = _status(c, board[c.cursor - 1], spans[c.cursor - 1], good)
        if reason in ("unhealthy", "stale", "late"):
            fatal = Finding(c.at, "checks", n, (reason,))
    require(
        reason == history.reason
        and end <= history.decided <= stopping
        and history.cursor == bisect_right(times, history.decided)
        and (
            n == len(checks)
            or (
                reason == "joint"
                and checks[n].at >= history.decided
                and all(c.phase != "cold" for c in checks[n:])
            )
        ),
        "missing, delayed or different terminal decision",
    )
    gap("check", history.decided, last or 0, n + 1)
    if reason == "joint":
        fatal = _first_loss(times, resets, checks[n:], last, stopping)
    elif reason == "late" and fatal is None:
        fatal = Finding(end, "entry", len(history.steps), ("late",))
    visible = bisect_right(times, stopping)
    return InitialReview(
        reason,
        n,
        history.decided,
        last,
        next((v for v in resets if v.at <= (last or 0)), None),
        fatal,
        gaps["entry"],
        gaps["cpu"],
        gaps["check"],
        min(stalls, key=lambda item: item.at, default=None),
        len(board),
        history.cursor,
        visible,
    )
