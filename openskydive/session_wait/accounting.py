"""Independent reconstruction of admission from the original receiver streams.

The caller supplies a separately authenticated session prefix. This checks
chronology and attribution; it cannot certify a Job, a launch or an absence.
"""

from bisect import bisect_right
from dataclasses import dataclass

from .interval import Boundary, Guard, Row, Transcript, nonnegative, require
from .review import Intent, Summary, Witness, review
from .streams import Closing, pin, restore, valid_pin

S = 1_000_000_000
ORDER = ("FC", "FC", "CF", "FC", "CF", "CF", "FC", "FC", "CF", "FC", "CF", "CF")
NAMES = tuple(f"P{i:02d}{a}" for i, order in enumerate(ORDER, 1) for a in order)


@dataclass(frozen=True, slots=True)
class Session:
    """Relative times from an external, verified child receipt and chain append."""

    name: str
    intent: Intent
    receipt: str
    created: int
    resumed: int
    exited: int
    drained: int
    closed: int
    sealed: int

    def __post_init__(self):
        stamps = self.created, self.resumed, self.exited, self.drained, self.closed
        require(
            type(self.name) is str
            and type(self.intent) is Intent
            and valid_pin(self.receipt)
            and all(nonnegative(x) for x in (*stamps, self.sealed))
            and self.intent.written <= self.created <= self.resumed
            and self.resumed + 10 * S <= self.exited <= self.drained
            and self.drained <= self.closed <= self.sealed
            and self.closed - self.created <= 45 * S,
            "invalid session timing",
        )


@dataclass(frozen=True, slots=True)
class Evidence:
    closing: Closing
    intents: tuple[Intent, ...]
    sessions: tuple[Session, ...]
    transcripts: tuple[Transcript, ...]

    def __post_init__(self):
        require(type(self.closing) is Closing, "invalid receiver seal")
        for items, kind in (
            (self.intents, Intent),
            (self.sessions, Session),
            (self.transcripts, Transcript),
        ):
            require(
                type(items) is tuple and all(type(v) is kind for v in items),
                "invalid admission evidence",
            )
        n = len(self.sessions)
        require(
            n <= len(self.intents) <= min(n + 1, 24)
            and len(self.transcripts) == min(n, 23)
            and len({s.receipt for s in self.sessions}) == n,
            "ambiguous session prefix, wait count or receipt",
        )


@dataclass(frozen=True, slots=True)
class Shadow:
    """The two points at which the historical suffix was recorded."""

    index: int
    transition: str
    exit_pass: bool
    probe_delay_ns: int | None
    probe_span_ns: int | None
    probe_pass: bool | None


@dataclass(frozen=True, slots=True)
class Start:
    index: int
    to_create_ns: int
    to_resume_ns: int
    observations_to_resume: int


@dataclass(frozen=True, slots=True)
class Account:
    outcome: str
    cold_checks: int
    joint_ns: int | None
    first_stop: tuple[str, ...]
    starts: tuple[Start, ...]
    shadows: tuple[Shadow, ...]
    first_failed_probe: int | None
    durations: Summary


def _screen(samples, checks):
    """Derive flags from raw numbers. The old suffix excludes a row after a gap."""
    board = tuple(
        Row(
            r.at,
            r.serial,
            r.busy <= 15,
            r.free >= 20480,
            r.free >= 12288 and r.temperature < 85,
        )
        for r in samples
    )
    times = tuple(r.at for r in board)
    spans = []
    first = None
    for i, row in enumerate(board):
        if not (row.light and row.space and row.healthy) or (
            i > 0 and row.at - times[i - 1] > 3 * S
        ):
            first = None
        elif first is None:
            first = row.at
        spans.append(row.at - first if first is not None else None)
    previous = 0
    for c in checks:
        require(
            previous <= c.at and c.cursor == bisect_right(times, c.at),
            "wrong visible row count or overlapping checks",
        )
        previous = c.at if c.written is None else c.written
        if c.written is not None:
            require(
                c.cursor == bisect_right(times, c.written),
                "row entered during registration",
            )
        if c.old_pass is not None:
            span = spans[c.cursor - 1]
            passed = (
                span is not None
                and span >= 30 * S
                and c.at - times[c.cursor - 1] <= 3 * S
            )
            require(
                c.old_ns == span and c.old_pass is passed,
                "different historical shadow duration or verdict",
            )
    return board, times, spans


def _cold(checks, board, spans):
    n = consecutive = last = total = 0
    admitted = None
    for c in checks:
        if c.phase != "cold":
            break
        n += 1
        dt, idle, ticks = c.cpu
        total += dt
        sample = board[c.cursor - 1]
        require(
            admitted is None
            and c.index == n
            and last < c.at <= 180 * S
            and abs(total - c.at) <= 3 * S
            and c.at - sample.at <= 3 * S
            and sample.healthy,
            "unbound or repeated initial screen",
        )
        last = c.at
        if 900_000_000 <= dt <= 1_250_000_000 and 100 * (ticks - idle) <= 35 * ticks:
            consecutive += 1
        else:
            consecutive = 0
        span = spans[c.cursor - 1]
        if consecutive >= 15 and span is not None and span >= 30 * S:
            admitted = c
    require(n, "missing initial CPU checks")
    return n, admitted


def _healthy(board, previous, current):
    return (
        previous.at < current.at
        and current.at - board[current.cursor - 1].at <= 3 * S
        and all(
            board[j].healthy and board[j].at - board[j - 1].at <= 3 * S
            for j in range(previous.cursor, current.cursor)
        )
    )


def _first(opening, joint, check, board):
    require(check.phase == "first" and check.at > joint.at, "missing first recheck")
    reasons = list(check.faults)
    if not _healthy(board, joint, check):
        reasons.append("continuity")
    if not check.old_pass:
        reasons.append("cold")
    if check.at >= opening.before:
        reasons.append("outer_limit")
    require(
        (check.written is None) == bool(reasons),
        "wrong initial intent",
    )
    if check.written is not None:
        if check.written >= opening.before:
            reasons.append("late_outer_limit")
        if check.written - board[check.cursor - 1].at > 3 * S:
            reasons.append("late_gap")
    return tuple(reasons)


def _guards(index, checks, pos):
    """No probe is possible when a row itself ends the wait before the first guard."""
    guards = []
    probe = None
    while pos < len(checks) and checks[pos].phase in ("probe", "watch", "register"):
        c = checks[pos]
        require(
            c.index == index
            and (c.phase == "probe") == (probe is None)
            and (not guards or not guards[-1].register),
            "missing, repeated or misplaced probe or registration",
        )
        if c.phase == "probe":
            probe = c
        guards.append(Guard(c.at, c.cursor, c.phase == "register", c.faults, c.written))
        pos += 1
    return pos, probe, tuple(guards)


def _claimed(evidence, index):
    return evidence.intents[index] if index < len(evidence.intents) else None


def _session(evidence, index, registration, exit_check, board, times):
    job = evidence.sessions[index]
    require(
        registration is not None
        and registration.phase == ("first" if index == 0 else "register")
        and registration.written is not None
        and job.name == NAMES[index]
        and job.intent == _claimed(evidence, index)
        and exit_check.phase == "exit"
        and exit_check.index == index
        and exit_check.previous == job.receipt
        and job.sealed <= exit_check.at
        and _healthy(board, registration, exit_check),
        "missing admission, receipt, drain, continuous monitoring or exit",
    )
    return Start(
        index,
        job.created - job.intent.written,
        job.resumed - job.intent.written,
        bisect_right(times, job.resumed) - registration.cursor,
    )


def _prefix(opening, evidence, board, times, checks, pos, joint):
    """Rebuild all independent witnesses from original checks and receipt claims."""
    sessions, close = evidence.sessions, evidence.closing
    if joint is None:
        require(
            pos == len(checks)
            and not (sessions or evidence.intents)
            and (close.stopping + S > 180 * S or pos == 180),
            "continued or prematurely ended initial admission",
        )
        return (), (), (), ("cold_limit",)
    require(pos < len(checks), "missing first launch check")
    registration = checks[pos]
    pos += 1
    reasons = _first(opening, joint, registration, board)
    initial = None
    if registration.written is not None:
        initial = Intent(
            0,
            opening.manifest,
            registration.cursor,
            registration.at,
            registration.written,
        )
    require(
        _claimed(evidence, 0) == initial and not (reasons and sessions),
        "unbound initial registration or session after refusal",
    )
    starts, witnesses, shadows = [], [], []
    for i, session in enumerate(sessions):
        require(pos < len(checks), "missing session exit")
        end = checks[pos]
        pos += 1
        starts.append(_session(evidence, i, registration, end, board, times))
        if i == 23:
            require(pos < len(checks), "missing series finish")
            last = checks[pos]
            pos += 1
            require(
                last.phase == "finish"
                and _healthy(board, end, last)
                and abs(last.cpu[0] - (last.at - joint.at)) <= 3 * S,
                "different finish time or monitoring gap",
            )
            break
        b = Boundary(i + 1, session.receipt, end.at, end.cursor, opening.before)
        pos, probe, guards = _guards(i + 1, checks, pos)
        registration = checks[pos - 1] if guards and guards[-1].register else None
        witnesses.append(Witness(b, guards, _claimed(evidence, i + 1)))
        shadows.append(
            Shadow(
                i + 1,
                NAMES[i][-1] + NAMES[i + 1][-1],
                end.old_pass,
                probe.at - end.at if probe else None,
                probe.old_ns if probe else None,
                probe.old_pass if probe else None,
            )
        )
    require(pos == len(checks), "extra or unclaimed monitor check")
    return tuple(starts), tuple(witnesses), tuple(shadows), reasons


def reconcile(opening, evidence, board_bytes, check_bytes, *, opened, closed, sealed):
    """The three pins must precede review. Never derive trust from the input blobs."""
    require(
        type(evidence) is Evidence and valid_pin(sealed) and pin(evidence) == sealed,
        "changed external record of sessions, intents or decisions",
    )
    close = evidence.closing
    samples, checks = restore(
        opening, close, board_bytes, check_bytes, opened=opened, closed=closed
    )
    require(
        opening.manifest not in {s.receipt for s in evidence.sessions},
        "manifest reused as session receipt",
    )
    board, times, spans = _screen(samples, checks)
    n, joint = _cold(checks, board, spans)
    starts, witnesses, shadows, reasons = _prefix(
        opening, evidence, board, times, checks, n, joint
    )
    durations = review(board, witnesses, evidence.transcripts, start=0, end=close.ended)
    require(
        all(
            wait is not None and wait.accepted
            for wait in durations.waits[: max(0, len(starts) - 1)]
        ),
        "session after failed handoff",
    )
    terminal = durations.waits[len(witnesses) - 1] if witnesses else None
    if terminal is not None:
        require(
            witnesses[-1].boundary.at + terminal.elapsed_ns <= close.stopping,
            "wait ended after shutdown began",
        )
    if joint is None:
        outcome = "cold_limit"
    elif reasons:
        outcome = "first_stop"
    elif terminal is not None and not terminal.accepted:
        outcome = "handoff_stop"
    elif len(starts) != 24:
        outcome = "child_incomplete"
    else:
        outcome = "finish"
    require(
        outcome == close.outcome and (outcome != "finish" or close.ended <= 2700 * S),
        "different terminal condition or incomplete series",
    )
    return Account(
        outcome,
        n,
        joint.at if joint else None,
        reasons,
        starts,
        shadows,
        next((s.index for s in shadows if s.probe_pass is False), None),
        durations,
    )
