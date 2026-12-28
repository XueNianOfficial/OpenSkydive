"""Serialize wait01 board reception, guards, and admission under one lock.

All dependencies are supplied. Nothing here opens a file, starts a sampler or
creates a process. Only the receiver thread can supply board rows. One series
thread owns the other calls. All times use the opening's monotonic origin.
"""

from contextlib import contextmanager
from dataclasses import asdict, dataclass
from hashlib import sha256
from threading import Condition, Lock

from .accounting import NAMES, Evidence, Session
from .initial import LIMIT as COLD_LIMIT
from .initial import MAX_CHECKS, Cpu, Initial, Iteration, inspect_initial
from .interval import (
    FAULTS,
    FRESH,
    LIMIT,
    SECOND,
    SPAN,
    Boundary,
    Guard,
    Interval,
    Row,
    Transcript,
    nonnegative,
    require,
)
from .review import Intent
from .streams import OUTCOMES, Check, Closing, Opening, Recorder, Sample, line, pin


@dataclass(frozen=True, slots=True)
class Capture:
    initial: Initial
    evidence: Evidence
    operations: int
    journal: str


@dataclass(frozen=True, slots=True)
class ExitMark:
    """Facts fixed at a real exit guard, before the next boundary can see a row."""

    opened: str
    initial: Initial | None
    session: Session
    handoff: Transcript | None
    check: Check
    operations: int
    journal: str
    board: str
    checks: str


def _track(send, digest):
    def append(data):
        size = send(data)
        if type(size) is int and size == len(data):
            digest.update(data)
        return size

    return append


class Control:
    """One use only. A torn write or clock contradiction poisons the stream."""

    def __init__(self, opening, *, now, alive, budget, board, checks, journal):
        require(
            type(opening) is Opening
            and all(callable(f) for f in (now, alive, budget, board, checks, journal)),
            "invalid monitor dependencies",
        )
        self.opening = opening
        self._opened = pin(opening)
        self._now, self._alive, self._budget = now, alive, budget
        self._lock = Condition(Lock())
        self._last = None
        self._board_hash, self._checks_hash = sha256(), sha256()
        self._board = Recorder("board", _track(board, self._board_hash))
        self._guards = Recorder("checks", _track(checks, self._checks_hash))
        self._journal = journal
        self._hash = sha256()
        self._ops = 0
        self._rows = []
        self._samples = []
        self._checks = []
        self._start = self._joint = self._loss = None
        self._initial = self._anchor = None
        self._intents = []
        self._sessions = []
        self._transcripts = []
        self._interval = self._boundary = None
        self._ready = False
        self._phase = "new"
        self._error = self._stopping = self._running = None
        self._preempted = None
        self._late_faults = ()
        self._closed = False
        self._record("opening", self._opened)

    def _record(self, key, value):
        entry = line([self._ops + 1, key, value])
        size = self._journal(entry)
        require(type(size) is int and size == len(entry), "incomplete operation write")
        self._hash.update(entry)
        self._ops += 1

    @contextmanager
    def _locked(self, *, receiver=False):
        with self._lock:
            require(not self._closed, "closed monitor")
            if self._error is not None:
                raise ValueError("monitor invalidated") from self._error
            try:
                require(receiver or self._stopping is None, "monitor stopping")
                yield
            except BaseException as exc:
                self._error = exc
                raise
            finally:
                self._lock.notify_all()

    def broken(self, error):
        """A receiver error is sticky, even during drain or after a terminal guard."""
        require(isinstance(error, BaseException), "missing receiver failure")
        with self._lock:
            if self._error is None:
                self._error = error
            self._lock.notify_all()

    @property
    def phase(self):
        with self._lock:
            return "error" if self._error is not None else self._phase

    def diagnostic(self):
        """A partial record for fault reporting. It cannot stand in for a Capture."""
        with self._lock:
            return {
                "phase": self._phase,
                "broken": self._error is not None,
                "closed": self._closed,
                "stopping": self._stopping,
                "board_attempted": self._board.count,
                "received": len(self._samples),
                "checks_attempted": self._guards.count,
                "checks_completed": len(self._checks),
                "operations_completed": self._ops,
                "intents": [asdict(item) for item in self._intents],
                "links": [item.receipt for item in self._sessions],
                "completed_waits": len(self._transcripts),
                "late_validation_faults": self._late_faults,
                "initial_decision": self._initial.reason if self._initial else None,
                "first_post_admission_loss": asdict(self._loss) if self._loss else None,
            }

    def _time(self, *, row=False):
        stamp = self._now()
        require(
            nonnegative(stamp)
            and (
                self._last is None
                or stamp > self._last
                or (not row and stamp == self._last)
            ),
            "clock reversal or row tied with an earlier operation",
        )
        self._last = stamp
        return stamp

    def _notice(self, event):
        result = self._interval.observe(event)
        if type(event) is Row and result.state == "stop":
            # The probe can run on entry. Registration validation cannot start
            # until the preceding prefix has actually qualified.
            if self._phase == "probe":
                self._preempted = "probe"
            elif self._phase == "watch" and self._ready:
                self._preempted = "register"
        self._ready = result.state == "ready"
        if result.state in ("accepted", "stop"):
            self._transcripts.append(self._interval.finish())
            self._interval = None
            self._phase = "admitted" if result.state == "accepted" else "handoff_stop"

    def receive(self, values):
        """Commit the raw sample before interpreting it, even on the drain path."""
        with self._locked(receiver=True):
            at = self._time(row=True)
            item = Sample(self._board.count + 1, at, *values)
            self._board.append(item)
            self._samples.append(item)
            if self._stopping is not None:
                return
            row = Row(
                at,
                item.serial,
                item.busy <= 15,
                item.free >= 20480,
                item.free >= 12288 and item.temperature < 85,
            )
            gap = bool(self._rows) and at - self._rows[-1].at > FRESH
            self._rows.append(row)
            if gap or not (row.healthy and row.light and row.space):
                self._start = None
            elif self._start is None:
                self._start = at
            if (
                self._joint is not None
                and self._loss is None
                and (gap or not row.healthy)
            ):
                self._loss = row
            if self._interval is not None:
                self._notice(row)

    def _old(self, at):
        end = self._rows[-1].at
        span = None if self._start is None else end - self._start
        return {
            "old_ns": span,
            "old_pass": span is not None and span >= SPAN and at - end <= FRESH,
        }

    def _check(self, phase, index, at, **fields):
        if phase in ("first", "probe", "exit"):
            fields.update(self._old(at))
        check = Check(
            self._guards.count + 1, at, len(self._rows), phase, index, **fields
        )
        self._guards.append(check)
        self._checks.append(check)
        return check

    def _continuous(self, at):
        return (
            self._loss is None
            and bool(self._rows)
            and self._rows[-1].healthy
            and 0 <= at - self._rows[-1].at <= FRESH
        )

    def _test(self, step, start, sample, anchor, admitted):
        require(
            type(sample) is Cpu and sample.at >= start + SECOND,
            "CPU anchor precedes requested sleep",
        )
        require(self._alive() is True and self._rows, "cold monitor unavailable")
        at = self._time()
        require(at >= sample.at, "sample from the future")
        delta = sample.delta(anchor)
        self._record("cpu", asdict(sample))
        check = self._check("cold", step, at, cpu=delta)
        if at > COLD_LIMIT:
            reason = "late"
        elif at - self._rows[-1].at > FRESH:
            reason = "stale"
        elif not self._rows[-1].healthy:
            reason = "unhealthy"
        elif self._old(at)["old_pass"] and admitted(
            [list(c.cpu) for c in self._checks]
        ):
            reason = "joint"
        elif step == MAX_CHECKS:
            reason = "exhausted"
        else:
            reason = None
        return check, reason

    def _decision(self, reason, baseline, steps):
        at = self._time()
        cursor = len(self._rows)
        self._record("decision", [reason, at, cursor])
        history = self._initial = Initial(
            self._opened, baseline, tuple(steps), reason, at, cursor
        )
        if reason == "joint":
            self._anchor = steps[-1].sample
            self._joint = self._checks[-1].at
        self._phase = "checking"
        return history, tuple(self._samples), tuple(self._checks)

    def _confirm(self, history, samples, checks):
        """Replay a frozen prefix without blocking the next row or losing a reset."""
        review = inspect_initial(
            history,
            samples,
            checks,
            opened=self._opened,
            recorded=pin(history),
            stopping=history.decided,
        )
        with self._locked():
            require(self._phase == "checking", "initial decision superseded")
            if not review.verified:
                self._phase = "error"
            elif history.reason == "joint":
                self._phase = "first"
            else:
                self._phase = "cold_limit"
        return review

    def admit(self, cpu, sleep, admitted):
        """Read cumulative CPU outside the lock, then use the visible prefix inside."""
        with self._locked():
            require(self._phase == "new", "initial screen already consumed")
            self._phase = "cold"
        baseline = anchor = cpu()
        steps = []
        with self._locked():
            require(type(baseline) is Cpu, "no CPU baseline")
            self._record("baseline", asdict(baseline))
        for index in range(1, MAX_CHECKS + 1):
            with self._locked():
                start = self._time()
                require(start >= anchor.at, "CPU sample after loop entry")
                cursor = len(self._rows)
                enough = start + SECOND <= COLD_LIMIT
                self._record("entry", [index, start, cursor, enough])
                if not enough:
                    steps.append(Iteration(index, start, cursor, False, None, None))
                    reason = "remaining" if start <= COLD_LIMIT else "late"
                    snapshot = self._decision(reason, baseline, steps)
                    break
            sleep(1)
            sample = cpu()
            with self._locked():
                check, reason = self._test(index, start, sample, anchor, admitted)
                steps.append(
                    Iteration(index, start, cursor, True, sample, check.serial)
                )
                anchor = sample
                if reason is not None:
                    snapshot = self._decision(reason, baseline, steps)
                    break
        else:
            raise AssertionError("missing last cold decision")
        return self._confirm(*snapshot)

    def _claim(self, index, at):
        prior = self._sessions[-1].receipt if index else self.opening.manifest
        header = [index, prior, len(self._rows), at]
        require(index == len(self._intents) < len(NAMES), "duplicate intent")
        # The sink commits this header before it returns. The completion time
        # cannot be inside the very append whose duration is being measured.
        self._record("claim", header)
        written = self._time()
        intent = Intent(*header, written)
        self._intents.append(intent)
        self._record("written", asdict(intent))
        return written

    def guard(self, kind, faults=()):
        """Return the next phase. A receiver terminal beats a pending watchdog."""
        with self._locked():
            require(
                type(faults) is tuple
                and faults == tuple(k for k in FAULTS if k in faults),
                "unknown external failure",
            )
            if self._phase == "handoff_stop":
                if faults:
                    # The fatal row owns the decision. A concurrent failed
                    # validation still matters to the outer custody check.
                    require(
                        not self._late_faults
                        and kind in ("probe", "register")
                        and kind == self._preempted
                        and type(self._transcripts[-1].decisions[-1].event) is Row,
                        "unrelated validation after stop",
                    )
                    self._late_faults = faults
                    self._record(
                        "late_validation",
                        [
                            kind,
                            len(self._sessions),
                            self._time(),
                            len(self._rows),
                            faults,
                        ],
                    )
                return self._phase
            require(
                (kind == self._phase and kind in ("first", "probe", "watch"))
                or (self._phase == "watch" and kind == "register" and self._ready),
                "misplaced check",
            )
            problems = set(faults)
            if self._alive() is not True:
                problems.add("monitor")
            if self._budget() is not True:
                problems.add("budget")
            problems = tuple(k for k in FAULTS if k in problems)
            at = self._time()
            can_write = (
                not problems and self._continuous(at) and at < self.opening.before
            )
            first = kind == "first"
            if first:
                require(at > self._joint, "no distinct first recheck")
                can_write = can_write and self._old(at)["old_pass"]
            else:
                can_write = (
                    can_write and kind == "register" and at < self._boundary.at + LIMIT
                )
            index = len(self._sessions)
            written = self._claim(index, at) if can_write else None
            check = self._check(kind, index, at, faults=problems, written=written)
            if first:
                accepted = (
                    written is not None
                    and written < self.opening.before
                    and self._continuous(written)
                )
                self._phase = "admitted" if accepted else "first_stop"
            else:
                self._phase = "watch"
                self._notice(
                    Guard(at, check.cursor, kind == "register", problems, written)
                )
            return self._phase

    def await_row(self):
        """Wait outside a child. Wake on a row, a fault or the next watchdog."""
        with self._locked():
            if self._phase == "handoff_stop":
                return "stop"
            require(self._phase == "watch", "no active handoff")
            if not self._ready:
                last = self._rows[-1].at
                end = min(
                    last + FRESH + 1, self._boundary.at + LIMIT, self.opening.before
                )
                delay = max(0, min(SECOND // 5, end - self._time()))
                if delay:
                    self._lock.wait(delay / SECOND)
                if self._error is not None:
                    raise ValueError("monitor failed during wait") from self._error
            if self._phase == "handoff_stop":
                return "stop"
            return "register" if self._ready else "watch"

    def take(self):
        """Claim one launch opportunity; no later failure permits reuse."""
        with self._locked():
            require(self._phase == "admitted", "no accepted registration")
            live, enough = self._alive() is True, self._budget() is True
            at = self._time()
            intent = self._intents[-1]
            point = [intent.index, at, len(self._rows), live, enough]
            if (
                not live
                or not enough
                or at >= self.opening.before
                or not self._continuous(at)
            ):
                self._phase = "child_incomplete"
                self._record("withheld", point)
                return None
            self._record("take", point)
            self._phase = "active"
            return intent

    def healthy(self):
        """The active Job checks health only; its own load is allowed."""
        with self._locked():
            require(self._phase == "active", "no active session")
            live = self._alive()
            at = self._time()
            if live is not True or not self._continuous(at):
                self._phase = "error"
                self._record("lost", [at, len(self._rows)])
                return False
            return True

    def ended(self, session):
        """Only after the external Job and the recorded chain link were verified."""
        with self._locked():
            index = len(self._sessions)
            require(
                self._phase == "active"
                and type(session) is Session
                and session.intent == self._intents[-1]
                and session.name == NAMES[index]
                and self._alive() is True,
                "different or unverified child",
            )
            at = self._time()
            require(at >= session.sealed and self._continuous(at), "unverified exit")
            self._record("linked", [index, session.receipt, session.sealed])
            self._sessions.append(session)
            check = self._check("exit", index, at, previous=session.receipt)
            mark = ExitMark(
                self._opened,
                self._initial if not index else None,
                session,
                self._transcripts[-1] if index else None,
                check,
                self._ops,
                self._hash.hexdigest(),
                self._board_hash.hexdigest(),
                self._checks_hash.hexdigest(),
            )
            if index + 1 == len(NAMES):
                self._phase = "final"
                return mark
            self._boundary = Boundary(
                index + 1, session.receipt, at, check.cursor, self.opening.before
            )
            self._interval = Interval(self._boundary, tuple(self._rows))
            self._ready = False
            self._phase = "probe"
            return mark

    def finish(self, cpu):
        sample = cpu()
        with self._locked():
            require(
                self._phase == "final"
                and type(sample) is Cpu
                and self._alive() is True,
                "incomplete series",
            )
            at = self._time()
            require(
                self._checks[-1].at <= sample.at <= at
                and at > self._checks[-1].at
                and self._continuous(at),
                "invalid final monitor check",
            )
            self._record("final_cpu", asdict(sample))
            self._check("finish", 0, at, cpu=sample.delta(self._anchor))
            self._phase = "finish"

    def stop(self):
        """Freeze the decision prefix while the sampler is still owned and live."""
        with self._locked():
            self._running = self._alive() is True
            if self._phase == "active":
                self._phase = "child_incomplete"
            if self._phase not in OUTCOMES:
                self._phase = "error"
            self._stopping = self._time()
            if self._phase == "finish" and not self._continuous(self._stopping):
                self._phase = "error"
            self._record("stop", [self._phase, self._stopping, len(self._rows)])

    def close(self, *, reaped, joined, clean):
        """Call only after the last drain row; never infer completion from EOF."""
        with self._locked(receiver=True):
            require(
                self._stopping is not None and self._initial is not None,
                "missing stop or initial history",
            )
            self._closed = True
            end = self._time()
            closing = Closing(
                self._opened,
                self._board.close(),
                self._guards.close(),
                self._phase,
                self._stopping,
                end,
                self._running,
                reaped,
                joined,
                clean,
            )
            self._record("close", pin(closing))
            evidence = Evidence(
                closing,
                tuple(self._intents),
                tuple(self._sessions),
                tuple(self._transcripts),
            )
            return Capture(self._initial, evidence, self._ops, self._hash.hexdigest())
