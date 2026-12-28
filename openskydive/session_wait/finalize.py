"""Private wait01 failure reporting, usable on either side of a process boundary.

Callbacks take an immutable prefix and must explicitly confirm their own work.
Recording a failure successfully never changes it into a successful collection.
The last write is verified by the caller, not by the receipt it just wrote.
"""

from dataclasses import dataclass
from sys import exc_info

from .interval import nonnegative, require
from .streams import pin, valid_pin

WORKER = ("collect", "interpreter", "seal", "worker_record")
HOST = ("supervise", "job_record", "summary", "inputs", "host_record")


@dataclass(frozen=True, slots=True)
class Fault:
    """Keep this private. An exception or its stack can contain machine details."""

    phase: str
    kind: str
    message: str
    frames: tuple[tuple[str, int, str], ...]

    def __post_init__(self):
        require(
            type(self.phase) is type(self.kind) is type(self.message) is str
            and self.phase in (*WORKER, *HOST)
            and self.kind
            and type(self.frames) is tuple
            and self.frames
            and all(
                type(r) is tuple
                and len(r) == 3
                and type(r[0]) is type(r[2]) is str
                and nonnegative(r[1])
                for r in self.frames
            ),
            "invalid private exception record",
        )


def _capture(phase, error, tb):
    frames = []
    while tb is not None:
        code = tb.tb_frame.f_code
        frames.append((code.co_filename, tb.tb_lineno or 0, code.co_name))
        tb = tb.tb_next
    try:
        text = str.__str__(str(error))
    except BaseException:
        text = "<exception message unavailable>"
    return Fault(phase, type(error).__qualname__, text, tuple(frames))


@dataclass(frozen=True, slots=True)
class Progress:
    """Only the completed prefix, with failures in occurrence order."""

    role: str
    attempted: tuple[str, ...] = ()
    errors: tuple[Fault, ...] = ()

    def __post_init__(self):
        require(
            type(self.role) is str and self.role in ("worker", "host"), "unknown role"
        )
        require(
            type(self.attempted) is type(self.errors) is tuple
            and self.attempted == self.phases[: len(self.attempted)]
            and all(type(e) is Fault for e in self.errors),
            "skipped or repeated phase",
        )
        failed = tuple(e.phase for e in self.errors)
        require(
            failed == tuple(k for k in self.attempted if k in failed),
            "missing phase or duplicate or reversed error",
        )

    @property
    def phases(self):
        return WORKER if self.role == "worker" else HOST

    @property
    def primary(self):
        return self.errors[0] if self.errors else None

    @property
    def passed(self):
        return self.attempted == self.phases and not self.errors


class Finalizer:
    """Run every required callback once, then propagate the original first error.

    Worker and host own separate instances. The host should check the saved
    worker prefix and Job independently, even when supervision itself failed.
    """

    def __init__(self, role):
        self._report = Progress(role)
        self._started = False

    @property
    def report(self):
        return self._report

    def run(self, **callbacks):
        require(not self._started, "already attempted")
        self._started = True
        phases = self._report.phases
        require(
            set(callbacks) == set(phases) and all(map(callable, callbacks.values())),
            "all handlers required before starting",
        )
        first = None
        for phase in phases:
            prefix = self._report
            errors = prefix.errors
            try:
                require(callbacks[phase](prefix) is True, f"unconfirmed {phase}")
            except BaseException as exc:
                tb = exc_info()[2]
                if first is None:
                    first = exc, tb
                errors = (*errors, _capture(phase, exc, tb))
            self._report = Progress(prefix.role, (*prefix.attempted, phase), errors)
        if first is not None:
            exc, tb = first
            raise BaseException.with_traceback(exc, tb)
        return self._report


@dataclass(frozen=True, slots=True)
class WorkerRecord:
    """Digests of independently checked private records. Missing stays missing."""

    progress: Progress
    start: str
    interpreter: str | None
    final_interpreter: str | None
    series_exit: str | None

    def __post_init__(self):
        require(
            type(self.progress) is Progress
            and self.progress.role == "worker"
            and self.progress.attempted == WORKER[:-1]
            and valid_pin(self.start)
            and all(
                p is None or valid_pin(p)
                for p in (self.interpreter, self.final_interpreter, self.series_exit)
            ),
            "wrong worker prefix or reference",
        )


@dataclass(frozen=True, slots=True)
class WorkerSummary:
    failed: tuple[str, ...]
    interpreter_matches: bool
    exit_matches: bool
    series_exit: str | None
    exit_code: int | None

    def __post_init__(self):
        require(
            type(self.failed) is tuple
            and self.failed == tuple(k for k in WORKER[:-1] if k in self.failed)
            and type(self.interpreter_matches) is type(self.exit_matches) is bool
            and (self.series_exit is None or valid_pin(self.series_exit))
            and (not self.exit_matches or self.series_exit is not None)
            and (self.exit_code is None or type(self.exit_code) is int),
            "invalid worker summary",
        )

    @property
    def primary(self):
        return self.failed[0] if self.failed else None

    @property
    def clean_exit(self):
        return self.exit_code == 0

    @property
    def passed(self):
        return (
            not self.failed
            and self.interpreter_matches
            and self.exit_matches
            and self.clean_exit
        )


def inspect_worker(value, *, start, recorded, observed_exit, exit_code):
    """Check a sealed worker prefix. Job supervision still has to pass separately."""
    require(
        type(value) is WorkerRecord
        and valid_pin(start)
        and value.start == start
        and valid_pin(recorded)
        and pin(value) == recorded
        and (observed_exit is None or valid_pin(observed_exit))
        and (exit_code is None or type(exit_code) is int),
        "missing or unbound worker summary",
    )
    failed = tuple(e.phase for e in value.progress.errors)
    return WorkerSummary(
        failed,
        value.interpreter is not None
        and value.interpreter == value.final_interpreter
        and "interpreter" not in failed,
        observed_exit is not None
        and observed_exit == value.series_exit
        and "seal" not in failed,
        value.series_exit,
        exit_code,
    )
