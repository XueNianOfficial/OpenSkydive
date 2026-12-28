"""Read one owned sampler. No command, device query or process creation here."""

from dataclasses import dataclass
from math import isfinite
from re import fullmatch
from threading import Event, Thread
from traceback import format_exception

from .control import Control
from .interval import require

MAX_LINE = 512
# subprocess.Popen.terminate() uses exit code 1 on Windows. This is a
# necessary consistency check, not proof against a coincident natural exit.
STOP_STATUS = 1


def reading(raw):
    require(
        type(raw) is bytes and 0 < len(raw) < MAX_LINE and raw.endswith(b"\n"),
        "missing, excessive or torn sampler output",
    )
    contents = raw.removesuffix(b"\n").removesuffix(b"\r")
    fields = contents.split(b",")
    require(
        len(fields) == 5
        and all(fullmatch(rb"[ \t]*[0-9]+(?:\.[0-9]+)?[ \t]*", s) for s in fields),
        "unexpected sampler schema",
    )
    values = tuple(map(float, fields))
    require(
        all(map(isfinite, values))
        and values[0] <= 100
        and 0 < values[1] + values[2] < float("inf"),
        "invalid whole-board values",
    )
    return values


@dataclass(frozen=True, slots=True)
class Shutdown:
    alive: bool
    stop_requested: bool
    status: int | None
    joined: bool
    eof: bool
    pipe_closed: bool
    errors: tuple[tuple[str, str], ...]

    def __post_init__(self):
        require(
            all(
                type(item) is bool
                for item in (
                    self.alive,
                    self.stop_requested,
                    self.joined,
                    self.eof,
                    self.pipe_closed,
                )
            )
            and (self.status is None or type(self.status) is int)
            and type(self.errors) is tuple
            and all(
                type(item) is tuple
                and len(item) == 2
                and all(type(part) is str and part for part in item)
                for item in self.errors
            ),
            "invalid sampler shutdown record",
        )

    @property
    def complete(self):
        return (
            self.alive
            and self.stop_requested
            and self.status == STOP_STATUS
            and self.joined
            and self.eof
            and self.pipe_closed
            and not self.errors
        )


class Pump:
    """Own the lifetime of an already spawned monitor subprocess and its pipe.

    This sampler is the only subprocess explicitly stopped on a normal path.
    Session Jobs must reach natural zero independently. The outer Job bounds a
    failed monitor, including failure to join its daemon receiver.
    """

    def __init__(self, process):
        self.process = process
        self._stop = Event()
        self._eof = False
        self._error = None
        self._started = self._closed = False
        self._control = self._thread = None
        self.failure_line = None
        self.shutdown = None
        self.capture = None

    def alive(self):
        return (
            self._started
            and not self._stop.is_set()
            and self._thread.is_alive()
            and self._error is None
            and self.process.poll() is None
        )

    def start(self, control, *, thread=Thread):
        require(
            self._control is None
            and not self._closed
            and type(control) is Control
            and self.process.stdout is not None,
            "missing sampler or repeated monitor",
        )
        self._control = control
        self._thread = thread(target=self._receive, name="wait01 receiver", daemon=True)
        self._thread.start()
        self._started = True

    def _receive(self):
        raw = None
        try:
            while True:
                raw = self.process.stdout.readline(MAX_LINE)
                if raw == b"":
                    self._eof = True
                    require(self._stop.is_set(), "sampler closed before requested stop")
                    return
                self._control.receive(reading(raw))
                raw = None
        except BaseException as exc:
            self.failure_line = raw.hex() if type(raw) is bytes else None
            self._error = exc
            self._control.broken(exc)

    def close(self):
        """Attempt each cleanup independently. Never block on closing a live reader."""
        require(not self._closed, "monitor already closed")
        self._closed = True
        errors = []

        def attempt(key, callback):
            try:
                return callback()
            except BaseException as exc:
                errors.append((key, exc))
                return None

        if self._error is not None:
            errors.append(("receiver", self._error))
        if self._control is not None:
            attempt("stop", self._control.stop)
        active = attempt("poll", lambda: self.process.poll() is None)
        self._stop.set()
        requested = False
        if active:
            before = len(errors)
            attempt("terminate_sampler", self.process.terminate)
            requested = before == len(errors)
        status = attempt("wait_sampler", lambda: self.process.wait(timeout=5))
        if self._thread is not None:
            attempt("join", lambda: self._thread.join(timeout=5))
        joined = (
            self._started and attempt("thread_state", self._thread.is_alive) is False
        )
        if self._error is not None and not any(k == "receiver" for k, _ in errors):
            errors.append(("receiver", self._error))
        pipe_closed = False
        if (joined or self._thread is None) and self.process.stdout is not None:
            attempt("close_pipe", self.process.stdout.close)
            pipe_closed = (
                attempt("pipe_state", lambda: self.process.stdout.closed) is True
            )
        if self._control is not None and joined:
            self.capture = attempt(
                "capture",
                lambda: self._control.close(
                    reaped=type(status) is int,
                    joined=joined,
                    clean=requested
                    and status == STOP_STATUS
                    and self._eof
                    and pipe_closed
                    and not errors,
                ),
            )
        self.shutdown = Shutdown(
            active is True,
            requested,
            status,
            joined,
            self._eof,
            pipe_closed,
            tuple((key, "".join(format_exception(exc))) for key, exc in errors),
        )
        if errors:
            raise errors[0][1]
        require(
            self.shutdown.complete
            and self.capture is not None
            and self.capture.evidence.closing.outcome != "error"
            and self.capture.evidence.closing.sampler_alive_at_stop
            and self.capture.evidence.closing.receiver_clean,
            "incomplete monitor shutdown",
        )
        return self.capture
