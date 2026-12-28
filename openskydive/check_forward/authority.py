"""Serialize actual insertion and final state exchange, independently of loop progress."""

import threading
from collections import deque
from dataclasses import dataclass
from time import perf_counter_ns, sleep

from . import require
from .plan import Instruction, Release, anchored


@dataclass(frozen=True, slots=True)
class Arrival:
    item: Release
    wake: int
    inserted: int
    serial: int


@dataclass(frozen=True, slots=True)
class Owner:
    request: int
    version: int
    close: int


@dataclass(frozen=True, slots=True)
class Permission:
    at: int
    finished: int
    request: int
    owner: int
    version: int
    latest: int
    close: int
    stopped: bool
    reasons: tuple[str, ...]

    @property
    def ok(self):
        return not self.reasons


class Mailbox:
    """The clock is shared. Only the sender holds the timetable of future requests."""

    def __init__(self, clock=perf_counter_ns):
        self.now = clock
        self._lock = threading.Lock()
        self._pending = deque()
        self._latest = -1
        self._close = None
        self._serial = 0
        self._stopped = False

    def put(self, item, wake):
        """Only called by the sender. No callback, I/O or model work in this lock."""
        with self._lock:
            require(not self._stopped, "closed mailbox")
            require(type(item) is Release and item.due <= wake, "early release")
            if item.kind == "request":
                msg = item.value
                require(
                    type(msg) is Instruction
                    and msg.request == self._latest + 1
                    and msg.request // 2 == item.slot
                    and item.due < msg.close,
                    "invalid release identity",
                )
            inserted = self.now()
            require(wake <= inserted, "reversed release clock")
            arrival = Arrival(item, wake, inserted, self._serial)
            self._pending.append(arrival)
            if item.kind == "request":
                self._latest, self._close = msg.request, msg.close
            self._serial += 1
            return arrival

    def take(self):
        with self._lock:
            return self._pending.popleft() if self._pending else None

    def stop(self):
        with self._lock:
            self._stopped = True

    def check(self, owner, version, *, exchange=None):
        """exchange is solely a synchronous publication of already prepared state."""
        with self._lock:
            at = self.now()
            reasons = []
            if owner.request != self._latest:
                reasons.append("superseded")
            elif owner.request < 0 or owner.close != self._close:
                reasons.append("identity")
            if owner.version != version:
                reasons.append("obsolete")
            if at + 1 >= owner.close:
                reasons.append("closed")
            if self._stopped:
                reasons.append("stopped")
            if not reasons and exchange is not None:
                exchange()
            return Permission(
                at,
                self.now(),
                owner.request,
                owner.version,
                version,
                self._latest,
                owner.close,
                self._stopped,
                tuple(reasons),
            )


class Sender:
    """One independent thread. Only an abort can interrupt a scheduled release."""

    def __init__(self, inbox, agenda, notify):
        self._inbox = inbox
        self._agenda = agenda
        self._notify = notify
        self._abort = threading.Event()
        self._ready = threading.Event()
        self._armed = threading.Event()
        self.ready_at = None
        self._thread = threading.Thread(target=self._run, name="force01-sender")
        self.deliveries = []
        self.error = None

    def start(self):
        self._thread.start()
        require(self._ready.wait(1) and self.ready_at is not None, "sender not ready")

    def arm(self, t0):
        require(
            self._ready.is_set() and not self._armed.is_set(),
            "invalid sender activation",
        )
        self._agenda = tuple(anchored(self._agenda, t0))
        self._armed.set()

    def _run(self):
        try:
            self.ready_at = self._inbox.now()
            self._ready.set()
            require(self._armed.wait(2), "sender did not receive one fixed origin")
            for item in self._agenda:
                while not self._abort.is_set():
                    wake = self._inbox.now()
                    if wake >= item.due:
                        break
                    remaining = (item.due - wake) / 1_000_000_000
                    if remaining > 0.024:
                        self._abort.wait(remaining - 0.020)
                    else:
                        # Use Python's Windows high-resolution sleep for the last
                        # interval. Never spin or change the system timer period.
                        sleep(remaining)
                if self._abort.is_set():
                    return
                arrival = self._inbox.put(item, wake)
                notified = self._inbox.now()
                try:
                    self._notify()
                finally:
                    # Loop receipt can race even the beginning of this callback
                    # when it is already draining a prior batch.
                    self.deliveries.append((arrival, notified, self._inbox.now()))
        except BaseException as exc:  # noqa: BLE001 - finish() propagates sender failures
            self.error = exc
            self._inbox.stop()
            self._notify()

    def finish(self, abort=False):
        if abort:
            self._inbox.stop()
            self._abort.set()
            self._armed.set()
        if self._thread.ident is not None:
            self._thread.join(timeout=1)
        require(not self._thread.is_alive(), "sender did not stop")
        if self.error is not None:
            raise self.error
        require(abort or len(self.deliveries) == len(self._agenda), "missing releases")
