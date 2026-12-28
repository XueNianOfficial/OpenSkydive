"""Private receiver records for wait01. No device, file, clock or process access.

The producer numbers events before interpretation. The outer supervisor must
retain the opening and closing fingerprints independently of the two streams.
"""

from dataclasses import asdict, dataclass
from hashlib import sha256
from json import dumps, loads
from math import isfinite
from re import fullmatch

from .interval import FAULTS, SECOND, nonnegative, require

PLAN = "ae045d8830db8e11b9e3a4ab3859f7cf37391f9a7ed578ef8870c52b7b7ad78c"
FORMAT = "openskydive.session_wait.receiver.v1"
TIMES = ("cold", "first", "exit", "probe", "watch", "register", "finish")
OUTCOMES = ("cold_limit", "first_stop", "child_incomplete", "handoff_stop", "finish")


def line(value):
    return (
        dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n"
    ).encode("ascii")


def pin(value):
    return sha256(line(asdict(value))).hexdigest()


def valid_pin(value):
    return type(value) is str and fullmatch("[a-f0-9]{64}", value) is not None


def positive(value):
    return nonnegative(value) and value > 0


@dataclass(frozen=True, slots=True)
class Opening:
    """The manifest binds the independently checked working tree, booking and order.

    All event times are relative to origin. `before` is the exclusive outer
    bound for recording a new intent, after reserving time for the child.
    """

    manifest: str
    origin: int
    before: int
    schedule: str = PLAN
    study: str = "wait01"
    format: str = FORMAT

    def __post_init__(self):
        require(
            valid_pin(self.manifest)
            and nonnegative(self.origin)
            and positive(self.before)
            and self.before <= 2700 * SECOND
            and self.schedule == PLAN
            and self.study == "wait01"
            and self.format == FORMAT,
            "different study, schedule or monitor anchor",
        )


@dataclass(frozen=True, slots=True)
class Sample:
    serial: int
    at: int
    busy: float
    used: float
    free: float
    temperature: float
    power: float

    def __post_init__(self):
        values = self.busy, self.used, self.free, self.temperature, self.power
        require(
            positive(self.serial)
            and nonnegative(self.at)
            and all(type(v) is float and isfinite(v) and v >= 0 for v in values)
            and self.busy <= 100
            and self.used + self.free > 0
            and isfinite(self.used + self.free),
            "invalid original board observation",
        )


@dataclass(frozen=True, slots=True)
class Check:
    """Original guard, separate from the decision log. Index is zero-based for jobs."""

    serial: int
    at: int
    cursor: int
    phase: str
    index: int
    cpu: tuple[int, int, int] | None = None
    previous: str | None = None
    old_ns: int | None = None
    old_pass: bool | None = None
    faults: tuple[str, ...] = ()
    written: int | None = None

    def __post_init__(self):
        k = self.phase
        require(
            positive(self.serial)
            and nonnegative(self.at)
            and positive(self.cursor)
            and type(k) is str
            and k in TIMES
            and nonnegative(self.index),
            "invalid monitor check",
        )
        if k == "cold":
            require(1 <= self.index <= 180, "invalid initial check number")
        elif k in ("first", "finish"):
            require(self.index == 0, "invalid outer check index")
        else:
            require(int(k != "exit") <= self.index <= 23, "invalid session index")

        if k in ("cold", "finish"):
            require(
                type(self.cpu) is tuple
                and len(self.cpu) == 3
                and all(nonnegative(v) for v in self.cpu)
                and self.cpu[0] > 0
                and self.cpu[1] <= self.cpu[2]
                and self.cpu[2] > 0,
                "invalid CPU interval",
            )
        else:
            require(self.cpu is None, "unexpected CPU interval")
        require(
            valid_pin(self.previous) if k == "exit" else self.previous is None,
            "unbound session receipt",
        )
        if k in ("first", "exit", "probe"):
            require(
                (self.old_ns is None or nonnegative(self.old_ns))
                and type(self.old_pass) is bool,
                "missing original verdict",
            )
        else:
            require(self.old_ns is self.old_pass is None, "unexpected old verdict")
        require(
            type(self.faults) is tuple
            and all(type(s) is str for s in self.faults)
            and self.faults == tuple(s for s in FAULTS if s in self.faults)
            and (not self.faults or k in ("first", "probe", "watch", "register")),
            "invalid fault list",
        )
        if self.written is not None:
            require(
                k in ("first", "register")
                and not self.faults
                and nonnegative(self.written)
                and self.written >= self.at,
                "unexpected intent append",
            )


@dataclass(frozen=True, slots=True)
class Stamp:
    channel: str
    count: int
    size: int
    first_ns: int | None
    last_ns: int | None
    sha256: str

    def __post_init__(self):
        require(
            self.channel in ("board", "checks")
            and nonnegative(self.count)
            and nonnegative(self.size)
            and valid_pin(self.sha256),
            "invalid stream stamp",
        )
        if self.count:
            require(
                nonnegative(self.first_ns)
                and nonnegative(self.last_ns)
                and self.first_ns <= self.last_ns
                and self.size > 0,
                "incomplete stream endpoints",
            )
        else:
            require(
                self.first_ns is self.last_ns is None and self.size == 0,
                "nonempty endpoints without records",
            )


@dataclass(frozen=True, slots=True)
class Closing:
    """Capture the terminal condition, including the receiver's own final count."""

    opening: str
    board: Stamp
    checks: Stamp
    outcome: str
    stopping: int
    ended: int
    sampler_alive_at_stop: bool
    sampler_reaped: bool
    receiver_joined: bool
    receiver_clean: bool

    def __post_init__(self):
        require(
            valid_pin(self.opening)
            and type(self.board) is type(self.checks) is Stamp
            and self.board.channel == "board"
            and self.checks.channel == "checks"
            and self.outcome in (*OUTCOMES, "error")
            and nonnegative(self.stopping)
            and nonnegative(self.ended)
            and self.stopping <= self.ended
            and all(
                type(v) is bool
                for v in (
                    self.sampler_alive_at_stop,
                    self.sampler_reaped,
                    self.receiver_joined,
                    self.receiver_clean,
                )
            ),
            "invalid receiver closure",
        )


class Recorder:
    """Commit original bytes incrementally before handing an observation to policy.

    Use one instance per channel under the same caller-owned lock. `send` must
    return the number of bytes accepted. A failed append poisons this instance.
    """

    def __init__(self, channel, send):
        require(channel in ("board", "checks") and callable(send), "wrong sink")
        self._channel = channel
        self._record = Sample if channel == "board" else Check
        self._send = send
        self._count = self._size = 0
        self._first = self._last = None
        self._digest = sha256()
        self._open = True

    @property
    def count(self):
        return self._count

    def append(self, record):
        require(self._open, "failed or closed receiver")
        self._open = False
        require(
            type(record) is self._record
            and record.serial == self._count + 1
            and (
                self._last is None
                or record.at > self._last
                or (self._record is Check and record.at == self._last)
            ),
            "skipped, duplicate or reversed input",
        )
        raw = line(asdict(record))
        self._digest.update(raw)
        self._size += len(raw)
        self._count += 1
        if self._count == 1:
            self._first = record.at
        self._last = record.at
        n = self._send(raw)
        require(type(n) is int and n == len(raw), "incomplete receiver write")
        self._open = True

    def close(self):
        require(self._open, "failed or closed receiver")
        self._open = False
        return Stamp(
            self._channel,
            self._count,
            self._size,
            self._first,
            self._last,
            self._digest.hexdigest(),
        )


def _read(raw, stamp, cls):
    require(
        type(raw) is bytes
        and len(raw) == stamp.size
        and sha256(raw).hexdigest() == stamp.sha256
        and raw.endswith(b"\n")
        and raw.count(b"\n") == stamp.count,
        "changed, empty or truncated receiver stream",
    )
    rows = []
    for i, buf in enumerate(raw.splitlines(keepends=True), 1):
        obj = loads(buf)
        require(type(obj) is dict, "invalid record type")
        if cls is Check:
            for key in ("cpu", "faults"):
                if type(obj.get(key)) is list:
                    obj[key] = tuple(obj[key])
        try:
            event = cls(**obj)
        except TypeError as exc:
            raise ValueError("wrong receiver record fields") from exc
        require(
            event.serial == i
            and line(asdict(event)) == buf
            and (
                not rows
                or event.at > rows[-1].at
                or (cls is Check and event.at == rows[-1].at)
            ),
            "noncanonical record, hole or reversed stream",
        )
        rows.append(event)
    require(
        len(rows) == stamp.count
        and (rows[0].at, rows[-1].at) == (stamp.first_ns, stamp.last_ns),
        "receiver endpoints changed",
    )
    return tuple(rows)


def restore(opening, closing, board, checks, *, opened, closed):
    """Recover complete input only. Both pins must come from the external supervisor."""
    require(
        type(opening) is Opening
        and type(closing) is Closing
        and valid_pin(opened)
        and valid_pin(closed)
        and pin(opening) == opened == closing.opening
        and pin(closing) == closed
        and closing.outcome in OUTCOMES
        and closing.sampler_alive_at_stop
        and closing.sampler_reaped
        and closing.receiver_joined
        and closing.receiver_clean,
        "unbound or incomplete receiver lifecycle",
    )
    samples = _read(board, closing.board, Sample)
    records = _read(checks, closing.checks, Check)
    require(
        samples[-1].at <= closing.ended
        and records[-1].at <= closing.stopping
        and all(c.written is None or c.written <= closing.stopping for c in records),
        "event outside receiver lifetime",
    )
    return samples, records
