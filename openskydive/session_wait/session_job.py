"""Single child supervision for wait01. The caller supplies an owned Job adapter.

No process API or CLI here. Monotonic deadlines start at issuance. Always
attempt cleanup, preserving the first failure even if later operations fail.
"""

from datetime import timedelta
from traceback import format_exception

from ..check_forward.chain import utc
from ..check_forward.job import LIMITS, anchor_matches
from ..check_forward.store import fingerprint
from .authorization import CHILD, FINISH
from .interval import SECOND, nonnegative, require

MS = SECOND // 1000
POLL = SECOND // 5
COUNTERS = {
    "before",
    "after",
    "total",
    "active",
    "terminated",
    "user",
    "kernel",
    "faults",
}


class _Clock:
    def __init__(self, adapter, ticket, receipt):
        self._adapter = adapter
        self._last = receipt["ticket_at"]
        self._previous = None
        self.stop = ticket["issued"] + CHILD * SECOND
        self.cutoff = self.stop - FINISH * SECOND
        self.until = utc(ticket["stop"])
        self.last_wall = self.until - timedelta(seconds=CHILD)
        require(
            set(receipt)
            == {"name", "index", "ticket", "start", "stop", "directory_at", "ticket_at"}
            and receipt["name"] == ticket["name"]
            and nonnegative(receipt["index"])
            and receipt["index"] == ticket["index"]
            and receipt["ticket"] == fingerprint(ticket)
            and receipt["stop"] == ticket["stop"]
            and receipt["start"] == self.last_wall.isoformat()
            and nonnegative(receipt["directory_at"])
            and nonnegative(self._last)
            and ticket["issued"] <= receipt["directory_at"] <= self._last,
            "unbound ticket before Job setup",
        )

    def now(self):
        at = self._adapter.now()
        require(nonnegative(at) and at >= self._last, "reversed child clock")
        self._last = at
        return at

    def remaining(self):
        wall = self._adapter.wall()
        require(
            wall.utcoffset() == timedelta(0) and self.last_wall <= wall,
            "reversed or unzoned UTC clock",
        )
        self.last_wall = wall
        remaining = self.until - wall - timedelta(seconds=FINISH)
        ns = (remaining.days * 86400 + remaining.seconds) * SECOND
        ns += remaining.microseconds * 1000
        return min(self.cutoff - self.now(), ns)

    def measured(self, row, *, cleanup=False):
        """A device reading must fit between actual calls to the same clock."""
        require(
            type(row) is dict
            and row.keys() == COUNTERS
            and all(map(nonnegative, row.values()))
            and row["active"] <= row["total"],
            "invalid Job counters",
        )
        require(
            self._last <= row["before"] <= row["after"] <= self.now(),
            "reversed or future Job sample",
        )
        if cleanup:
            return
        require(row["terminated"] == 0, "unexpected Job termination")
        prior = self._previous
        if prior is not None:
            require(
                prior["total"] - prior["active"] <= row["total"] - row["active"]
                and all(prior[k] <= row[k] for k in ("total", "user", "kernel")),
                "regressed Job accounting",
            )
        self._previous = row.copy()

    def reachable(self, t0):
        before = self.now()
        left = self.remaining()
        return self._last < t0 and left > t0 + 10 * SECOND - before


def _drain(device, record, clock, healthy):
    while True:
        row = device.account()
        record["drain"].append(row)
        clock.measured(row, cleanup=healthy is None)
        if not row["active"]:
            record["final"] = row
            return
        if healthy is not None:
            require(healthy() is True, "lost monitor during drain")
            left = clock.remaining()
        else:
            left = clock.stop - clock.now()
        require(left > 0, "descendants remain active")
        device.pause(min(10 * MS, left))


def _exited(device, clock, receipt):
    receipt["exited"] = clock.now()
    receipt["status"] = device.status()


def _finish_process(device, clock, receipt, attempt):
    """On failure only. Never attach to or enumerate an external process."""
    if not device.has_process or "final" in receipt:
        return
    if "exited" not in receipt and attempt("poll_root", device.wait, 0) is True:
        attempt("root_status", _exited, device, clock, receipt)
    if receipt["member"]:
        state = attempt("cleanup_sample", device.account)
        receipt["cleanup_sample"] = state
        if (
            type(state) is not dict
            or not nonnegative(state.get("active"))
            or state["active"] != 0
        ):
            receipt["forced_exit"] = True
            attempt("terminate_job", device.terminate_job)
        attempt("cleanup_drain", _drain, device, receipt, clock, None)
    elif "exited" not in receipt:
        # Even a failed status query must leave a cleanup path for a suspended
        # root that was never assigned. No child other than our own can enter.
        receipt["forced_exit"] = True
        attempt("terminate_suspended", device.terminate_suspended)
    require(device.wait(2500), "root did not exit during cleanup")
    if "exited" not in receipt:
        _exited(device, clock, receipt)


def _endpoints(device, receipt, clock, healthy, t0):
    """Wake for health checks during long sleeps. Account immediately at each target."""
    for target in (t0, t0 + 10 * SECOND):
        while (remaining := target - clock.now()) > 0:
            if remaining > POLL:
                require(
                    healthy() is True and clock.remaining() > 0 and not device.wait(0),
                    "lost supervision during fixed interval",
                )
                remaining = target - clock.now()
            if remaining > 0:
                device.pause(min(POLL, remaining))
        sample = device.account()
        receipt["samples"].append(sample)
        clock.measured(sample)
        require(
            sample["total"] >= 2 and sample["active"] >= 1 and not device.wait(0),
            "child left the Job before a CPU endpoint",
        )
        require(
            healthy() is True and clock.remaining() > 0,
            "lost supervision at CPU endpoint",
        )


def _child(device, ticket, receipt, healthy, clock):
    require(
        healthy() is True and clock.remaining() > 15 * SECOND,
        "insufficient child time or health",
    )
    device.start()
    require(
        healthy() is True and clock.remaining() > 15 * SECOND,
        "insufficient budget or lost health before creation",
    )
    receipt["created"] = clock.now()
    pid = device.create()
    receipt["pid"] = pid
    receipt["suspended"] = clock.now()
    device.attach()
    receipt["member"] = True
    receipt["assigned"] = clock.now()
    initial = device.account()
    receipt["initial"] = initial
    clock.measured(initial)
    receipt["created_ticks"] = device.creation_ticks()
    require(
        nonnegative(pid)
        and 0 < pid != ticket["parent"]
        and nonnegative(receipt["created_ticks"])
        and 0 < receipt["created_ticks"] < 2**64
        and initial["total"] == initial["active"] == 1
        and initial["kernel"] == initial["user"] == 0
        and healthy() is True
        and clock.remaining() > 15 * SECOND,
        "invalid suspended root or late assignment",
    )
    result = device.resume()
    require(type(result) is int and result == 1, "invalid primary thread state")
    receipt["resumed"] = clock.now()
    while (anchor := device.anchor()) is None:
        require(
            healthy() is True and clock.remaining() > 10 * SECOND,
            "missing published clock or unhealthy monitor",
        )
        require(not device.wait(10), "child exited during setup")
    t0 = receipt["t0"] = anchor["t0"]
    require(
        anchor_matches(anchor, ticket, receipt, ticket["parent"])
        and nonnegative(t0)
        and healthy() is True
        and clock.reachable(t0),
        "late, mismatched or unreachable CPU anchor",
    )
    _endpoints(device, receipt, clock, healthy, t0)
    while True:
        left = clock.remaining()
        require(left > 0 and healthy() is True, "late or unhealthy exit")
        if device.wait(min(200, max(1, left // MS))):
            break
    _exited(device, clock, receipt)
    _drain(device, receipt, clock, healthy)
    final = receipt["final"]
    left = clock.remaining()
    receipt["drained_utc"] = clock.last_wall.isoformat()
    require(
        type(receipt["status"]) is int
        and receipt["status"] == 0
        and final["active"] == 0
        and final["total"] >= 2
        and final["terminated"] == 0
        and final["after"] < clock.cutoff
        and left > 0
        and healthy() is True
        and clock.remaining() > 0,
        "unsuccessful, late or unverified child exit",
    )


def run_owned(device, ticket, receipt, healthy):
    """Capture start, suspended return, assignment, both CPU samples and all closes."""
    require(
        not device.has_process
        and "created" not in receipt
        and "closed" not in receipt
        and nonnegative(ticket["issued"]),
        "previously used session or adapter",
    )
    clock = _Clock(device, ticket, receipt)
    receipt.update(
        limits=LIMITS,
        member=False,
        forced_exit=False,
        samples=[],
        drain=[],
        closed=False,
    )
    errors = []

    def attempt(name, function, *args):
        try:
            return function(*args)
        except BaseException as exc:
            errors.append((name, exc))
            return None

    attempt("session", _child, device, ticket, receipt, healthy, clock)
    if errors:
        attempt("cleanup", _finish_process, device, clock, receipt, attempt)
    previous = len(errors)
    for kind in ("job", "thread", "process"):
        attempt("close_" + kind, device.close, kind)
    receipt["closed"] = len(errors) == previous
    if receipt["closed"]:
        try:
            receipt["closed_at"] = clock.now()
            left = clock.remaining() + FINISH * SECOND
            receipt["closed_utc"] = clock.last_wall.isoformat()
            require(
                left > 0,
                "child handles closed after the hard limit",
            )
        except BaseException as exc:
            errors.append(("closed_at", exc))
    if errors:
        receipt["job_errors"] = [
            [name, "".join(format_exception(error))] for name, error in errors
        ]
        raise errors[0][1]
