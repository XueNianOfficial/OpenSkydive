"""Research-only downstream work accounting; never controls a capture or action."""

import asyncio
from collections import Counter, deque
from copy import deepcopy
from dataclasses import dataclass, field
from math import isfinite

from ..studio.capture import drain_worker


class _ScopeOwner:
    """Process-local routing identity; copying a receipt keeps its origin."""

    __slots__ = ()

    def __deepcopy__(self, memo):
        return self


@dataclass(frozen=True)
class Scope:
    serial: int
    epoch: int
    generation: int
    goal: str
    _owner: _ScopeOwner | None = field(default=None, repr=False)


@dataclass(frozen=True)
class Proposal:
    scope: Scope
    delivery: int
    source: int
    cached: bool
    kind: str
    xy: tuple | None
    score: float


@dataclass(frozen=True)
class Disposition:
    index: int
    status: str
    eligible: bool = False  # ALL comparator may handle the completed route.
    forward: bool = False  # EDGE comparator may handle it.


def proposal_from_wake(scope, wake):
    """Copy an actual completed wake with its captured origin scope.

    The pulse wake itself has no epoch or owner token. The caller must bind
    the original subscription scope, not substitute a later current scope.
    This routing guard cannot authenticate arbitrary or relabelled evidence.
    """
    d = wake["decision"]
    actual = Scope(scope.serial, scope.epoch, wake["generation"], d["goal"], scope._owner)
    return Proposal(
        actual,
        wake["seq"],
        wake["source"],
        wake["read"]["cached"],
        d["kind"],
        tuple(d["xy"]) if d["xy"] is not None else None,
        d["score"],
    )


def _scope_ok(scope):
    return (
        isinstance(scope, Scope)
        and type(scope._owner) is _ScopeOwner
        and type(scope.serial) is type(scope.epoch) is type(scope.generation) is int
        and scope.serial > 0
        and scope.epoch > 0
        and scope.generation >= 0
        and type(scope.goal) is str
        and bool(scope.goal)
    )


def _number(value):
    if type(value) not in (int, float):
        return False
    try:
        return isfinite(value)
    except OverflowError:
        return False


def _valid(event):
    return (
        _scope_ok(event.scope)
        and type(event.delivery) is type(event.source) is int
        and 0 < event.source <= event.delivery
        and type(event.cached) is bool
        and event.cached == (event.source < event.delivery)
        and type(event.kind) is str
        and event.kind in ("open", "page", "missing")
        and _number(event.score)
        and 0 <= event.score <= 1
        and (
            (event.kind == "missing" and event.xy is None)
            or (
                event.kind != "missing"
                and type(event.xy) is tuple
                and len(event.xy) == 2
                and all(_number(v) and v >= 0 for v in event.xy)
            )
        )
    )


class SourceEdgeShadow:
    """One bounded active source plus a separate append-only raw disposition log.

    A scope is explicitly opened; changing a goal/epoch/generation is not
    inferred from an arriving proposal. The ledger does not authenticate that
    scope, establish freshness, or authorize any action.
    """

    def __init__(self):
        self._owner = _ScopeOwner()
        self.scope = None
        self.closed = False
        self.raw = []
        self.dispositions = []
        self.scopes = []
        self._delivery = 0
        self._source = 0
        self._signature = None
        self._tainted = False
        self.terminal = None

    def __copy__(self):
        raise TypeError("a live shadow owner cannot be copied")

    def __deepcopy__(self, memo):
        raise TypeError("a live shadow owner cannot be copied")

    def begin(self, epoch, generation, goal):
        if self.closed:
            raise ValueError("shadow already closed")
        scope = Scope(len(self.scopes) + 1, epoch, generation, goal, self._owner)
        if not _scope_ok(scope):
            raise ValueError("invalid shadow scope")
        if self.scope is not None and (
            epoch < self.scope.epoch or generation < self.scope.generation
        ):
            raise ValueError("regressing shadow scope")
        self.scope = scope
        self.scopes.append(scope)
        self._delivery = self._source = 0
        self._signature = None
        self._tainted = False
        return scope

    def _record(self, status, eligible=False, forward=False):
        d = Disposition(len(self.raw), status, eligible, forward)
        self.dispositions.append(d)
        return d

    def offer(self, proposal):
        if not isinstance(proposal, Proposal):
            raise TypeError("expected raw proposal evidence")
        # Freeze a separate copy even for invalid events; never rewrite
        # the caller's original subscriber ledger.
        self.raw.append(deepcopy(proposal))
        if self.closed:
            return self._record("after_close")
        if not _valid(proposal):
            return self._record("invalid")
        if proposal.scope != self.scope:
            return self._record("stale_scope")
        if proposal.delivery <= self._delivery:
            return self._record("delivery_order")
        self._delivery = proposal.delivery
        if proposal.source < self._source:
            return self._record("source_regression")

        missing = proposal.kind == "missing"
        signature = proposal.kind, proposal.xy, proposal.score
        if proposal.source > self._source:
            self._source = proposal.source
            self._signature = signature
            self._tainted = False
            return (
                self._record("missing")
                if missing
                else self._record("first_source", True, True)
            )

        changed = signature != self._signature
        if changed:
            self._tainted = True
            self._signature = signature
        if missing:
            return self._record("missing_conflict" if self._tainted else "missing")
        if self._tainted:
            return self._record("source_conflict" if changed else "tainted_repeat", True, True)
        return self._record("repeat", True, False)

    def close(self, reason="closed"):
        if self.closed:
            raise ValueError("shadow already closed")
        if type(reason) is not str or not reason:
            raise ValueError("invalid terminal reason")
        self.closed = True
        self.terminal = {"reason": reason, "raw_through": len(self.raw)}

    def counts(self):
        statuses = Counter(d.status for d in self.dispositions)
        return {
            "raw": len(self.raw),
            "raw_nonmissing": sum(p.kind != "missing" for p in self.raw),
            "eligible_nonmissing": sum(d.eligible for d in self.dispositions),
            "filtered_nonmissing": sum(d.forward for d in self.dispositions),
            "suppressed": statuses["repeat"],
            "missing": sum(p.kind == "missing" for p in self.raw),
            "conflicts": statuses["source_conflict"] + statuses["missing_conflict"],
            "anomalies": sum(
                statuses[k]
                for k in ("invalid", "stale_scope", "delivery_order", "source_regression", "after_close")
            ),
            "statuses": dict(statuses),
        }


class FakeWorkLane:
    """Bounded cooperative CPU *fake* downstream handler, not an input queue.

    Pending budget includes active work. Every offer is classified, including
    overflow and abandonment. A closing lane drains the active fake handle
    and never starts queued or new work after its close boundary.
    """

    def __init__(self, capacity, gate):
        if type(capacity) is not int or capacity < 1:
            raise ValueError("invalid pending capacity")
        self.capacity = capacity
        self.gate = gate
        self.wake = asyncio.Event()
        self.queue = deque()
        self.active = None
        self.peak_pending = 0
        self.closing = False
        self.worker = None
        self.offered = []
        self.admitted = []
        self.started = []
        self.completed = []
        self.overflow = []
        self.abandoned = []
        self.after_close = []

    @property
    def pending(self):
        return len(self.queue) + int(self.active is not None)

    async def __aenter__(self):
        if self.worker is not None:
            raise ValueError("fake lane already started")
        self.worker = asyncio.create_task(self._run())
        return self

    def offer(self, index):
        if self.worker is None or type(index) is not int or index <= 0:
            raise ValueError("invalid fake work offer")
        self.offered.append(index)
        if self.closing:
            self.after_close.append(index)
            return False
        if self.pending >= self.capacity:
            self.overflow.append(index)
            return False
        self.queue.append(index)
        self.admitted.append(index)
        self.peak_pending = max(self.peak_pending, self.pending)
        self.wake.set()
        return True

    async def _run(self):
        while not self.closing:
            if not self.queue:
                self.wake.clear()
                await self.wake.wait()
                continue
            self.active = self.queue.popleft()
            self.started.append(self.active)
            await self.gate.wait()
            self.completed.append(self.active)
            self.active = None

    async def close(self):
        if self.worker is None:
            raise ValueError("fake lane not started")
        if not self.closing:
            self.closing = True
            self.abandoned.extend(self.queue)
            self.queue.clear()
            self.wake.set()
        await drain_worker(self.worker)

    async def __aexit__(self, *_):
        await self.close()

    def counts(self):
        return {
            "offered": len(self.offered),
            "admitted": len(self.admitted),
            "started": len(self.started),
            "completed": len(self.completed),
            "peak_pending": self.peak_pending,
            "overflow": len(self.overflow),
            "abandoned": len(self.abandoned),
            "after_close": len(self.after_close),
        }