"""Single-writer record. Authority sees only arrived messages and the current slot."""

from contextlib import contextmanager
from dataclasses import asdict
from decimal import Decimal

from . import MS, require

# At delivery Actor.evidence freezes the capture list. The other six are
# event-loop lists and can grow before VerifiedMemory validates a second time.
VISIBLE = (
    "requests",
    "actions",
    "boundaries",
    "readings",
    "reads",
    "receipts",
    "captures",
)


def ns(ms):
    value = Decimal(str(ms)) * MS
    require(value.is_finite() and value == int(value), "non-integral journal ns")
    return int(value)


class Expired(Exception):
    """An attempted use was blocked before taking effect."""


class Ledger:
    def __init__(self, mailbox):
        self.inbox = mailbox
        self.now = mailbox.now
        self.owner = None
        self.current = 0
        self.events = []
        self.calls = []
        self.entries = []
        self.purpose = None
        self.action = None
        self.boot = True

    def event(self, kind, **fields):
        record = {
            "id": len(self.events),
            "at": self.now(),
            "request": self.owner.request if self.owner else None,
            "kind": kind,
            **fields,
        }
        self.events.append(record)
        return record

    @contextmanager
    def writing(self, owner):
        require(not self.boot and self.owner is None, "overlapping writers")
        self.owner = owner
        self.event("acquire", version=owner.version)
        try:
            yield
        finally:
            self.event("release", version=owner.version)
            self.owner = None

    @contextmanager
    def reading(self, purpose, action=None):
        require(self.purpose is None, "nested read scope")
        self.purpose, self.action = purpose, action
        try:
            yield
        finally:
            self.purpose = self.action = None

    def allowed(self, point, *, exchange=None, **fields):
        require(self.owner is not None and not self.boot, "missing writer identity")
        check = self.inbox.check(self.owner, self.current, exchange=exchange)
        self.event("guard", point=point, permission=asdict(check), **fields)
        return check.ok

    def demand(self, point, **fields):
        if not self.allowed(point, **fields):
            raise Expired(point)


def overlap(start, end, other_start, other_end):
    if None in (start, end, other_start, other_end):
        return None
    require(start <= end and other_start <= other_end, "reversed interval")
    return max(0, min(end, other_end) - max(start, other_start))
