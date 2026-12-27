"""Chronological marking at RGB return (T) and encoder entry (E).

Events contain no image contents, consumer results, cache decisions or future IDs.
The outer get persists across a rejection. Only a real publication changes p.
"""

from dataclasses import dataclass
from itertools import groupby
from operator import attrgetter

STAGES = ("T", "E")
CLASSES = ("idle", "early", "read", "check", "risk", "tie", "closed")
CONDITIONS = ("E/risk", "E/all", "T/risk", "T/all")


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def natural(n):
    return type(n) is int and n >= 0


@dataclass(frozen=True, slots=True)
class Enter:
    at: int
    call: int
    after: int
    minimum: int


@dataclass(frozen=True, slots=True)
class Leave:
    at: int
    call: int


@dataclass(frozen=True, slots=True)
class Real:
    at: int
    seq: int
    start: int


@dataclass(frozen=True, slots=True)
class Close:
    at: int


@dataclass(frozen=True, slots=True)
class Probe:
    at: int
    stage: str
    seq: int
    start: int


@dataclass(frozen=True, slots=True)
class Mark:
    at: int
    category: str
    call: int | None
    prior: int | None

    def selected(self, subset):
        require(subset in ("risk", "all"), "unknown subset")
        return self.category == "risk" or (subset == "all" and self.category == "check")

    def record(self):
        return {
            "at": self.at,
            "category": self.category,
            "call": self.call,
            "prior": self.prior,
        }


class Pending:
    """The entire state used for one decision, before processing same-time events."""

    def __init__(self):
        self.request = None
        self.previous = None
        self.closed = False
        self.count = 0

    def update(self, event):
        require(not self.closed, "event after close")
        if isinstance(event, Enter):
            require(
                self.request is None
                and natural(event.call)
                and event.call == self.count
                and natural(event.minimum)
                and natural(event.after)
                and event.after <= event.at,
                "overlapping, missing or invalid get",
            )
            self.request = event
            self.count += 1
        elif isinstance(event, Leave):
            require(
                self.request is not None
                and natural(event.call)
                and self.request.call == event.call,
                "unmatched exit",
            )
            self.request = None
        elif isinstance(event, Real):
            require(
                self.previous is None or self.previous.seq < event.seq,
                "out-of-order real publication",
            )
            self.previous = event
        else:
            require(isinstance(event, Close) and self.request is None, "bad close")
            self.closed = True

    def classify(self, frame, *, tie, closing):
        if self.closed or closing:
            return "closed"
        if tie:
            return "tie"
        call = self.request
        if call is None:
            return "idle"
        if frame.seq <= call.minimum or frame.start < call.after:
            return "early"
        if not call.minimum:
            return "read"
        p = self.previous
        if p is not None and p.seq <= call.minimum and p.start >= call.after:
            return "risk"
        return "check"

    def mark(self, frame, *, tie, closing):
        return Mark(
            frame.at,
            self.classify(frame, tie=tie, closing=closing),
            self.request.call if self.request else None,
            self.previous.seq if self.previous else None,
        )


def scan(events):
    """Consume a merged stream. A tie shares a clock, never the new state."""
    state = Pending()
    marks = {stage: {} for stage in STAGES}
    last = {stage: 0 for stage in STAGES}
    returned = {}
    prior_clock = -1
    for at, batch in groupby(events, attrgetter("at")):
        require(natural(at) and prior_clock < at, "invalid event clock")
        prior_clock = at
        items = list(batch)
        require(all(natural(item.at) for item in items), "invalid coincident clock")
        changes = [x for x in items if not isinstance(x, Probe)]
        closing = any(isinstance(x, Close) for x in changes)
        for event in items:
            if isinstance(event, (Probe, Real)):
                require(
                    natural(event.seq)
                    and event.seq > 0
                    and natural(event.start)
                    and event.start <= at,
                    "invalid frame",
                )
        probes = [x for x in items if isinstance(x, Probe)]
        for f in sorted(probes, key=lambda p: p.stage != "T"):
            require(f.stage in STAGES and last[f.stage] < f.seq, "misordered probe")
            if f.stage == "T":
                require(
                    f.seq == last["T"] + 1
                    and (f.seq == 1 or f.start >= marks["T"][f.seq - 1].at),
                    "missing or overlapping capture",
                )
                returned[f.seq] = f.start
            else:
                require(returned.get(f.seq) == f.start, "unbound encoder entry")
            last[f.stage] = f.seq
            marks[f.stage][f.seq] = state.mark(f, tie=bool(changes), closing=closing)
        for event in changes:
            if isinstance(event, Real):
                require(returned.get(event.seq) == event.start, "unbound publication")
            state.update(event)
    require(state.closed and returned, "missing close or all frames")
    return marks


def ordered(calls, publications, probes, closing):
    """Preserve read order for touching and zero-length calls."""
    items = []
    for i, (start, end, after, minimum) in enumerate(calls):
        items.extend((Enter(start, i, after, minimum), Leave(end, i)))
    items.extend(publications)
    items.extend(probes)
    items.append(Close(closing))
    require(
        all(
            type(x) in (Enter, Leave, Real, Probe, Close) and natural(x.at)
            for x in items
        ),
        "invalid event or clock",
    )
    return sorted(items, key=attrgetter("at"))
