"""Online E/risk state: original outer call, signal and close timestamps only."""

from dataclasses import dataclass, replace

from . import require


@dataclass(frozen=True, slots=True)
class Waiting:
    call: int
    after: int
    minimum: int


@dataclass(frozen=True, slots=True)
class Source:
    seq: int
    start: int


@dataclass(frozen=True, slots=True)
class Snapshot:
    waiting: Waiting | None = None
    prior: Source | None = None
    closed: bool = False

    def classify(self, seq, start, *, closing, tied):
        if self.closed or closing:
            return "closed"
        if tied:
            return "tie"
        q, p = self.waiting, self.prior
        if q is None:
            return "idle"
        if seq <= q.minimum or start < q.after:
            return "early"
        if q.minimum == 0:
            return "read"
        if p is not None and p.seq <= q.minimum and p.start >= q.after:
            return "risk"
        return "check"


class Marker:
    def __init__(self):
        self._at = -1
        self._live = self._prior = Snapshot()
        self._calls = 0

    def _change(self, at, **changes):
        require(
            type(at) is int and at >= self._at and not self._live.closed,
            "bad marker order",
        )
        if at > self._at:
            self._prior = self._live
            self._at = at
        self._live = replace(self._live, **changes)

    def enter(self, at, call, after, minimum):
        require(self._live.waiting is None and call == self._calls, "overlapping read")
        require(0 <= after <= at and minimum >= 0, "invalid boundary")
        self._change(at, waiting=Waiting(call, after, minimum))
        self._calls += 1

    def leave(self, at, call):
        q = self._live.waiting
        require(q is not None and q.call == call, "wrong read exit")
        self._change(at, waiting=None)

    def publish(self, at, seq, start):
        previous = self._live.prior
        require(
            0 <= start <= at and seq > (previous.seq if previous else 0), "bad source"
        )
        self._change(at, prior=Source(seq, start))

    def close(self, at):
        require(self._live.waiting is None, "closing before read drain")
        self._change(at, closed=True)

    def probe(self, at, seq, start):
        require(
            type(at) is int and at >= self._at and 0 <= start <= at and seq > 0,
            "bad entry",
        )
        tied = at == self._at
        state = self._prior if tied else self._live
        return {
            "entry": at,
            "entry_seq": seq,
            "capture_start": start,
            "category": state.classify(
                seq, start, closing=self._live.closed, tied=tied
            ),
            "call": state.waiting.call if state.waiting else None,
            "prior": state.prior.seq if state.prior else None,
        }


def blockers(mark, cache, waiting, owner_current, newest, closing):
    """Separate from the marker: none of these facts are inputs to classification."""
    failures = []
    if mark["category"] != "risk":
        failures.append("unmarked")
    if cache["changed"] is not False:
        failures.append("original_forward")
    if mark["prior"] is None or cache["source"] != mark["prior"]:
        failures.append("source")
    if waiting is None or waiting != mark["call"]:
        failures.append("waiter")
    if not owner_current:
        failures.append("owner")
    if newest != mark["entry_seq"]:
        failures.append("replaced")
    if closing:
        failures.append("closing")
    if cache["encoded"] != cache["fresh"] or mark["capture_start"] < cache["boundary"]:
        failures.append("generation")
    return failures
