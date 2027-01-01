"""Single-question replay of recorded language costs. No scene or truth input."""
from __future__ import annotations

from dataclasses import dataclass, field, replace

from ..revision_memory.time_worker import LABELS as FIRST_LABELS

REPLY_LABELS = ("circle", "square", "hold", "cancel", "unsure")
POLICIES = ("reject", "raw_direct", "agree_direct", "always_ask", "raw_ask", "agree_ask")
CONDITIONS = ("fresh", "expired_before", "expired_during", "no_reply", "wrong_query")
PERIOD_NS = 50_000_000
HORIZON = 40
SCRIPT_MS = (600, 200, 1200)


def _ticks(ns):
    if type(ns) is not int or ns < 0:
        raise ValueError("Expected non-negative integer nanoseconds")
    return (ns + PERIOD_NS - 1) // PERIOD_NS


@dataclass(frozen=True)
class Ticket:
    epoch: int
    query_id: int
    # Distinct episode-local channels may reuse the same epoch and query number.
    _channel: object = field(default_factory=object, repr=False)


class OneQuestion:
    """A separate instance per interaction. Each ticket permits at most one answer."""

    def __init__(self):
        self.epoch = 1
        self._ticket = None
        self._phase = "idle"

    def ask(self) -> Ticket:
        if self._phase != "idle":
            raise RuntimeError("Only one clarification is allowed")
        self._ticket = Ticket(self.epoch, 1)
        self._phase = "open"
        return self._ticket

    def invalidate(self):
        self.epoch += 1
        self._ticket = None
        self._phase = "expired"

    def _matches(self, ticket: Ticket) -> bool:
        return ticket.epoch == self.epoch and self._ticket == ticket

    def receive(self, ticket: Ticket) -> bool:
        if self._phase != "open" or not self._matches(ticket):
            return False
        self._phase = "pending"
        return True

    def consume(self, ticket: Ticket) -> bool:
        if self._phase != "pending" or not self._matches(ticket):
            return False
        self._phase = "consumed"
        return True


def replay(first, reply, policy="agree_ask", condition="fresh", reply_ms=600):
    """Replay a delivered first utterance. Only an active question can expose its reply.

    first contains elapsed_ns, raw and agree. A valid incoming reply exposes elapsed_ns
    on submission, and prediction only at successful adoption. No physical action is
    issued here. The downstream controller must still locate and verify the target.
    """
    if policy not in POLICIES or condition not in CONDITIONS:
        raise ValueError("Unknown dialog policy or timing condition")
    if type(reply_ms) is not int or reply_ms < 0:
        raise ValueError("Expected non-negative integer scripted reply interval")
    question = OneQuestion()
    events = []
    first_tick = _ticks(first["elapsed_ns"])
    result = dict(
        policy=policy, condition=condition, reply_ms=reply_ms, first_tick=first_tick,
        first_choice=None, unsupported=False, asked=False, ask_tick=None, reply_tick=None,
        reply_received=False, reply_submitted=False, reply_ready_tick=None, reply_adopted=False,
        invalidated_tick=None, adopted_tick=None, intent="unsure", status="pending", events=events,
    )

    def event(tick, kind, ticket=None):
        entry = dict(tick=tick, kind=kind, epoch=question.epoch)
        if ticket is not None:
            entry.update(ticket_epoch=ticket.epoch, query_id=ticket.query_id)
        events.append(entry)

    def finish(status, intent="unsure", tick=None):
        result.update(status=status, intent=intent, adopted_tick=tick,
                      pending=status in {"pending", "no_reply", "wrong_query"})
        return result

    event(0, "first_received")
    if first_tick >= HORIZON:
        event(HORIZON, "first_deadline")
        return finish("pending")
    choice = first["agree" if policy.startswith("agree_") else "raw"]
    if choice not in FIRST_LABELS:
        raise ValueError("Invalid T1 choice")
    if policy.startswith("agree_") and choice not in (first["raw"], "unsure"):
        raise ValueError("Agreement can only veto the original choice")
    if policy == "reject":
        choice = "unsure"
    result.update(first_choice=choice, unsupported=choice == "time")
    event(first_tick, "first_available")
    can_act = choice not in {"time", "unsure"}
    should_ask = policy == "always_ask" or (policy in {"raw_ask", "agree_ask"} and not can_act)
    if not should_ask:
        if can_act:
            event(first_tick, "direct_adoption")
            return finish("direct", choice, first_tick)
        event(first_tick, "no_question")
        return finish("not_asked")

    sent = question.ask()
    event(first_tick, "asked", sent)
    result.update(asked=True, ask_tick=first_tick)
    if condition == "no_reply":
        event(HORIZON, "no_reply")
        return finish("no_reply")

    arrive = first_tick + _ticks(reply_ms * 1_000_000)
    if arrive >= HORIZON:
        event(HORIZON, "awaiting_reply_deadline")
        return finish("pending")
    received = replace(sent, query_id=sent.query_id + int(condition == "wrong_query"))
    if condition == "expired_before":
        question.invalidate()
        result["invalidated_tick"] = arrive
        event(arrive, "invalidate")
    result.update(reply_tick=arrive, reply_received=True)
    event(arrive, "reply_received", received)
    if not question.receive(received):
        event(arrive, "rejected_at_receipt", received)
        if received.epoch != question.epoch:
            return finish("expired")
        event(HORIZON, "awaiting_matching_reply_deadline")
        return finish("wrong_query")
    result["reply_submitted"] = True
    event(arrive, "reply_submitted", received)
    elapsed = reply["elapsed_ns"]
    ready = arrive + _ticks(elapsed)
    result["reply_ready_tick"] = ready

    if condition == "expired_during":
        # The external stress schedule uses latency only. It never sees the answer.
        expiration = arrive + _ticks(elapsed // 2)
        if expiration < HORIZON:
            question.invalidate()
            result["invalidated_tick"] = expiration
            event(expiration, "invalidate")
    if ready >= HORIZON:
        event(HORIZON, "reply_deadline")
        return finish("expired" if result["invalidated_tick"] is not None else "pending")
    if not question.consume(received):
        event(ready, "rejected_at_adoption", received)
        return finish("expired")

    prediction = reply["prediction"]
    if prediction not in REPLY_LABELS:
        raise ValueError("Invalid five-way reply")
    result["reply_adopted"] = True
    event(ready, "reply_adopted", received)
    if prediction == "unsure":
        return finish("unresolved")
    return finish("resolved", prediction, ready)
