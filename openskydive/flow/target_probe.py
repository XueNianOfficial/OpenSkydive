"""Simulated target-bit requests with a positive service delay. All times in us."""

from collections import defaultdict
from typing import NamedTuple

from .absence_memory import LAG, TAIL, WAIT

SERVICE = 4000
FIRST = LAG - TAIL - SERVICE
RECHECKS = (0, 8000, 16000)


class Decision(NamedTuple):
    kind: str
    at: int | None
    requests: tuple
    check: tuple | None
    candidate: tuple | None
    last: tuple | None


def accelerate(tracks):
    """An additional message per existing source. Keep earlier native arrivals."""
    return [
        sorted(
            [(s, min(t, s + SERVICE)) for s, t in track],
            key=lambda pair: pair[1],
        )
        for track in tracks
    ]


def decide(frames, proposal, stop, read=None):
    """Issue, cancel or retry once. read(draw, action) returns a predicted bit.

    The simulator calls read only at message delivery. Never schedule a retry
    from the scene timeline or use the subsequent command to start a request.
    """
    _, start, now, source, action = proposal
    if not start <= source <= now < stop or not 1 <= action <= 4:
        raise ValueError("invalid proposal")
    due = now + LAG
    cutoff = due - TAIL
    draws = []
    pending = set()
    evidence = defaultdict(list)
    latest = (source, now, True)
    check = candidate = None
    for frame in frames:
        if frame.delivered > due + WAIT + LAG - TAIL:
            break
        if frame.drawn > source:
            evidence[frame.delivered].append(frame)
    ticks = {cutoff, due, due + WAIT, *evidence}
    if read is not None:
        slots = {now + FIRST, *(due + offset for offset in RECHECKS)}
        ticks.update(slots)
        ticks.update(t + SERVICE for t in slots)
    else:
        slots = set()

    def end(kind, at=None):
        return Decision(
            kind, at, tuple(draws), check, candidate, latest if candidate else None
        )

    # A command beats a message, a new request, a timeout or an issue on ties.
    retry_due = None
    for t in sorted(ticks):
        if t >= stop:
            break
        if retry_due is not None and t > retry_due - TAIL:
            break
        incoming = [
            (r.drawn, t, bool(r.visible[action - 1])) for r in evidence.get(t, ())
        ]
        if t in pending:
            draw = t - SERVICE
            incoming.append((draw, t, bool(read(draw, action))))
        for obs in incoming:
            if obs[0] > t:
                raise ValueError("future observation")
            if obs[0] > latest[0]:
                latest = obs
        if t == cutoff:
            check = latest
        if t == due and check[2]:
            return end("dispatch", due)
        if t >= due and candidate is None and latest[0] >= due and latest[2]:
            candidate = latest
            retry_due = t + LAG
        if t in slots and candidate is None:
            draws.append(t)
            pending.add(t + SERVICE)
        if t == due + WAIT and candidate is None:
            return end("timeout")
    if retry_due is None or retry_due >= stop:
        return end("cancel")
    if not latest[2]:
        return end("second_veto")
    return end("retry", retry_due)
