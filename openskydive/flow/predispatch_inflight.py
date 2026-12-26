"""Synthetic non-idempotent toggles with an old click past handoff.

Times are simulated milliseconds. A trusted terminal receipt here certifies
that the previous attempt has settled AND the presentation barrier has passed.
Ordinary input delivery does not provide that guarantee. New writes always
succeed immediately. B is assumed to have no interaction with A. Controls
sharing focus, modal state, layout or shortcuts would need a joint barrier.
"""

from dataclasses import dataclass
from itertools import product
from statistics import median

DELAYS = {"epoch": 0, "wait32": 32, "wait160": 160}
MODES = (*DELAYS, "global", "control")
LAGS = (8, 32, 128)
RECEIPTS = ("trusted", "missing", "duplicate")
LIMIT = 160
LATE = 192
# Identical observation schedule for every lag, outcome, receipt and policy.
FRAMES = (0, 4, 8, 9, 16, 32, 33, 64, 128, 129, LIMIT)


@dataclass(frozen=True)
class Ticket:
    epoch: int
    control: str
    action: str


OLD = Ticket(1, "A", "old")
TOGGLE = Ticket(2, "A", "ensure-on")
OTHER = Ticket(2, "B", "independent")


@dataclass(frozen=True)
class Terminal:
    ticket: Ticket
    rendered: int


class Controller:
    """One pending ticket from epoch 1, two goals from epoch 2."""

    def __init__(self, mode):
        if mode not in MODES:
            raise ValueError("unknown policy")
        self.mode = mode
        self.current = 2
        self.terminal = None
        self.decided = None
        self.other = None
        self.now = -1

    def _advance(self, now):
        if type(now) is not int or not self.now <= now <= LIMIT or now < 0:
            raise ValueError("invalid event clock")
        self.now = now

    def receive(self, now, receipt):
        self._advance(now)
        if receipt.ticket != OLD or self.terminal is not None:
            return False
        if not 0 <= receipt.rendered <= now:
            raise ValueError("receipt from the future")
        # Record history only. This cannot authorize or restore an epoch.
        self.terminal = receipt
        return True

    def observe(self, now, source, visible_on):
        self._advance(now)
        if not 0 <= source <= now:
            raise ValueError("frame from the future")
        if self.current != TOGGLE.epoch:
            return ()
        if self.mode in DELAYS:
            # Observation-only arms ignore every receipt, even a trusted one.
            ready = source >= DELAYS[self.mode]
        else:
            ready = self.terminal is not None and source > self.terminal.rendered
        writes = []
        if self.other is None and (ready or self.mode != "global"):
            self.other = now
            writes.append(OTHER)
        if self.decided is None and ready:
            self.decided = now
            if not visible_on:
                writes.append(TOGGLE)
        return tuple(writes)


@dataclass(frozen=True)
class Outcome:
    old_applied: bool
    new_toggle: bool
    by_limit_on: bool
    final_on: bool
    decision_ms: int | None
    other_ms: int | None
    frames: tuple[tuple[int, bool], ...]


def replay(mode, applied, lag, receipt):
    """The simulator alone knows the physical result and future render time.

    Normal old clicks settle before t=0 and paint at lag. For the extra pair
    the old click first applies at 192 ms or is permanently cancelled. In both
    worlds the surface stays frozen until 192 ms and no receipt arrives.
    """
    if type(applied) is not bool or lag not in (*LAGS, LATE) or receipt not in RECEIPTS:
        raise ValueError("unknown control")
    if lag == LATE and receipt != "missing":
        raise ValueError("the late pair withholds all receipts")
    actor = Controller(mode)
    on = applied if lag != LATE else False
    writes = []
    frames = []
    for now in FRAMES:
        # A receipt says only that this ticket settled at a render barrier.
        # A frame exactly at lag sees that paint but is not strictly newer.
        if now == lag and receipt != "missing":
            actor.receive(now, Terminal(OLD, lag))
        if now == lag + 1 and receipt == "duplicate":
            actor.receive(now, Terminal(OLD, lag))
        visible = on if now >= lag else False
        frames.append((now, visible))
        for ticket in actor.observe(now, now, visible):
            if ticket.epoch != actor.current or ticket in writes:
                raise ValueError("stale or repeated authorization")
            writes.append(ticket)
            if ticket == TOGGLE:
                on = not on

    by_limit = on
    if lag == LATE and applied:
        on = not on
    return Outcome(
        applied,
        TOGGLE in writes,
        by_limit,
        on,
        actor.decided,
        actor.other,
        tuple(frames),
    )


def summary(mode, *, late=False):
    cases = (
        product((False, True), (LATE,), ("missing",))
        if late
        else product((False, True), LAGS, RECEIPTS)
    )
    rows = [replay(mode, *case) for case in cases]
    decisions = sorted(r.decision_ms for r in rows if r.decision_ms is not None)
    waits = sorted(r.other_ms for r in rows if r.other_ms is not None)
    return {
        "cases": len(rows),
        "A_old": sum(r.old_applied for r in rows),
        "A_new": sum(r.new_toggle for r in rows),
        "A_double": sum(r.old_applied and r.new_toggle for r in rows),
        "A_on_160": sum(r.by_limit_on for r in rows),
        "A_done_160": sum(r.decision_ms is not None and r.by_limit_on for r in rows),
        "A_on": sum(r.final_on for r in rows),
        "A_done": sum(r.decision_ms is not None and r.final_on for r in rows),
        "A_unknown": sum(r.decision_ms is None for r in rows),
        "A_decision_p50_ms": median(decisions) if decisions else None,
        "A_decision_p95_ms": decisions[(95 * len(decisions) - 1) // 100]
        if decisions
        else None,
        "B_done": len(waits),
        "B_held": len(rows) - len(waits),
        "B_sent_p95_ms": waits[(95 * len(waits) - 1) // 100] if waits else None,
    }


def main():
    print("Synthetic only. Trusted render barrier, reliable new writes, independent B.")
    print("A_done requires a decision and physical ON. Latencies exclude held actions.")
    print("At 160 ms we include the last write. The final score includes late writes.")
    for late in (False, True):
        print("Late or cancelled at 192 ms" if late else "Normal paint by 128 ms")
        reports = {mode: summary(mode, late=late) for mode in MODES}
        print("mode", *reports["epoch"])
        for mode, result in reports.items():
            print(mode, *result.values())


if __name__ == "__main__":
    main()
