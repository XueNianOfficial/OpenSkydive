"""Synthetic scheduling only. No worker pool, clock sleeps, browser or checkpoint."""

import asyncio
from dataclasses import replace
from types import SimpleNamespace

import pytest

from openskydive.check_forward.authority import Mailbox, Owner
from openskydive.check_forward.drive import Driver
from openskydive.check_forward.ledger import Expired, Ledger, ns, overlap
from openskydive.check_forward.marker import Marker
from openskydive.check_forward.plan import anchored, plan, schedule, sessions
from openskydive.check_forward.policy import proposal_use
from openskydive.check_forward.timeline import fence, live, period


class Manual:
    def __init__(self):
        self.value = 0

    def __call__(self):
        return self.value

    def advance(self, at):
        assert self.value <= at
        self.value = at


def prepared(index=16):
    spec = plan()
    agenda, _ = schedule(spec, next(sessions(spec)))
    items = [m for m in anchored(agenda, 1_000_000) if m.kind == "request"]
    clock = Manual()
    box = Mailbox(clock)
    for m in items[:index]:
        clock.advance(m.due)
        box.put(m, m.due)
        box.take()
    first, following = items[index : index + 2]
    clock.advance(first.due)
    box.put(first, first.due)
    return clock, box, first, following


@pytest.mark.parametrize("index", range(0, 20, 2))
def test_enqueue_is_the_revocation_even_before_registration(index):
    clock, box, a, b = prepared(index)
    version = 4 + index + index // 2
    old = Owner(index, version, a.value.close)
    fresh = Owner(index + 1, version + 1, b.value.close)
    assert box.check(old, version).ok
    clock.advance(b.due)
    box.put(b, b.due)
    assert box.check(old, version).reasons == ("superseded",)
    assert box.check(fresh, version).reasons == ("obsolete",)
    assert box.take().item == a
    assert box.take().item == b
    assert box.take() is None
    assert box.check(old, version + 1).reasons == ("superseded", "obsolete")
    assert box.check(fresh, version + 1).ok


@pytest.mark.parametrize("delta,ok", [(-2, True), (-1, False), (0, False), (1, False)])
@pytest.mark.parametrize(
    "point",
    [
        "handoff",
        "dispatch",
        "input",
        "save_guard",
        "invoke",
        "command_state",
        "commit",
        "proposal",
    ],
)
def test_slot_closes_before_loop_callback(delta, ok, point):
    clock, inbox, a, _ = prepared()
    clock.advance(a.value.close + delta)
    ledger = Ledger(inbox)
    ledger.boot = False
    ledger.current = 28
    changed = []
    with ledger.writing(Owner(16, 28, a.value.close)):
        assert ledger.allowed(point, exchange=lambda: changed.append(1)) is ok
        assert changed == [1] * int(ok)
        if not ok:
            with pytest.raises(Expired):
                ledger.demand(point)
    assert ledger.events[1]["permission"]["reasons"] == (() if ok else ("closed",))


@pytest.mark.parametrize(
    "point",
    [
        "reuse",
        "handoff",
        "dispatch",
        "input",
        "save_guard",
        "invoke",
        "command_state",
        "commit",
        "proposal",
    ],
)
def test_pending_revision_blocks_every_publication(point):
    clock, inbox, a, b = prepared()
    clock.advance(b.due)
    inbox.put(b, b.due)
    ledger = Ledger(inbox)
    ledger.current, ledger.boot = 28, False
    with ledger.writing(Owner(16, 28, a.value.close)):
        with pytest.raises(Expired):
            ledger.demand(point, exchange=lambda: pytest.fail("expired exchange"))
        assert ledger.events[-1]["permission"]["reasons"] == ("superseded",)
    inbox.stop()
    assert inbox.check(Owner(17, 29, b.value.close), 29).reasons == ("stopped",)


def test_sender_does_not_disclose_next_deadline():
    clock, inbox, a, b = prepared()
    clock.advance(b.due + 17)
    old = Owner(16, 28, a.value.close)
    assert inbox.check(old, 28).ok
    assert not hasattr(a.value, "next_due")
    assert not hasattr(a.value, "target")
    assert not hasattr(a.value, "fault")
    with pytest.raises(ValueError):
        inbox.put(replace(b, due=clock() + 1), clock())
    with pytest.raises(ValueError):
        inbox.put(a, clock())
    inbox.put(b, clock())
    assert not inbox.check(old, 28).ok


@pytest.mark.parametrize("registered", [False, True])
@pytest.mark.parametrize("purpose", ["initial", "verify", "draft"])
def test_N1_O_to_V_late_return(monkeypatch, registered, purpose):
    """Exercise the real outer get and writer path with a deliberately held inner return."""
    from openskydive.check_forward import actor
    from openskydive.check_forward.eyes import StudyEyes
    from openskydive.paired.bridge import Instrumented

    clock, box, a, b = prepared()
    assert b.due - a.due == 12_000_000 and a.value.request == 16
    monkeypatch.setattr(actor, "perf_counter", lambda: clock() / 10**9)

    class Journal:
        def __init__(self):
            self.actions = [] if purpose == "initial" else [{"checks": []}]
            self.requests, self.commands, self.queries = [], [], []
            self.rejects, self.reads = [], []
            self.callback = None

        def at(self, value=None):
            stamp = round(clock() / 10**6 if value is None else value * 1000, 6)
            if self.callback is not None:
                cb, self.callback = self.callback, None
                cb(ns(stamp))
            return stamp

        def on_next(self, fn):
            assert self.callback is None
            self.callback = fn

    class Memory:
        version = 27

        def submit(self, version):
            assert version == self.version + 1
            self.version = version

    class Probe(actor.StudyActor):
        def __init__(self, eyes):
            self.eyes, self.j, self.ledger, self.memory = (
                eyes,
                eyes.journal,
                eyes.ledger,
                Memory(),
            )

        def command(self, obs, event, name):
            record = {
                "proposal": actor.WAIT,
                "version": self.version,
                "seq": obs.frame.seq,
                "event": event,
            }
            self.j.commands.append(record)
            return record

        def eligible(self, owner, obs, kind):
            return owner == self.version

    async def scenario():
        entered, resume, settling, drained = (asyncio.Event() for _ in range(4))
        ledger = Ledger(box)
        ledger.boot = False
        eyes = StudyEyes.__new__(StudyEyes)
        eyes.ledger, eyes.journal, eyes.marker = ledger, Journal(), Marker()
        eyes.active_call, eyes.signal = None, SimpleNamespace(last=0)
        eyes.demand = lambda version, goal: None
        target = Probe(eyes)

        async def inner(self, after, seq=0):
            start = self.journal.at()
            if self.ledger.owner.request == 16:
                entered.set()
                await resume.wait()
            clock.advance(clock() + 80)
            current = len(self.journal.reads) + 8
            self.signal.last = current
            self.journal.reads.append(
                {
                    "start": start,
                    "end": self.journal.at(),
                    "seq": current,
                    "source": current,
                }
            )
            return SimpleNamespace(frame=SimpleNamespace(seq=current))

        monkeypatch.setattr(Instrumented, "get", inner)

        async def settle():
            settling.set()
            await drained.wait()

        driver = Driver(target, SimpleNamespace(settle=settle))
        driver.ready[8] = True
        driver.register(box.take())
        first, owner = driver.queue.get_nowait()

        async def cleanup():
            with ledger.writing(owner), ledger.reading(purpose, 0):
                result = await eyes.get(clock() / 10**9, 7)
                assert result.frame.seq == 8
                with pytest.raises(Expired):
                    ledger.demand("commit")
                await settle()

        old = asyncio.create_task(
            driver.execute(first, owner) if purpose == "initial" else cleanup()
        )
        try:
            await asyncio.wait_for(entered.wait(), 2)
            clock.advance(b.due)
            box.put(b, b.due)
            if registered:
                driver.register(box.take())
            resume.set()
            await asyncio.wait_for(settling.wait(), 2)
            q = ledger.calls[0]
            assert q["request"] == 16 and q["version"] == 28 and q["exit"] > b.due
            assert q["disposition"] == (
                "discard" if purpose == "initial" else "cleanup"
            )
            assert q["frame"] == q["source"] == 8
            assert not target.j.commands and not proposal_use(q, 16, 28, 8)
            assert not proposal_use(q, 17, 29, 8)
            assert not any(
                e.get("point") in ("proposal", "dispatch", "invoke")
                for e in ledger.events
            )
            if not registered:
                driver.register(box.take())
            assert ledger.owner == owner and target.version == 29
            if purpose == "initial":
                assert target.j.actions == []
                assert any(e["kind"] == "withdrawn" for e in ledger.events)
            clock.advance(clock() + 900)
            drained.set()
            await old
            await driver.execute(*driver.queue.get_nowait())
            assert len(ledger.calls) == 2 and ledger.calls[1]["after"] > q["exit"]
            assert proposal_use(ledger.calls[1], 17, 29, 9)
            assert [
                (r["version"], r["event"], r["seq"]) for r in target.j.commands
            ] == [(29, 4, 9)]
        finally:
            drained.set()
            resume.set()
            await asyncio.gather(old, return_exceptions=True)

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "value,reason",
    [
        (99, "early"),
        (100, "live"),
        (198, "live"),
        (199, "sender_late"),
        (203, "sender_late"),
        (204, "queued"),
        (205, "queued"),
        (209, "registered"),
        (220, "registered"),
        (299, "closed"),
    ],
)
def test_expiry_and_sender_lag(value, reason):
    row = {
        "times": {
            "arrival": 100,
            "planned_until": 200,
            "until": 205,
            "invalidated": 210,
            "close": 300,
        },
        "harm": {},
    }
    assert period(row, value) == reason
    assert live(row, value) is (reason in {"sender_late", "live"})
    fence(row, "issue:0", value, value, planned=True)
    assert bool(row["harm"]) is (reason != "live")


@pytest.mark.parametrize(
    "x,y,u,v,expected",
    [
        (1, 4, 4, 9, 0),
        (1, 7, 4, 9, 3),
        (1, 4, 0, 9, 3),
        (1, 14, 4, 9, 5),
        (8, 10, 2, 9, 1),
        (None, 2, 1, 3, None),
    ],
)
def test_writer_drain_intersection(x, y, u, v, expected):
    assert overlap(x, y, u, v) == expected
