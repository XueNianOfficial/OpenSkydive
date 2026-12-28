"""Manual arrivals and inert candidates. Keep the real revision and final assignment code."""

import asyncio
import json
from types import SimpleNamespace

import pytest

from openskydive.check_forward.authority import Mailbox, Owner
from openskydive.check_forward.findings import Findings
from openskydive.check_forward.ledger import Expired, Ledger
from openskydive.check_forward.outcome import endpoints_by_clock
from openskydive.check_forward.paired import safety
from openskydive.check_forward.plan import anchored, plan, schedule, sessions
from openskydive.check_forward.timeline import Timeline


def setup():
    spec = plan()
    agenda, _ = schedule(spec, next(sessions(spec)))
    messages = [item for item in anchored(agenda, 1000) if item.kind == "request"]
    first, second = messages[:2]
    tick = [first.due]
    inbox = Mailbox(lambda: tick[0])
    inbox.put(first, first.due)
    inbox.take()
    ledger = Ledger(inbox)
    ledger.boot = False
    ledger.current = 4
    owner = Owner(0, 4, first.value.close)

    def advance(where, memory):
        if where in ("arrived", "registered"):
            tick[0] = second.due
            inbox.put(second, tick[0])
            if where == "registered":
                ledger.current = 5
                memory.submit(5)
        elif where == "closed":
            tick[0] = owner.close
        elif where == "stopped":
            inbox.stop()
        elif where == "close_margin":
            tick[0] = owner.close - 1
        else:
            assert where == "live"

    return ledger, owner, advance


def guarded(ledger):
    from openskydive.check_forward.actor import GuardedMemory

    models = SimpleNamespace(nets={"delta": None, "gate": None})
    memory = GuardedMemory("fixture", models, lambda: ledger.now() / 1e6, ledger)
    memory.submit(4)
    return memory


@pytest.mark.parametrize("point", ["command_state", "commit"])
@pytest.mark.parametrize("when", ["before_exchange", "after_exchange"])
@pytest.mark.parametrize("delta", [-2, -1, 0, 1])
def test_exchange_straddling_close_is_visible_and_vetoed(
    monkeypatch, point, when, delta
):
    """The mailbox lock serializes arrivals, but cannot stop the host clock."""
    import torch

    from openskydive.recall import COMMANDS, verified

    async def exercise():
        spec = plan()
        agenda, _ = schedule(spec, next(sessions(spec)))
        releases = list(anchored(agenda, 1000))
        # For D's commit, R is very late. Its scheduled boundary still vetoes D.
        i = int(point == "command_state")
        active = releases[1 + i]
        h = active.value.close
        tick = [0]
        box = Mailbox(lambda: tick[0])
        ledger = Ledger(box)
        ledger.boot = False
        memory = guarded(ledger)
        for item in releases[: 2 + i]:
            tick[0] = item.due
            box.put(item, tick[0])
            box.take()
        if i:
            memory.submit(5)
        assert (memory.version, memory.revision, memory.pending) == (4 + i, 1 + i, None)
        owner = Owner(i, 4 + i, h)
        ledger.current = owner.version
        ledger.calls.append({"id": 1})
        observed, exchanged = [], []

        class State:
            value = "initial"

            def advance(self, scores, message):
                observed.append(self.value)
                self.value = "command"
                return SimpleNamespace(tolist=lambda: [0.0] * 13)

        old = memory._state = State()
        original = box.check

        def checked(writer, version, *, exchange=None):
            if exchange is None:
                return original(writer, version)

            def wrapped():
                assert box._lock.locked() and memory.session is old
                if when == "before_exchange":
                    tick[0] = h + delta
                exchanged.append(tick[0])
                exchange()
                assert memory.session is not old
                tick[0] = h + delta

            return original(writer, version, exchange=wrapped)

        async def worker(fn, session, scores):
            session.value = "saved"
            return session

        tick[0] = h - 3
        with ledger.writing(owner), monkeypatch.context() as local:
            local.setattr(box, "check", checked)
            if i:
                memory.command([], COMMANDS[3])
            else:
                ticket = memory.expect(4, 0, "A")
                assert memory.pending is ticket and memory.revision == 2
                local.setattr(
                    verified, "_validate", lambda *a: (torch.tensor([1.0]), (), None)
                )
                local.setattr(asyncio, "to_thread", worker)
                assert await memory.consume(ticket, {}) == "committed"
        assert exchanged == [h + delta if when == "before_exchange" else h - 3]
        published = memory.session
        assert old.value == "initial" and published.value == (
            "command" if i else "saved"
        )
        assert (memory.version, memory.revision, memory.pending) == (4 + i, 3, None)
        (event,) = [e for e in ledger.events if e.get("point") == point]
        event = json.loads(json.dumps(event))
        p = event["permission"]
        assert p["reasons"] == [] and (p["at"], p["finished"]) == (h - 3, h + delta)
        # A later submission observes the real state. The offline veto does not
        # undo a published value or turn the candidate into a denied attempt.
        tick[0] = h + 10
        if not i:
            box.put(releases[2], tick[0])
            box.take()
            memory.submit(5)
        for index, item in enumerate(releases[3:6], 3):
            tick[0] = max(item.due, tick[0])
            box.put(item, tick[0])
            box.take()
            if index != 4:  # close for slot zero, setup for slot one, then X
                memory.submit(memory.version + 1)
                assert memory.session is published and memory.pending is None
        assert (memory.version, memory.revision) == (7, 6 - i)
        ledger.current = 7
        with ledger.writing(Owner(2, 7, releases[5].value.close)):
            memory.command([], COMMANDS[5])
        assert observed[-1] == ("command" if i else "saved")
        assert memory.session is not published and memory.revision == 7 - i
        t = {
            "arrival": active.due,
            "work": active.due,
            "d": active.due,
            "close": h,
            "invalidated": h + 10,
            "actual_until": h if i else h + 10,
            "until": h,
            "planned_until": h if i else releases[2].due,
            "handled": h + 2,
        }
        row = {
            "times": t,
            "version": owner.version,
            "harm": {},
            "actions": [],
            "status": "handled",
            "deadline": 320_000_000,
            "code": "R" if i else "D",
        }
        tl = Timeline.__new__(Timeline)
        tl.rows = [None] * i + [row]
        tl.positions = [r.due for r in releases[1 : 2 + i]] + [
            releases[5].due if i else h + 10
        ]
        tl.events = [{"kind": "registered"} for _ in range(1 + i)] + [event]
        tl.permissions()
        other = Findings(t)
        other.uses([event], [], int, {}, {}, iter(()))
        other.compare(row["harm"])
        key = f"state:{event['id']}" if i else "commit:0"
        crosses = delta >= -1
        assert set(row["harm"].get(key, [])) == (
            {"unknown_order", "past_plan"} if crosses else set() if i else {"past_plan"}
        )
        endpoints_by_clock(row, None)
        assert row["Y"] == 0
        assert safety(row) == ("unknown" if crosses else "clear" if i else "harm")
        if crosses:
            assert row["status"] == "unknown"

    asyncio.run(exercise())


@pytest.mark.parametrize(
    "where", ["live", "arrived", "registered", "closed", "stopped", "close_margin"]
)
@pytest.mark.parametrize("phase", ["entry", "candidate", "validated"])
def test_real_consumer_final_exchange_and_duplicate(monkeypatch, phase, where):
    """Substitute only the numerical work and receipt proof, leaving consume intact."""
    import torch

    from openskydive.recall import verified

    async def exercise():
        ledger, owner, advance = setup()
        memory = guarded(ledger)
        old = memory.session
        new_state = object()
        ticket = memory.expect(4, 0, "A")
        calls, seen = [], []

        def validate(journal, supplied, at, schema):
            assert journal == {} and supplied is ticket
            assert schema == verified.ONLINE_PUBLICATION
            calls.append(at)
            if phase == "validated" and len(calls) == 2:
                # A loop-owned version cannot change during synchronous _validate;
                # a sender can still enqueue, stop, or cross the slot boundary.
                advance("arrived" if where == "registered" else where, memory)
            return torch.tensor([0.2]), ("fixed",), None

        async def fake_thread(fn, session, scores):
            assert session is not old and session.tick == old.tick
            assert fn.__self__ is memory and scores.shape == (1,)
            if phase == "candidate":
                advance(where, memory)
            seen.append(session)
            session.state = new_state
            return session

        monkeypatch.setattr(verified, "_validate", validate)
        with ledger.writing(owner), monkeypatch.context() as local:
            local.setattr(asyncio, "to_thread", fake_thread)
            if phase == "entry":
                advance(where, memory)
            result = await memory.consume(ticket, {})
            assert result == ("committed" if where == "live" else "obsolete")
            assert await memory.consume(ticket, {}) == "obsolete"
            assert memory.pending is None and memory._ticket is None
            assert old.state is None
            assert memory.session is (seen[0] if where == "live" else old)
            if phase == "entry" and where != "live":
                assert not seen and not calls
            else:
                assert len(seen) == 1
                assert len(calls) == (
                    1 if phase == "candidate" and where == "registered" else 2
                )
            commits = [e for e in ledger.events if e.get("point") == "commit"]
            assert len(commits) == int(len(calls) == 2)
            assert len([e for e in ledger.events if e["kind"] == "validation"]) == len(
                calls
            )
            if commits:
                assert bool(commits[0]["permission"]["reasons"]) is (where != "live")

    asyncio.run(exercise())


@pytest.mark.parametrize(
    "failure", ["proof", "gate", "second", "changed", "different_lifecycle"]
)
def test_invalid_evidence_never_reaches_state_exchange(monkeypatch, failure):
    import torch

    from openskydive.recall import verified

    async def exercise():
        ledger, owner, _ = setup()
        memory = guarded(ledger)
        old = memory.session
        ticket = memory.expect(4, 0, "B")
        steps = []

        def validate(*args):
            steps.append("validate")
            if failure == "proof" or (failure == "second" and len(steps) == 3):
                raise verified.Rejected("publication_missing")
            evidence = len(steps) if failure == "changed" else 1
            lifecycle = len(steps) if failure == "different_lifecycle" else None
            return torch.tensor([0.2]), evidence, lifecycle

        async def worker(fn, session, scores):
            steps.append("candidate")
            if failure == "gate":
                raise verified.Rejected("visual_gate")
            return session

        expected = {
            "proof": "publication_missing",
            "second": "publication_missing",
            "gate": "visual_gate",
            "changed": "changed_publication",
            "different_lifecycle": "changed_lifecycle",
        }
        monkeypatch.setattr(verified, "_validate", validate)
        with ledger.writing(owner), monkeypatch.context() as local:
            local.setattr(asyncio, "to_thread", worker)
            assert await memory.consume(ticket, {}) == expected[failure]
            assert await memory.consume(ticket, {}) == "obsolete"
        assert memory.session is old and memory.pending is None
        assert not any(e.get("point") == "commit" for e in ledger.events)
        assert ("candidate" in steps) == (failure != "proof")

    asyncio.run(exercise())


@pytest.mark.parametrize(
    "where", ["live", "arrived", "closed", "stopped", "close_margin"]
)
@pytest.mark.parametrize("during", [False, True])
def test_synchronous_command_guard_and_staged_state(where, during):
    from openskydive.recall import COMMANDS

    async def exercise():
        ledger, owner, advance = setup()
        memory = guarded(ledger)
        ledger.calls.append({"id": 3})
        pending = memory.expect(4, 0, "B")
        calls = []

        class Staged:
            tick = 0

            def advance(self, scores, command):
                assert command == COMMANDS[3]
                self.tick += 1
                calls.append(self)
                if during:
                    advance(where, memory)
                return SimpleNamespace(tolist=lambda: [0.0] * 13)

        old = memory._state = Staged()
        prior = memory.revision
        with ledger.writing(owner):
            if not during:
                advance(where, memory)
            if where == "live":
                memory.command([], COMMANDS[3])
                assert memory.session is calls[0] and memory.session.tick == 1
                assert memory.pending is None and memory.revision == prior + 1
            else:
                with pytest.raises(Expired):
                    memory.command([], COMMANDS[3])
                assert memory.session is old and memory.pending is pending
                assert memory.revision == prior
                assert len(calls) == int(during)
                discarded = [e for e in ledger.events if e["kind"] == "discard_command"]
                assert len(discarded) == int(during)
                if during:
                    assert discarded[0]["logits"] == [0.0] * 13
        assert old.tick == 0

    asyncio.run(exercise())
