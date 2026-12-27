"""CPU-only source-edge controls; actual subscriber, in-memory capture and fake work."""

import asyncio
import threading
from contextlib import suppress
from dataclasses import replace

import numpy as np
import pytest
import torch

from openskydive.duplex.streams import MODES
from openskydive.paired.publication_audit import verify_publications
from openskydive.paired.record import BrowserLatest, Journal, Passive, RecordedVision
from openskydive.relay.model import View
from openskydive.transient.consumer import SubscribedEyes
from openskydive.transient.source_edge_shadow import (
    FakeWorkLane,
    Proposal,
    Scope,
    SourceEdgeShadow,
    proposal_from_wake,
)


def proposal(scope, delivery, source=None, **kwargs):
    source = delivery if source is None else source
    fields = {
        "scope": scope,
        "delivery": delivery,
        "source": source,
        "cached": source < delivery,
        "kind": "open",
        "xy": (16, 16),
        "score": 0.91,
    }
    fields.update(kwargs)
    return Proposal(**fields)


async def until(condition):
    async with asyncio.timeout(2):
        while not condition():
            await asyncio.sleep(0)


def test_first_cached_and_distinct_source_same_route():
    s = SourceEdgeShadow()
    scope = s.begin(1, 0, "A")
    events = [
        proposal(scope, seq, src)
        for seq, src in ((2, 1), (3, 1), (4, 1), (5, 5), (6, 5), (7, 5), (8, 8), (9, 8))
    ]
    outcomes = [s.offer(p) for p in events]
    assert [p.delivery for p, d in zip(events, outcomes) if d.forward] == [2, 5, 8]
    assert all(d.eligible for d in outcomes)
    assert s.counts()["suppressed"] == 5
    assert s.raw == events and len(s.dispositions) == len(events)
    assert s.raw[0].cached


def test_score_or_route_conflict_taints_source_even_after_repeat():
    s = SourceEdgeShadow()
    scope = s.begin(1, 0, "A")
    events = [
        proposal(scope, 1),
        proposal(scope, 2, 1),
        proposal(scope, 3, 1, score=0.92),
        proposal(scope, 4, 1, score=0.92),
        proposal(scope, 5, 1, xy=(48, 16), score=0.92),
        proposal(scope, 6, 1, xy=(48, 16), score=0.92),
        proposal(scope, 7),
        proposal(scope, 8, 7),
    ]
    d = [s.offer(e) for e in events]
    assert [x.status for x in d] == [
        "first_source", "repeat", "source_conflict", "tainted_repeat",
        "source_conflict", "tainted_repeat", "first_source", "repeat",
    ]
    assert [x.index for x in d if x.forward] == [1, 3, 4, 5, 6, 7]
    assert s.counts()["conflicts"] == 2
    assert s.counts()["raw_nonmissing"] == 8


def test_missing_transitions_are_raw_and_taint_later_nonmissing():
    s = SourceEdgeShadow()
    scope = s.begin(1, 0, "A")
    statuses = [
        s.offer(proposal(scope, 1, kind="missing", xy=None)).status,
        s.offer(proposal(scope, 2, 1, kind="missing", xy=None)).status,
        s.offer(proposal(scope, 3, 1)).status,
        s.offer(proposal(scope, 4, 1, kind="missing", xy=None)).status,
        s.offer(proposal(scope, 5, 1)).status,
    ]
    assert statuses == ["missing", "missing", "source_conflict", "missing_conflict", "source_conflict"]
    assert s.counts()["raw"] == 5 and s.counts()["missing"] == 3
    assert s.counts()["eligible_nonmissing"] == s.counts()["filtered_nonmissing"] == 2
    assert [d.index for d in s.dispositions if d.forward] == [3, 5]


def test_epoch_generation_goal_and_scope_recurrence_do_not_share_state():
    s = SourceEdgeShadow()
    a = s.begin(1, 0, "A")
    assert s.offer(proposal(a, 2, 1)).forward
    b = s.begin(2, 0, "A")
    assert s.offer(proposal(a, 3, 1)).status == "stale_scope"
    assert s.offer(proposal(b, 2, 1)).forward  # First cached reply of a new request.
    c = s.begin(2, 1, "A")  # Generation changes independently of epoch.
    assert s.offer(proposal(b, 3, 1)).status == "stale_scope"
    assert s.offer(proposal(c, 2, 1)).forward
    d = s.begin(2, 1, "B")
    assert s.offer(proposal(d, 2, 1)).forward
    e = s.begin(2, 1, "A")
    assert e.serial != c.serial
    assert s.offer(proposal(c, 3, 1)).status == "stale_scope"
    assert s.offer(proposal(e, 2, 1)).forward
    with pytest.raises(ValueError, match="regressing"):
        s.begin(1, 1, "A")
    with pytest.raises(ValueError, match="regressing"):
        s.begin(2, 0, "A")
    s.close("fixture_terminal")
    assert s.terminal == {"reason": "fixture_terminal", "raw_through": 8}
    assert s.offer(proposal(e, 3, 1)).status == "after_close"
    with pytest.raises(ValueError, match="closed"):
        s.begin(3, 2, "A")
    assert s.counts()["filtered_nonmissing"] == 5
    assert s.counts()["anomalies"] == 4


@pytest.mark.parametrize(
    "fields",
    [
        {"delivery": True},
        {"source": 0},
        {"cached": False},
        {"xy": (float("nan"), 16)},
        {"xy": (16, -1)},
        {"kind": "missing", "xy": (16, 16)},
        {"score": float("inf")},
        {"score": 10**400},
        {"scope": Scope(1, 1, -1, "A")},
    ],
)
def test_malformed_evidence_is_raw_but_not_admitted(fields):
    s = SourceEdgeShadow()
    scope = s.begin(1, 0, "A")
    invalid = replace(proposal(scope, 2, 1), **fields)
    d = s.offer(invalid)
    assert d.status == "invalid" and not d.eligible and not d.forward
    assert s.raw == [invalid]
    # Malformed evidence cannot advance the duplicate filter's active key.
    assert s.offer(proposal(scope, 2, 1)).forward


def test_duplicate_delivery_and_source_regression_are_visible_anomalies():
    s = SourceEdgeShadow()
    scope = s.begin(1, 0, "A")
    assert s.offer(proposal(scope, 5)).forward
    assert s.offer(proposal(scope, 5)).status == "delivery_order"
    assert s.offer(proposal(scope, 7, 3)).status == "source_regression"
    assert s.offer(proposal(scope, 6, 5)).status == "delivery_order"
    assert s.offer(proposal(scope, 8, 5)).status == "repeat"
    assert s.offer(proposal(scope, 9)).forward
    assert s.counts()["raw"] == 6 and s.counts()["anomalies"] == 3


def test_fake_lane_overflow_close_and_owner_cancel_are_explicit():
    async def run():
        gate = asyncio.Event()
        lane = await FakeWorkLane(2, gate).__aenter__()
        closer = None
        try:
            assert lane.offer(1)
            await until(lambda: lane.started == [1])
            assert lane.offer(2)
            assert not lane.offer(3)  # Capacity includes still active 1.
            closer = asyncio.create_task(lane.close())
            await until(lambda: lane.closing)
            assert not lane.offer(4)
            closer.cancel()
            await asyncio.sleep(0)
            closer.cancel()
            with pytest.raises(TimeoutError):
                await asyncio.wait_for(asyncio.shield(closer), 0.05)
            assert lane.started == [1] and lane.abandoned == [2]
            assert not lane.completed
            gate.set()
            with pytest.raises(asyncio.CancelledError):
                await closer
            assert lane.completed == [1] and lane.pending == 0
            assert lane.overflow == [3] and lane.after_close == [4]
            assert lane.counts() == {
                "offered": 4, "admitted": 2, "started": 1, "completed": 1,
                "peak_pending": 2, "overflow": 1, "abandoned": 1, "after_close": 1,
            }
        finally:
            gate.set()
            if closer:
                await asyncio.gather(closer, return_exceptions=True)
            else:
                await lane.close()

    asyncio.run(asyncio.wait_for(run(), 5))


class Reader:
    def __init__(self, gated=False):
        self.calls = 0
        self.gated = gated
        self.entered = threading.Event()
        self.release = threading.Event()

    def see(self, rgb):
        self.calls += 1
        if self.gated and self.calls == 2:
            self.entered.set()
            assert self.release.wait(3)
        scores = torch.zeros(29)
        cells = torch.zeros(29, dtype=torch.long)
        scores[0] = 0.91
        scores[12] = 0.83
        # Both gray and white are different sources, but return the same route.
        cells[0] = int(rgb[0, 0, 0] != 0)
        return View(scores, cells)


class ObservedSubscriber(SubscribedEyes):
    """Only attach the shadow after actual production localize records its wake."""

    def __init__(self, *args, shadow, all_lane=None, edge_lane=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.shadow = shadow
        self.all_lane = all_lane
        self.edge_lane = edge_lane
        self.shadow_scope = None

    def start_shadow(self):
        self.shadow_scope = self.shadow.begin(self.version, self._fresh_generation, self.goal)

    async def localize(self, expected, wake):
        await super().localize(expected, wake)
        disposition = self.shadow.offer(proposal_from_wake(self.shadow_scope, wake))
        if disposition.eligible and self.all_lane is not None:
            self.all_lane.offer(disposition.index)
        if disposition.forward and self.edge_lane is not None:
            self.edge_lane.offer(disposition.index)


def frame(value=0):
    return np.full((64, 64, 3), value, np.uint8)


def journal_row(j):
    return {
        "publication_audit": True,
        "publication_schema": j.publication_schema,
        "publications": j.publications,
        "readings": j.readings,
        "reads": j.reads,
        "rejects": j.rejects,
        "captures": [
            {"seq": f.seq, "start": j.at(f.start), "end": j.at(f.end)} for f in j.frames
        ],
    }


def mode():
    return replace(MODES["duplex_full"], priority_vision=False, use_fast_planner=False, lookahead=False)


def test_actual_subscriber_retains_raw_and_fake_pending_counts():
    async def run():
        queue, journal, reader = asyncio.Queue(), Journal(), Reader()
        gate, shadow = asyncio.Event(), SourceEdgeShadow()
        async with BrowserLatest(queue.get, journal) as source:
            async with FakeWorkLane(16, gate) as all_lane, FakeWorkLane(16, gate) as edge_lane:
                try:
                    eyes = ObservedSubscriber(
                        Passive(source), RecordedVision(reader, journal), mode(),
                        role="C", journal=journal, shadow=shadow,
                        all_lane=all_lane, edge_lane=edge_lane,
                    )
                    async with eyes:
                        queue.put_nowait(frame())
                        await until(lambda: eyes.latest is not None)
                        eyes.demand(1, "A")
                        eyes.start_shadow()
                        eyes.subscribe()
                        for seq, value in enumerate((0, 0, 0, 255, 255, 255, 128, 128), 2):
                            queue.put_nowait(frame(value))
                            await until(lambda: len(shadow.raw) == seq - 1)
                        assert [p.delivery for p in shadow.raw] == list(range(2, 10))
                        assert [p.source for p in shadow.raw] == [1, 1, 1, 5, 5, 5, 8, 8]
                        assert [p.delivery for p, d in zip(shadow.raw, shadow.dispositions) if d.forward] == [2, 5, 8]
                        assert shadow.raw[0].cached and shadow.raw[3].xy == shadow.raw[6].xy
                        assert len(journal.readings) == len(journal.publications) == 9
                        assert len(journal.subscription["wakes"]) == len(journal.subscription["notifications"]) == 8
                        assert all(not n["coalesced"] for n in journal.subscription["notifications"])
                        assert all(w["skipped"] == [] for w in journal.subscription["wakes"])
                        assert all(p["status"] == "published" for p in journal.publications)
                        assert reader.calls == 3  # Real Reader calls unchanged by shadow handling.
                        await until(lambda: all_lane.started and edge_lane.started)
                        assert all_lane.peak_pending == 8 and edge_lane.peak_pending == 3
                        gate.set()
                        await until(lambda: len(all_lane.completed) == 8 and len(edge_lane.completed) == 3)
                    shadow.close()
                    assert shadow.counts()["suppressed"] == 5
                    assert all_lane.counts()["overflow"] == edge_lane.counts()["overflow"] == 0
                    assert verify_publications(journal_row(journal))
                    assert not source._terminal_signals
                finally:
                    gate.set()
                    queue.put_nowait(frame())

    asyncio.run(asyncio.wait_for(run(), 6))


def test_actual_inflight_close_preserves_terminal_without_shadow_proposal():
    async def run():
        queue, journal, reader, shadow = asyncio.Queue(), Journal(), Reader(gated=True), SourceEdgeShadow()
        async with BrowserLatest(queue.get, journal) as source:
            eyes = ObservedSubscriber(
                Passive(source), RecordedVision(reader, journal), mode(),
                role="C", journal=journal, shadow=shadow,
            )
            await eyes.__aenter__()
            closer = None
            try:
                queue.put_nowait(frame())
                await until(lambda: eyes.latest is not None)
                eyes.demand(1, "A")
                eyes.start_shadow()
                eyes.subscribe()
                queue.put_nowait(frame())
                await until(lambda: len(shadow.raw) == 1)
                first = eyes.latest
                queue.put_nowait(frame(255))
                assert await asyncio.to_thread(reader.entered.wait, 1)
                closer = asyncio.create_task(eyes.__aexit__(None,None,None))
                await until(lambda: eyes.closing)
                assert not closer.done()
                reader.release.set()
                await closer
                shadow.close("producer_terminal")
                assert eyes.latest is first and first.frame.seq == 2
                assert len(journal.readings) == len(journal.publications) == 3
                terminal = journal.publications[-1]
                assert terminal["seq"] == 3 and terminal["status"] == "terminal_unpublished"
                assert "published_at" not in terminal
                assert len(shadow.raw) == len(journal.subscription["wakes"]) == 1
                assert shadow.terminal["raw_through"] == 1
                assert verify_publications(journal_row(journal))
                assert not source._terminal_signals
            finally:
                reader.release.set()
                if closer:
                    await asyncio.gather(closer, return_exceptions=True)
                else:
                    with suppress(RuntimeError):
                        await eyes.__aexit__(None,None,None)
                queue.put_nowait(frame())

    asyncio.run(asyncio.wait_for(run(), 6))

def test_equal_looking_scope_from_other_shadow_cannot_suppress_first_real_cache():
    first = SourceEdgeShadow()
    old = first.begin(1, 0, "A")
    second = SourceEdgeShadow()
    current = second.begin(1, 0, "A")
    first.close("old_session")
    # A caller accidentally routes the old session's still-identifiable event
    # into a fresh shadow. It is raw evidence, not B's active first source.
    misplaced = second.offer(proposal(old, 2, 1))
    genuine = second.offer(proposal(current, 3, 1))
    assert misplaced.status == "stale_scope" and not misplaced.forward
    assert genuine.status == "first_source" and genuine.forward
    assert second.raw[0].scope != second.raw[1].scope
    assert second.counts()["raw_nonmissing"] == 2
    assert second.counts()["eligible_nonmissing"] == second.counts()["filtered_nonmissing"] == 1


def test_adapter_preserves_origin_scope_not_destination_owner_or_changed_generation():
    first = SourceEdgeShadow()
    old = first.begin(1, 0, "A")
    second = SourceEdgeShadow()
    current = second.begin(1, 0, "A")

    def wake(seq, generation=0, goal="A"):
        return {"seq":seq, "source":1, "generation":generation,
                "read":{"cached":True},
                "decision":{"kind":"open", "xy":[16,16], "score":0.91, "goal":goal}}

    misplaced = second.offer(proposal_from_wake(old, wake(2)))
    incompatible = second.offer(proposal_from_wake(current, wake(3, generation=1)))
    genuine = second.offer(proposal_from_wake(current, wake(4)))
    assert [d.status for d in (misplaced, incompatible, genuine)] == [
        "stale_scope", "stale_scope", "first_source",
    ]
    assert genuine.forward and not misplaced.eligible and not incompatible.eligible
    assert second.counts()["raw"] == 3 and second.counts()["filtered_nonmissing"] == 1

def test_receipt_copy_keeps_origin_but_live_shadow_owner_is_not_copyable():
    from copy import copy, deepcopy

    ledger = SourceEdgeShadow()
    scope = ledger.begin(1, 0, "A")
    event = proposal(scope, 2, 1)
    copied = deepcopy(event)
    assert copied is not event and copied.scope == event.scope
    assert ledger.offer(copied).forward
    for copier in (copy, deepcopy):
        with pytest.raises(TypeError, match="cannot be copied"):
            copier(ledger)
    assert ledger.raw[0] == event