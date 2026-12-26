"""CPU-only publication receipt tests; never invoke browser, model loader, or device."""
import asyncio
import copy
import threading

import numpy as np
import pytest
import torch

from openskydive.duplex.streams import DuplexEyes
from openskydive.paired.bridge import (
    PublicationScheduledEyes,
    ScheduledEyes,
    components,
)
from openskydive.paired.publication_audit import (
    PUBLICATION_SCHEMA,
    published_before,
    verify_publications,
)
from openskydive.paired.pulse import COMMAND, pulse_order
from openskydive.paired.pulse_audit import (
    per_arm,
    recheck,
    verify_publication_design_row,
    verify_pulse_design,
)
from openskydive.paired.record import BrowserLatest, Journal, Prediction


class FakeVision:
    def see(self, _):
        return Prediction(torch.zeros(29), torch.zeros(29, dtype=torch.long))


def journal_row(journal):
    row = {"publication_audit": True, "publication_schema": journal.publication_schema,
           "publications": journal.publications, "readings": journal.readings, "reads": journal.reads,
           "rejects": journal.rejects,
           "captures": [{"seq": f.seq, "start": journal.at(f.start), "end": journal.at(f.end)}
                        for f in journal.frames]}
    if hasattr(journal, "publication_audit_error"):
        row["publication_audit_error"] = journal.publication_audit_error
    return row


@pytest.mark.parametrize("mode", ["paced", "priority"])
def test_actual_opt_in_producer_after_signal_and_cache_source(mode):
    async def exercise():
        frames = asyncio.Queue()
        journal = Journal()
        image = np.zeros((32, 32, 3), np.uint8)
        async with BrowserLatest(frames.get, journal) as source:
            _, default = components(mode, source, FakeVision(), journal)
            assert type(default) is ScheduledEyes
            assert not hasattr(journal, "publications")
            _, eyes = components(mode, source, FakeVision(), journal, publication_audit=True)
            assert type(eyes) is PublicationScheduledEyes
            async with eyes:
                frames.put_nowait(image)
                obs = await eyes.get(0)
                first = journal.publications[0]
                assert eyes.signal.is_set() and eyes.latest is obs
                assert first["status"] == "published"
                assert first["seq"] == first["source"] == obs.frame.seq == 1
                assert journal.readings[0]["end"] <= first["published_at"] <= journal.reads[0]["end"]
                frames.put_nowait(image.copy())
                while len(journal.publications) < 2:
                    await asyncio.sleep(0)
                assert journal.readings[1]["reason"] == "cache"
                assert journal.publications[1]["status"] == "published"
                assert journal.publications[1]["seq"] == 2 and journal.publications[1]["source"] == 1
                assert verify_publications(journal_row(journal)) is not None
            # Closing wakeups cannot introduce fabricated observation records.
            assert len(journal.publications) == 2
            frames.put_nowait(image.copy())

    asyncio.run(asyncio.wait_for(exercise(), 5))


def exercise_inflight_close(expect_terminal):
    entered, release = threading.Event(), threading.Event()

    class BlockingVision(FakeVision):
        calls = 0

        def see(self, rgb):
            self.calls += 1
            if self.calls == 2:
                entered.set()
                if not release.wait(2):
                    raise RuntimeError("test release timeout")
            return super().see(rgb)

    async def exercise():
        frames = asyncio.Queue()
        journal = Journal()
        image = np.zeros((32, 32, 3), np.uint8)
        async with BrowserLatest(frames.get, journal) as source:
            _, eyes = components("paced", source, BlockingVision(), journal, publication_audit=True)
            await eyes.__aenter__()
            try:
                frames.put_nowait(image)
                await eyes.get(0)
                frames.put_nowait(np.full_like(image, 255))
                assert await asyncio.to_thread(entered.wait, 1)
                closing = asyncio.create_task(eyes.__aexit__(None, None, None))
                while not eyes.closing:
                    await asyncio.sleep(0)
                assert not closing.done() and len(journal.publications) == 1
                with pytest.raises(EOFError):
                    await eyes.get(0)
                release.set()
                await closing
                assert len(journal.publications) == 2 and journal.publications[1]["closing"]
                tail = journal.publications[1]
                row = journal_row(journal)
                if expect_terminal:
                    pubs = verify_publications(row)
                    assert eyes.latest.frame.seq == 1
                    assert tail["status"] == "terminal_unpublished" and tail["terminal_reason"] == "closing"
                    assert "published_at" not in tail and tail["terminal_at"] >= journal.readings[1]["end"]
                    edge = tail["terminal_at"] + 1
                    # Independently re-label the actual closing discard as a
                    # publication: timestamps and identities still fit, but
                    # the v2 producer contract explicitly prohibits this.
                    forged = copy.deepcopy(row)
                    false_pub = forged["publications"][-1]
                    false_pub["published_at"] = false_pub.pop("terminal_at")
                    false_pub.pop("terminal_reason")
                    false_pub["status"] = "published"
                    with pytest.raises(ValueError, match="v2 closing publication"):
                        verify_publications(forged)
                else:
                    assert tail["status"] == "published" and eyes.latest.frame.seq == 2
                    edge = tail["published_at"] + 1
                    with pytest.raises(ValueError, match="v2 closing publication"):
                        verify_publications(row)
                    # Historical producer evidence used explicit opt-in v1,
                    # not the v2 schema that forbids closing publication.
                    v1 = copy.deepcopy(row)
                    v1.pop("publication_schema")
                    for p in v1["publications"]:
                        p.pop("status")
                    pubs = verify_publications(v1)
                assert published_before([journal.readings[1]], pubs, edge) is None
            finally:
                release.set()
                if not eyes.closing:
                    await eyes.__aexit__(None, None, None)
                frames.put_nowait(image.copy())

    asyncio.run(asyncio.wait_for(exercise(), 5))


def test_integrated_producer_drains_and_records_terminal_unpublished():
    # Latest main includes the reviewed closing discard. This is the actual
    # producer, not the deterministic seam below.
    exercise_inflight_close(True)


def test_historical_closing_publication_remains_observed_not_consumable(monkeypatch):
    # Old producer semantics assigned a completed observation during closing.
    # Preserve faithful v1 auditing of that behavior; v2 explicitly rejects it.
    async def old_policy(eyes):
        try:
            for _ in range(2):
                frame = await eyes.feed.get(seq=eyes.seq)
                eyes.seq = frame.seq
                obs = await eyes.encode(frame)
                eyes.latest = obs
                eyes.signal.set()
        finally:
            eyes.signal.set()

    monkeypatch.setattr(DuplexEyes, "produce", old_policy)
    exercise_inflight_close(False)


def test_parent_drop_on_close_is_terminal_not_a_publication(monkeypatch):
    # Minimal deterministic parent-policy seam reproduces a closing discard
    # *after* actual Completed Reader and Instrumented.encode return.
    async def drop_policy(eyes):
        try:
            for _ in range(2):
                frame = await eyes.feed.get(seq=eyes.seq)
                eyes.seq = frame.seq
                obs = await eyes.encode(frame)
                if eyes.closing:
                    return
                eyes.latest = obs
                eyes.signal.set()
        finally:
            eyes.signal.set()

    monkeypatch.setattr(DuplexEyes, "produce", drop_policy)
    exercise_inflight_close(True)


def test_actual_encoder_fault_wakeup_never_fabricates_publication():
    class FaultVision(FakeVision):
        calls = 0

        def see(self, rgb):
            self.calls += 1
            if self.calls == 2:
                raise RuntimeError("deliberate encoding failure")
            return super().see(rgb)

    async def exercise():
        frames = asyncio.Queue()
        journal = Journal()
        image = np.zeros((32, 32, 3), np.uint8)
        async with BrowserLatest(frames.get, journal) as source:
            _, eyes = components("paced", source, FaultVision(), journal, publication_audit=True)
            with pytest.raises(RuntimeError, match="deliberate encoding failure"):
                async with eyes:
                    frames.put_nowait(image)
                    await eyes.get(0)
                    frames.put_nowait(np.full_like(image, 255))
                    await asyncio.wait([eyes.worker])
                    assert len(journal.publications) == len(journal.readings) == 1
                    with pytest.raises(RuntimeError, match="deliberate encoding failure"):
                        await eyes.get(0)
            frames.put_nowait(image.copy())
            assert len(journal.publications) == 1

    asyncio.run(asyncio.wait_for(exercise(), 5))


def test_real_upstream_fault_in_flight_never_invents_completed_reading():
    entered, release = threading.Event(), threading.Event()

    class GatedVision(FakeVision):
        calls = 0

        def see(self, rgb):
            self.calls += 1
            if self.calls == 2:
                entered.set()
                if not release.wait(2):
                    raise RuntimeError("test release timeout")
            return super().see(rgb)

    async def exercise():
        image = np.zeros((32,32,3),np.uint8)
        journal = Journal()
        fail = asyncio.Event()
        allow_second = asyncio.Event()
        counter = 0

        async def grab():
            nonlocal counter
            counter += 1
            if counter == 1:
                return image
            if counter == 2:
                await allow_second.wait()
                return np.full_like(image,255)
            await fail.wait()
            raise OSError("upstream failed during reader")

        try:
            with pytest.raises(OSError,match="upstream failed"):
                async with BrowserLatest(grab,journal) as source:
                    _,eyes=components("paced",source,GatedVision(),journal,publication_audit=True)
                    await eyes.__aenter__()
                    first=await eyes.get(0)
                    allow_second.set()
                    assert await asyncio.to_thread(entered.wait,1)
                    fail.set()
                    await asyncio.wait([source.worker])
                    # Actual terminal watch wakes immediately before Reader drain.
                    with pytest.raises(RuntimeError):
                        await eyes.get(0,seq=first.frame.seq)
                    release.set()
                    await asyncio.wait([eyes.worker])
                    assert len(journal.readings)==len(journal.publications)==1
                    assert journal.publications[0]["status"]=="published"
                    assert eyes.latest.frame.seq==first.frame.seq
                    assert verify_publications(journal_row(journal))
                    with pytest.raises(RuntimeError):
                        await eyes.__aexit__(None,None,None)
        finally:
            release.set()

    asyncio.run(asyncio.wait_for(exercise(),5))


def minimal():
    return {
        "publication_audit": True,
        "captures": [{"seq": 1, "start": 1, "end": 2}, {"seq": 2, "start": 6, "end": 7}],
        "readings": [
            {"seq": 1, "source": 1, "source_start": 1, "reason": "normal",
             "generation": 0, "entry_seq": 1, "entry": 3, "start": 3, "end": 4},
            {"seq": 2, "source": 1, "source_start": 1, "reason": "cache",
             "generation": 0, "entry_seq": 2, "entry": 7, "start": 7, "end": 8},
        ],
        "publications": [
            {"seq": 1, "source": 1, "generation": 0, "fresh_generation": 0,
             "published_at": 5, "closing": False},
            {"seq": 2, "source": 1, "generation": 0, "fresh_generation": 0,
             "published_at": 9, "closing": False},
        ],
        "reads": [{"seq": 1, "source": 1, "generation": 0, "end": 5.1}],
        "rejects": [],
    }


def test_exact_right_edge_margin_and_legacy_unknown():
    row = minimal()
    p = verify_publications(row)
    for right in (4.9, 5, 5.0000005, 5.000001):
        assert published_before(row["readings"], p, right) is None
    assert published_before(row["readings"], p, 5.000002) == 1
    assert verify_publications({}) is None
    with pytest.raises(ValueError):
        verify_publications({"publications": []})


@pytest.mark.parametrize("mutation", [
    lambda d:d.pop("publications"),
    lambda d:d["publications"].pop(),
    lambda d:d["publications"][0].update(seq=True),
    lambda d:d["publications"][0].update(published_at=float("nan")),
    lambda d:d["publications"][0].update(published_at=3.9),
    lambda d:d["publications"][0].update(published_at=7.2),
    lambda d:d["publications"][1].update(source=2),
    lambda d:d["publications"][1].update(generation=1),
    lambda d:d["publications"][0].update(closing=True),
    lambda d:d["publications"][0].update(fresh_generation=1),
    lambda d:d["reads"][0].update(end=4.9),
    lambda d:d["reads"][0].update(source=2),
    lambda d:d["captures"].append(d["captures"][0]),
    lambda d:d["readings"].append(d["readings"][0]),
    lambda d:d["readings"][1].update(source_start=6),
    lambda d:d["captures"][0].update(seq=True),
    lambda d:d["readings"][0].update(source=True),
    lambda d:d["readings"][0].update(generation=False),
    lambda d:d["reads"][0].update(seq=True),
    lambda d:d["captures"][0].update(end=4.1),
    lambda d:d["readings"][0].update(source_start=True),
])
def test_malformed_publication_evidence_rejected(mutation):
    d = minimal()
    mutation(d)
    with pytest.raises(ValueError):
        verify_publications(d)


def test_publication_generation_and_closing_are_sticky():
    d = minimal()
    d["reads"] = []
    d["publications"][0]["fresh_generation"] = 1
    with pytest.raises(ValueError, match="regressed"):
        verify_publications(d)
    d = minimal()
    d["reads"] = []
    d["publications"][0]["closing"] = True
    with pytest.raises(ValueError, match="regressed"):
        verify_publications(d)


def test_design_prospectively_opt_in_and_old_order_identical():
    old = pulse_order("wall")
    new = pulse_order("wall", publication_audit=True)
    assert len(old) == len(new) == 24
    assert all("publication_audit" not in x for x in old)
    assert all(x["publication_audit"] is True and x["publication_schema"] == PUBLICATION_SCHEMA
               for x in new)
    assert [{k:v for k,v in x.items() if k not in ("publication_audit", "publication_schema")}
            for x in new] == old
    v1 = pulse_order("wall", publication_audit=True, publication_schema=None)
    assert all(x["publication_audit"] is True and "publication_schema" not in x for x in v1)
    assert verify_pulse_design({"suite": "passive-pulse", "order": old}) == old
    assert verify_pulse_design({"suite": "passive-pulse", "order": v1}) == v1
    assert verify_pulse_design({"suite": "passive-pulse", "order": new}) == new
    with pytest.raises(ValueError, match="manifest"):
        verify_publication_design_row(new[0], v1[0])
    new[1]["publication_audit"] = 1
    with pytest.raises(ValueError):
        verify_pulse_design({"suite": "passive-pulse", "order": new})


def pulse_row():
    """Synthetic complete 8-window row through the real offline recheck entry."""
    row = {"run":"p01-paced", "goal":"A", "language_error":None, "command":COMMAND,
           "mode":"paced", "duration_ms":40, "expected_centers":[[16,16],[48,16]],
           "decoding":[{"start":0, "end":900, "published":[[0,"A"]]}],
           "captures":[], "readings":[], "rejects":[], "reads":[], "observed_ms":900,
           "timings":{"reader":[]}, "producer":{"target_roi":0,"watchdog":0},
           "windows":[], "publication_audit":True, "publications":[]}
    states = {}
    for i in range(8):
        seq, b, state = i+1, i*100, 1-i%2
        rgb = str(state)
        states[rgb] = state  # synthetic independent label
        row["captures"].append({"seq":seq,"start":b+12,"end":b+13,"rgb":rgb})
        row["readings"].append({"seq":seq,"source":seq,"source_start":b+12,"reason":"normal",
                                "generation":0,"entry_seq":seq,"entry":b+14,"start":b+14,"end":b+20,
                                "scores":[.9]+[0]*28,"cells":[state]+[0]*28})
        row["timings"]["reader"].append({"start":b+14,"submitted":b+19,"cuda_ms":1})
        row["windows"].append({"state":state,"begin":b,"ack":b+10,"until":b+100,
                               "busy":True,"captured":[seq],"encoded":[seq],"matched":seq,
                               "latency_ms":10,"miss":None})
        # Deliberate synthetic equality at one right edge tests diagnostics only.
        row["publications"].append({"seq":seq,"source":seq,"generation":0,
                                    "fresh_generation":0,"closing":False,
                                    "published_at":b+(100 if i==0 else 21)})
    return row, states


def test_original_pulse_score_preserved_and_publication_diagnostic_separate():
    row, states = pulse_row()
    old = copy.deepcopy(row)
    old.pop("publication_audit")
    old.pop("publications")
    legacy = recheck(old, states)
    audited = recheck(row, states)
    assert all(x["strict"] is not None for x in legacy)
    assert [{k:v for k,v in x.items() if k not in ("strict_published","visible_published")}
            for x in audited] == legacy
    assert audited[0]["strict_published"] is None
    assert all(x["strict_published"] is not None for x in audited[1:])


def test_optional_aggregate_is_additive_and_no_mixed_evidence():
    rows, legacy_rows, details, legacy_details = [], [], [], []
    for i, mode_duration in enumerate((("paced",40),("paced",75),("priority",40),("priority",75))):
        row, states = pulse_row()
        row.update(run=f"synthetic-{i}",mode=mode_duration[0],duration_ms=mode_duration[1])
        old = copy.deepcopy(row)
        old.pop("publication_audit")
        old.pop("publications")
        rows.append(row)
        legacy_rows.append(old)
        details.extend(recheck(row, states))
        legacy_details.extend(recheck(old, states))
    old = per_arm(legacy_rows, legacy_details)
    new = per_arm(rows, details)
    assert set(old) == set(new)
    for arm, entry in new.items():
        assert entry["detected"] == 8 and entry["strict_published"] == 7
        assert {k:v for k,v in entry.items() if k not in
                ("strict_published","visible_published")} == old[arm]
    # An optional record cannot silently fall back to a legacy aggregate row.
    details[0].pop("strict_published")
    with pytest.raises(ValueError, match="mixed"):
        per_arm(rows, details)


def terminal_fixture():
    row = minimal()
    row["publication_schema"] = PUBLICATION_SCHEMA
    for pub in row["publications"]:
        pub["status"] = "published"
    tail = row["publications"][-1]
    tail["terminal_at"] = tail.pop("published_at")
    tail.update(status="terminal_unpublished", terminal_reason="closing", closing=True)
    return row


def test_v2_terminal_unpublished_not_a_ready_hit_and_v1_preserved():
    row = terminal_fixture()
    verified = verify_publications(row)
    assert verified[2]["source"] == 1 and "published_at" not in verified[2]
    assert published_before([row["readings"][1]], verified, 20) is None
    assert published_before([row["readings"][0]], verified, 20) == 1
    assert verify_publications(minimal())[2]["published_at"] == 9


def test_v2_closing_publication_cannot_be_forged_but_explicit_v1_remains_compatible():
    row = terminal_fixture()
    tail = row["publications"][-1]
    tail["published_at"] = tail.pop("terminal_at")
    tail.pop("terminal_reason")
    tail["status"] = "published"
    with pytest.raises(ValueError, match="v2 closing publication"):
        verify_publications(row)

    # This is a separately constructed historical flag-only schema; an actual
    # v2 manifest would reject a row claiming v1 (see design checks above).
    legacy = copy.deepcopy(row)
    legacy.pop("publication_schema")
    for pub in legacy["publications"]:
        pub.pop("status")
    verified = verify_publications(legacy)
    assert verified[2]["closing"] is True and verified[2]["published_at"] == 9
    assert published_before([legacy["readings"][1]], verified, 20) is None
    legacy["reads"].append({"seq": 2, "source": 1, "generation": 0, "end": 10})
    with pytest.raises(ValueError, match="consumer before/without valid publication"):
        verify_publications(legacy)


@pytest.mark.parametrize("mutation", [
    lambda d:d.pop("publication_schema"),
    lambda d:d.update(publication_schema=None),
    lambda d:d.update(publication_schema="made-up"),
    lambda d:d["publications"][-1].update(published_at=9),
    lambda d:d["publications"][-1].pop("terminal_at"),
    lambda d:d["publications"][-1].update(terminal_at=7.9),
    lambda d:d["publications"][-1].update(closing=False),
    lambda d:d["publications"][-1].update(terminal_reason="stale_generation"),
    lambda d:d["publications"][-1].update(terminal_reason="producer_stopped"),
    lambda d:d["publications"][-1].update(terminal_reason="inferred"),
    lambda d:d["publications"][-1].update(source=2),
    lambda d:d["publications"][-1].update(generation=1),
    lambda d:d["reads"].append({"seq":2,"source":1,"generation":0,"end":10}),
    lambda d:d["publications"][0].update(status="terminal_unpublished",terminal_at=5,terminal_reason="producer_fault"),
    lambda d:d.update(publication_audit_error="signal outcome unknown"),
])
def test_unpublished_tamper_and_consumer_rejected(mutation):
    row = terminal_fixture()
    mutation(row)
    with pytest.raises(ValueError):
        verify_publications(row)


def test_unpublished_tail_cannot_become_cache_source():
    row = terminal_fixture()
    earlier = row["publications"][0]
    earlier.pop("published_at")
    earlier.update(status="terminal_unpublished",terminal_at=5,terminal_reason="producer_fault")
    with pytest.raises(ValueError, match="terminal reading"):
        verify_publications(row)


@pytest.mark.parametrize("reason", ["producer_fault","producer_cancelled","stale_generation","published_stale"])
def test_disposition_after_completed_encode_on_fault_cancel_or_new_generation(monkeypatch, reason):
    # A deterministic post-encode seam checks the wrapper's responsibility;
    # it does not change production policy or simulate unfinished Reader work.
    async def controlled(eyes):
        try:
            for i in range(2):
                frame = await eyes.feed.get(seq=eyes.seq)
                eyes.seq = frame.seq
                obs = await eyes.encode(frame)
                if i:
                    if reason == "producer_fault":
                        raise RuntimeError("post-encode fault")
                    if reason == "producer_cancelled":
                        raise asyncio.CancelledError
                    eyes.request_fresh()
                    if reason == "stale_generation":
                        return
                eyes.latest = obs
                eyes.signal.set()
        finally:
            eyes.signal.set()

    async def exercise():
        frames = asyncio.Queue()
        journal = Journal()
        image = np.zeros((32,32,3),np.uint8)
        async with BrowserLatest(frames.get,journal) as source:
            _, eyes = components("paced", source, FakeVision(), journal, publication_audit=True)
            await eyes.__aenter__()
            frames.put_nowait(image)
            await eyes.get(0)
            frames.put_nowait(np.full_like(image,255))
            await asyncio.wait([eyes.worker])
            assert len(journal.readings) == len(journal.publications) == 2
            last = journal.publications[-1]
            pubs = verify_publications(journal_row(journal))
            if reason == "published_stale":
                assert last["status"] == "published" and eyes.latest.frame.seq == 2
                assert last["generation"] < last["fresh_generation"]
                assert published_before([journal.readings[1]],pubs,last["published_at"]+1) is None
            else:
                assert eyes.latest.frame.seq == 1 and last["status"] == "terminal_unpublished"
                assert last["terminal_reason"] == reason and "published_at" not in last
                assert published_before([journal.readings[1]],pubs,last["terminal_at"]+1) is None
            if reason == "producer_fault":
                with pytest.raises(RuntimeError, match="post-encode fault"):
                    await eyes.__aexit__(None,None,None)
            elif reason == "producer_cancelled":
                with pytest.raises(asyncio.CancelledError):
                    await eyes.__aexit__(None,None,None)
            else:
                await eyes.__aexit__(None,None,None)
            frames.put_nowait(image.copy())

    monkeypatch.setattr(DuplexEyes,"produce",controlled)
    asyncio.run(asyncio.wait_for(exercise(),5))


def test_recording_failure_after_actual_signal_is_unknown_not_unpublished(monkeypatch):
    def fail_identity(*_):
        raise RuntimeError("recording failed after actual signal")

    async def exercise():
        frames = asyncio.Queue()
        journal = Journal()
        image = np.zeros((32,32,3),np.uint8)
        async with BrowserLatest(frames.get,journal) as source:
            _,eyes = components("paced",source,FakeVision(),journal,publication_audit=True)
            with pytest.raises(RuntimeError, match="recording failed"):
                async with eyes:
                    frames.put_nowait(image)
                    await asyncio.wait([eyes.worker])
                    assert eyes.latest.frame.seq == 1
                    assert len(journal.readings)==1 and not journal.publications
                    with pytest.raises(ValueError, match="outcome unknown"):
                        verify_publications(journal_row(journal))
            frames.put_nowait(image.copy())

    monkeypatch.setattr(PublicationScheduledEyes,"_identity",fail_identity)
    asyncio.run(asyncio.wait_for(exercise(),5))


def test_terminal_unpublished_legacy_match_does_not_add_publication_hit():
    row,states=pulse_row()
    legacy = recheck(row,states)
    row["publication_schema"]=PUBLICATION_SCHEMA
    for pub in row["publications"]:
        pub["status"]="published"
    tail=row["publications"][-1]
    tail.pop("published_at")
    tail.update(status="terminal_unpublished",terminal_reason="closing",
                terminal_at=row["observed_ms"]+0.5,closing=True)
    events=recheck(row,states)
    assert [e["strict"] for e in events]==[e["strict"] for e in legacy]
    assert events[-1]["strict"]==8 and events[-1]["strict_published"] is None
    assert events[-1]["visible_published"] is None


def test_v2_reading_dispositions_are_not_window_counts_and_v1_summary_unchanged():
    rows, details, legacy_rows, legacy_details = [], [], [], []
    for i,(mode,duration) in enumerate((("paced",40),("paced",75),("priority",40),("priority",75))):
        row,states=pulse_row()
        row.update(run=f"disposition-{i}",mode=mode,duration_ms=duration)
        v1=copy.deepcopy(row)
        legacy_rows.append(v1)
        legacy_details.extend(recheck(v1,states))
        row["publication_schema"]=PUBLICATION_SCHEMA
        for pub in row["publications"]:
            pub["status"]="published"
        tail=row["publications"][-1]
        tail.pop("published_at")
        tail.update(status="terminal_unpublished",terminal_reason="closing",
                    closing=True,terminal_at=row["observed_ms"]+1)
        rows.append(row)
        details.extend(recheck(row,states))
    v1=per_arm(legacy_rows,legacy_details)
    v2=per_arm(rows,details)
    assert all("reading_dispositions" not in entry for entry in v1.values())
    for arm,entry in v2.items():
        assert entry["detected"] == v1[arm]["detected"] == 8
        assert entry["strict_published"] == v1[arm]["strict_published"] - 1
        assert entry["reading_dispositions"] == {
            "published": 7, "terminal_unpublished": 1,
            "terminal_reasons": {"closing":1}}


@pytest.fixture(scope="module")
def public_v2_counterexamples():
    # All mutations are synthetic in-memory copies of an already-public legacy
    # archive. Never overwrite the gzip, infer a real publication or label PNGs.
    from openskydive.paired.archive import archived
    from openskydive.paired.pulse_audit import archived_pulses
    metadata, rows, _ = archived("pulse02")
    order = metadata["manifest"]["order"]
    for row, item in zip(rows, order, strict=True):
        for dst in (row, item):
            dst.update(publication_audit=True, publication_schema=PUBLICATION_SCHEMA)
        row["publications"] = [
            {"seq": o["seq"], "source": o["source"], "generation": o["generation"],
             "fresh_generation": o["generation"], "closing": False,
             "status": "published", "published_at": round(o["end"] + 0.001, 6)}
            for o in row["readings"]
        ]
    verify_pulse_design(metadata["manifest"])
    for row, item in zip(rows, order, strict=True):
        verify_publication_design_row(row, item)
    baseline = archived_pulses(rows)
    return rows, baseline


def test_native_v2_passive_pulse_has_no_generation_change(public_v2_counterexamples):
    from openskydive.paired.pulse_audit import archived_pulses

    rows, _ = public_v2_counterexamples
    rows = copy.deepcopy(rows)
    row = next(r for r in rows if r["run"] == "p01-paced")
    assert row["windows"][0]["matched"] == 22
    for publication in row["publications"]:
        if publication["seq"] >= 22:
            publication["fresh_generation"] = 1
    # A shared producer can publish a stale prediction, but this passive
    # schedule has no action or fresh-frame request to explain the advance.
    assert verify_publications(row)
    with pytest.raises(ValueError, match="generation change in passive pulse"):
        archived_pulses(rows)


@pytest.mark.parametrize("change", ["early_cutoff", "late_goal", "extra_decode"])
def test_native_v2_pulse_waits_for_goal_and_decoder(public_v2_counterexamples, change):
    from openskydive.paired.pulse_audit import archived_pulses

    rows, _ = public_v2_counterexamples
    rows = copy.deepcopy(rows)
    row = next(r for r in rows if r["run"] == "p01-paced")
    last = row["windows"][-1]["until"]
    assert last < row["decoding"][0]["end"] <= row["observed_ms"]
    if change == "early_cutoff":
        row["observed_ms"] = last
    elif change == "late_goal":
        row["decoding"][0]["published"][0][0] = last
    else:
        row["decoding"].append(copy.deepcopy(row["decoding"][0]))
    with pytest.raises(ValueError, match="passive decode"):
        archived_pulses(rows)


@pytest.mark.parametrize("change", [{"entry_seq": 74}, {"entry": 1377.3013}])
def test_v2_public_archive_rejects_forged_entry(public_v2_counterexamples, change):
    from openskydive.paired.pulse_audit import archived_pulses
    rows, _ = public_v2_counterexamples
    rows = copy.deepcopy(rows)
    r = next(row for row in rows if row["run"] == "p01-paced")
    assert any(o["entry_seq"] < o["seq"] for o in r["readings"])
    assert r["windows"][0]["matched"] == 22
    next(o for o in r["readings"] if o["seq"] == 22).update(change)
    with pytest.raises(ValueError, match="entry"):
        archived_pulses(rows)


def closing_tail(row, at):
    tail = row["publications"][-1]
    tail.pop("published_at")
    tail.update(status="terminal_unpublished", terminal_at=at, terminal_reason="closing", closing=True)
    return tail


def test_v2_public_archive_rejects_terminal_prior_to_observation_end(public_v2_counterexamples):
    from openskydive.paired.pulse_audit import archived_pulses
    rows, _ = public_v2_counterexamples
    rows = copy.deepcopy(rows)
    r = next(row for row in rows if row["run"] == "p01-paced")
    at = r["publications"][-1]["published_at"]
    assert at < r["observed_ms"]
    closing_tail(r, at)
    with pytest.raises(ValueError, match="terminal.*observation"):
        archived_pulses(rows)


def test_v2_public_archive_rejection_needs_published_evidence(public_v2_counterexamples):
    from openskydive.paired.pulse_audit import archived_pulses
    rows, _ = public_v2_counterexamples
    rows = copy.deepcopy(rows)
    r = next(row for row in rows if row["run"] == "p01-paced")
    tail = closing_tail(r, r["observed_ms"] + 0.01)
    obs = r["readings"][-1]
    assert obs["reason"] == "cache" and obs["seq"] == tail["seq"] == 74
    r["rejects"].append({"start": r["observed_ms"], "end": r["observed_ms"] + 0.02,
                         "seq": obs["seq"], "source": obs["source"], "min_seq": obs["source"],
                         "generation": obs["generation"], "after": 0, "boundary": 0})
    with pytest.raises(ValueError, match="rejection.*publication"):
        archived_pulses(rows)


def test_v2_public_archive_rejects_late_hit_created_by_extending_measurement(public_v2_counterexamples):
    from openskydive.paired.pulse_audit import archived_pulses, matching
    rows, baseline = public_v2_counterexamples
    rows = copy.deepcopy(rows)
    r = next(row for row in rows if row["run"] == "p01-paced")
    w = r["windows"][-1]
    assert w["miss"] == "late" and baseline["summary"]["paced-40"]["strict_published"] == 20
    # Recompute the self-consistent claimed labels/counts as in the negative
    # control. The fault is the extended measurement, not stale cached totals.
    states = {}
    for row in rows:
        images = {f["seq"]: f["rgb"] for f in row["captures"]}
        for prior in row["windows"]:
            for seq in prior["captured"]:
                states[images[seq]] = prior["state"]
    left, right = w["ack"], r["observed_ms"] + 0.1
    strict = {f["seq"] for f in r["captures"] if left <= f["start"] <= f["end"] < right
              and states[f["rgb"]] == w["state"]}
    encodes = [o for o in r["readings"] if o["reason"] != "cache" and o["source"] in strict]
    matches = [o for o in encodes if o["end"] < right and matching(o, r["expected_centers"][w["state"]])]
    assert matches[0]["seq"] == 41
    decode = r["decoding"][0]
    w.update(until=right, captured=sorted(strict), encoded=[o["seq"] for o in encodes],
             matched=41, miss=None, latency_ms=round(matches[0]["end"] - left, 3),
             busy=decode["start"] <= left and right <= decode["end"])
    with pytest.raises(ValueError, match="window.*observation"):
        archived_pulses(rows)


@pytest.mark.parametrize("change", [{"entry_seq": 1}, {"entry_seq": True}, {"entry": 6.9}, {"entry": 7.1}])
def test_v2_rejects_bad_entry_before_reading_even_without_full_pulse(change):
    row = terminal_fixture()
    row["readings"][1].update(change)
    with pytest.raises(ValueError, match="entry"):
        verify_publications(row)


def test_v2_missing_entry_and_cutoff_are_not_legacy_downgrades():
    row = terminal_fixture()
    del row["readings"][0]["entry_seq"]
    with pytest.raises(ValueError, match="entry"):
        verify_publications(row)
    row, states = pulse_row()
    row["publication_schema"] = PUBLICATION_SCHEMA
    for pub in row["publications"]:
        pub["status"] = "published"
    assert recheck(row, states)
    del row["observed_ms"]
    with pytest.raises(ValueError, match="observation measurement"):
        recheck(row, states)
    # Old no-publication evidence without the newly required cutoff remains
    # readable; this is not permitted under a prospectively declared v2.
    for key in ("publication_audit", "publication_schema", "publications"):
        del row[key]
    for r in row["readings"]:
        del r["entry_seq"]
    assert recheck(row, states)


def test_v2_closing_terminal_cutoff_is_lower_bound_not_exact_time():
    row, states = pulse_row()
    row["publication_schema"] = PUBLICATION_SCHEMA
    for pub in row["publications"]:
        pub["status"] = "published"
    cutoff = row["observed_ms"]
    closing_tail(row, cutoff)
    assert recheck(row, states)[-1]["strict_published"] is None
    row["publications"][-1]["terminal_at"] = cutoff + 10
    assert recheck(row, states)[-1]["strict_published"] is None
    row["publications"][-1]["terminal_at"] = cutoff - 0.001
    with pytest.raises(ValueError, match="terminal.*observation"):
        verify_publications(row)


def test_published_cache_rejection_valid_but_not_before_signal():
    row = minimal()
    row["publication_schema"] = PUBLICATION_SCHEMA
    for p in row["publications"]:
        p["status"] = "published"
    row["rejects"].append({"seq":2,"source":1,"generation":0,"end":9.001})
    assert verify_publications(row)
    row["rejects"][0]["end"] = 8.999
    with pytest.raises(ValueError, match="rejection.*publication"):
        verify_publications(row)
