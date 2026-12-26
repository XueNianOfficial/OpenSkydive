"""CPU-only fixtures. No model loading, GPU admission, browser or live scores."""

import asyncio
import threading
from collections import Counter
from copy import deepcopy
from math import nextafter

import numpy as np
import pytest
import torch

from openskydive.duplex.streams import DuplexEyes
from openskydive.overlap.disclosure import fingerprint
from openskydive.paired import ROOT
from openskydive.paired.archive import ARCHIVE, archived
from openskydive.paired.bridge import components
from openskydive.paired.evidence import digest, load
from openskydive.paired.exposure import stamp_ns
from openskydive.paired.record import BrowserLatest, Journal, Prediction
from openskydive.relay.model import View
from openskydive.transient.consumer import ROLES, SCHEMA
from openskydive.transient.consumption_audit import check_subscription, route
from openskydive.transient.consumption_plan import (
    DOCS,
    LAYOUTS,
    ORDER,
    child_environment,
    design,
    warmups,
)
from openskydive.transient.consumption_run import scheduled
from openskydive.transient.consumption_score import (
    analyze,
    contrast,
    correct,
    disagreements,
    downstream,
    followup,
    paired,
    score_trial,
)
from openskydive.transient.review import endpoints


def test_bilingual_frozen_schedule_and_environment():
    items = design()
    for relative, expected in DOCS.items():
        assert digest(ROOT / relative) == expected
        page = (ROOT / relative).read_text(encoding="utf8")
        assert ORDER in page
        for seed, ms, ab, ba in LAYOUTS:
            assert f"| {seed} | {ms} | {ab} | {ba} |" in page
    assert len(items) == len({r["run"] for r in items}) == 72
    assert (
        fingerprint(
            [
                [r[k] for k in ("seed", "duration_ms", "pair", "role", "mode")]
                for r in items
            ]
        )
        == ORDER
    )
    assert Counter((r["duration_ms"], r["role"], r["mode"]) for r in items) == {
        (ms, role, mode): 6
        for ms in (40, 75)
        for role in "POC"
        for mode in ("paced", "priority")
    }
    assert [r["role"] for r in warmups()] == list("POC")
    assert all(
        (r["seed"], r["mode"], r["duration_ms"]) == (7650, "paced", 40)
        for r in warmups()
    )
    env = child_environment("only-device", "nonce")
    assert env["CUDA_VISIBLE_DEVICES"] == "only-device"
    assert (
        env["OMP_NUM_THREADS"] == env["MKL_NUM_THREADS"] == env["HF_HUB_OFFLINE"] == "1"
    )


class FakeReader:
    def __init__(self):
        self.calls = 0

    def see(self, rgb):
        self.calls += 1
        scores = torch.zeros(29)
        if rgb[0, 0, 0] < 2:
            scores[0 if rgb[0, 0, 0] == 0 else 12] = 0.5
        return View(scores, torch.arange(29))


async def wait_for_step(predicate, eyes):
    async with asyncio.timeout(3):
        while not predicate():
            if eyes.listener and eyes.listener.done():
                eyes.listener.result()
            eyes._check_producer()
            await asyncio.sleep(0)


def live_row(j, role, when, end):
    return {
        "role": role,
        "publication_audit": True,
        "observed_ms": end,
        "background_at": when,
        "windows": [{"until": when}],
        **{k: v for k, v in vars(j).items() if k not in ("frames", "origin")},
        "captures": [
            {"seq": f.seq, "start": j.at(f.start), "end": j.at(f.end)} for f in j.frames
        ],
    }


@pytest.mark.parametrize("mode", ("paced", "priority"))
@pytest.mark.parametrize("role", ROLES)
def test_live_subscription_get_locate_and_cache_do_not_invalidate(
    monkeypatch, role, mode
):
    fetches, routes = [], []
    get, locate = DuplexEyes.get, View.locate

    async def fetch(self, after, seq=0, **kw):
        fetches.append((seq, after, kw))
        return await get(self, after, seq, **kw)

    def traced(view, goal):
        routes.append((view, goal))
        return locate(view, goal)

    monkeypatch.setattr(DuplexEyes, "get", fetch)
    monkeypatch.setattr(View, "locate", traced)

    async def exercise():
        frames, j, reader = asyncio.Queue(), Journal(), FakeReader()
        async with BrowserLatest(frames.get, j) as source:
            item = {"mode": mode, "role": role}
            eyes = scheduled(item, source, reader, j)
            baseline_mode, baseline = components(
                mode, source, reader, Journal(), publication_audit=True
            )
            assert baseline.mode == eyes.mode and baseline_mode.continuous
            async with eyes:
                frames.put_nowait(np.zeros((32, 32, 3), np.uint8))
                initial = await eyes.get(0)
                assert initial.frame.seq == 1
                with pytest.raises(ValueError):
                    eyes.subscribe()
                eyes.demand(1, "A")
                eyes.subscribe()
                with pytest.raises(ValueError):
                    eyes.subscribe()
                assert (eyes.listener is None) == (role == "P")
                assert (eyes.pending is None) == (role == "P")
                when = j.at()
                for i, x in enumerate((0, 1, 1, 2, 2), 2):
                    frames.put_nowait(np.full((32, 32, 3), x, np.uint8))
                    await wait_for_step(
                        lambda i=i: (
                            len(j.publications) == i
                            and (role == "P" or eyes.position == i)
                        ),
                        eyes,
                    )
                with pytest.raises(RuntimeError, match="must never request"):
                    eyes.request_fresh()
                j.decoding.append({"end": j.at()})
                eyes.stop()
                end = j.at()
            assert eyes.worker.done()
            if eyes.listener:
                assert eyes.listener.done()
            frames.put_nowait(np.zeros((32, 32, 3), np.uint8))
        row = live_row(j, role, when, end)
        check_subscription(row)
        assert reader.calls == 3 and eyes.cache_hits == 3
        assert eyes._fresh_generation == 0 and eyes._fresh_after == 0
        assert len(row["reads"]) == 1 and not row["rejects"]
        assert row["boundaries"] == row["effects"] == row["receipts"] == []
        log = row["subscription"]
        assert not log["tail"] and not any(n["coalesced"] for n in log["notifications"])
        assert [q["source"] for q in log["wakes"]] == (
            [] if role == "P" else [1, 3, 3, 5, 5]
        )
        if role == "C":
            assert fetches[1:] == [(i, 0, {"require_fresh": True}) for i in range(1, 6)]
            assert [q["decision"]["kind"] for q in log["wakes"]] == [
                "open",
                "page",
                "page",
                "missing",
                "missing",
            ]
            assert (
                log["wakes"][0]["read"]["cached"]
                and log["wakes"][0]["read"]["source"] == 1
            )
            assert any(v is initial.view and key == "A" for v, key in routes)
        else:
            assert len(fetches) == 1
            assert all("read" not in q and "decision" not in q for q in log["wakes"])

    asyncio.run(asyncio.wait_for(exercise(), 6))


def test_inflight_close_drains_without_fabricating_a_wake():
    started, release = threading.Event(), threading.Event()

    class Held(FakeReader):
        def see(self, rgb):
            if self.calls:
                started.set()
                assert release.wait(3)
            return super().see(rgb)

    async def exercise():
        frames, j = asyncio.Queue(), Journal()
        async with BrowserLatest(frames.get, j) as source:
            eyes = scheduled(warmups()[2], source, Held(), j)
            async with eyes:
                frames.put_nowait(np.zeros((32, 32, 3), np.uint8))
                await eyes.get(0)
                eyes.demand(1, "A")
                eyes.subscribe()
                when = j.at()
                frames.put_nowait(np.ones((32, 32, 3), np.uint8))
                assert await asyncio.to_thread(started.wait, 2)
                j.decoding.append({"end": j.at()})
                eyes.stop()
                end = j.at()
                asyncio.get_running_loop().call_soon(release.set)
            frames.put_nowait(np.zeros((32, 32, 3), np.uint8))
        row = live_row(j, "C", when, end)
        check_subscription(row)
        assert j.subscription["wakes"] == j.subscription["notifications"] == []
        assert j.publications[-1]["status"] == "terminal_unpublished"
        assert j.publications[-1]["terminal_reason"] == "closing"
        assert j.subscription["through_count"] == 1 and eyes.latest.frame.seq == 1
        for key in ("closing_at", "closing_set_at", "drained_at"):
            bad = deepcopy(row)
            bad["subscription"][key] = 0
            with pytest.raises(ValueError):
                check_subscription(bad)

    try:
        asyncio.run(asyncio.wait_for(exercise(), 6))
    finally:
        release.set()


@pytest.mark.parametrize("search,page", [(0.5, 0.5), (0.49, 0.5), (0.49, 0.49)])
def test_original_view_and_audited_route_match(search, page):
    view = Prediction(torch.zeros(29), torch.arange(29) + 23)
    view.scores[0] = search
    view.scores[12] = page
    raw = {"scores": view.scores.tolist(), "cells": view.cells.tolist()}
    try:
        kind, xy = view.locate("A")
    except LookupError:
        assert route(raw) == ("missing", None)
    else:
        assert route(raw) == (kind, list(xy))


@pytest.fixture(scope="module")
def old_rows():
    # Simulate downstream identities only on a test copy. The old archive has
    # no listener, so can never establish a new empirical measurement.
    _, rows, _ = archived("pulse03")
    sites = load(ARCHIVE / "pulse03-publication.json")["pixels"]
    return rows, sites


def synthetic(row, item, *, skip=(), tail=0):
    r = {**deepcopy(row), **item}
    role = item["role"]
    pubs = r["publications"]
    start = r["demands"][0][0]
    a = sum(p["published_at"] <= start for p in pubs)
    b = len(pubs)
    end = r["observed_ms"]
    log = r["subscription"] = {
        "role": role,
        "schema": SCHEMA,
        "start": start,
        "after_count": a,
        "start_seq": pubs[a - 1]["seq"],
        "stop": end,
        "through_count": b,
        "last_seq": pubs[-1]["seq"],
        "closing_set_at": end,
        "closing_at": end,
        "drained_at": end,
        "generation": 0,
        "wakes": [],
        "notifications": [],
        "tail": [],
    }
    if role == "P":
        return r
    log.update(listener_start=start, listener_end=end)
    cursor = log["start_seq"]
    readings = {o["seq"]: o for o in r["readings"]}
    pending = []
    for i, p in enumerate(pubs[a:], a + 1):
        at = p["published_at"]
        identity = {k: p[k] for k in ("seq", "source", "generation")}
        log["notifications"].append(
            {"seq": p["seq"], "at": at, "coalesced": bool(pending)}
        )
        if i - a in skip or i > b - tail:
            pending.append(p["seq"])
            continue
        w = {"observed_at": at, "published_count": i, **identity, "skipped": pending}
        if role == "C":
            source = readings[p["source"]]
            kind, xy = route(source)
            w["read"] = {
                "after": 0,
                "cursor": cursor,
                "require_fresh": True,
                "start": at,
                "end": at,
                **identity,
                "cached": p["seq"] != p["source"],
            }
            w["decision"] = {
                "at": at,
                "goal": "A",
                "score": source["scores"][0],
                "kind": kind,
                "xy": xy,
            }
        log["wakes"].append(w)
        cursor = p["seq"]
        pending = []
    log["tail"] = pending
    return r


@pytest.fixture
def trace(old_rows):
    return synthetic(old_rows[0][0], warmups()[2], skip=(1, 3, 4), tail=2)


def test_coalesced_pending_and_missing_lifetime(trace, old_rows):
    check_subscription(trace)
    sub = trace["subscription"]
    assert [len(x["skipped"]) for x in sub["wakes"][:2]] == [1, 2]
    assert len(sub["tail"]) == 2
    with pytest.raises(ValueError):
        check_subscription(old_rows[0][0])


@pytest.mark.parametrize(
    "key,value",
    [
        ("start", 0),
        ("after_count", True),
        ("start_seq", 1),
        ("through_count", 2),
        ("last_seq", 0),
        ("generation", False),
        ("role", "O"),
        ("stop", 1),
        ("closing_set_at", 1),
        ("closing_at", 1),
        ("drained_at", False),
        ("listener_start", 0),
        ("listener_end", 0),
        ("notifications", []),
        ("tail", []),
        ("schema", "unknown"),
        ("wakes", []),
        ("other", None),
    ],
)
def test_wrong_lifetime_rejected(trace, key, value):
    trace["subscription"][key] = value
    with pytest.raises(ValueError):
        check_subscription(trace)


@pytest.mark.parametrize(
    "field,key,value",
    [
        ("notice", "at", 0),
        ("notice", "seq", 0),
        ("notice", "coalesced", True),
        ("wake", "observed_at", 0),
        ("wake", "source", 0),
        ("wake", "seq", 0),
        ("wake", "generation", False),
        ("wake", "published_count", True),
        ("wake", "skipped", []),
        ("wake", "leak", "no"),
        ("read", "cursor", 0),
        ("read", "start", 0),
        ("read", "end", 10**6),
        ("read", "after", False),
        ("read", "seq", 0),
        ("read", "source", 0),
        ("read", "cached", 1),
        ("read", "generation", 1),
        ("read", "require_fresh", 1),
        ("decision", "goal", "B"),
        ("decision", "kind", "page"),
        ("decision", "score", 0),
        ("decision", "xy", [0, 0]),
        ("decision", "at", 0),
        ("decision", "at", 10**5),
    ],
)
def test_wrong_delivery_or_decision_rejected(trace, field, key, value):
    sub = trace["subscription"]
    w = sub["wakes"][0]
    target = {"notice": sub["notifications"][0], "wake": w, **w}[field]
    target[key] = value
    with pytest.raises(ValueError):
        check_subscription(trace)


def test_real_origin_and_delivery_must_both_pass_two_site_check(trace, old_rows):
    sites = deepcopy(old_rows[1]["7650"])
    events = score_trial(trace, sites)
    event = next(e for e in events if e["strict_downstream"]["consumed"])
    source = event["strict_published"]
    w = trace["windows"][event["index"]]
    wakes = trace["subscription"]["wakes"]
    first = next(q for q in wakes if q["source"] == source)
    duplicate = next(q for q in wakes if q["source"] == source and q["seq"] != source)
    assert duplicate["decision"]["at"] < w["until"]
    trace["subscription"]["wakes"] = [duplicate]
    assert (
        downstream(trace, sites, event, "strict")["consumed"]["seq"] == duplicate["seq"]
    )
    # Only the delivery image is unknown. Publication of the source still counts.
    trace["captures"][duplicate["seq"] - 1]["rgb"] = "unknown"
    sites["unknown"] = {"state": None}
    assert downstream(trace, sites, event, "strict")["miss"] == "not_observed_in_time"
    trace["subscription"]["wakes"] = [first]
    assert downstream(trace, sites, event, "strict")["consumed"]["seq"] == first["seq"]
    trace["captures"][source - 1]["rgb"] = "unknown"
    e = endpoints(trace, sites)[event["index"]]
    assert downstream(trace, sites, e, "strict")["consumed"] is None


@pytest.mark.parametrize("gap,expected", [(0, False), (1, False), (2, True)])
@pytest.mark.parametrize("stage", ["observed", "retrieved", "consumed"])
def test_exact_downstream_window_margin(trace, old_rows, gap, expected, stage):
    sites = old_rows[1]["7650"]
    event = next(
        e for e in score_trial(trace, sites) if e["strict_downstream"]["consumed"]
    )
    window = trace["windows"][event["index"]]
    t = (stamp_ns(window["until"]) - gap) / 1e6
    q = next(
        w
        for w in trace["subscription"]["wakes"]
        if w["seq"] == event["strict_published"]
    )
    trace["subscription"]["wakes"] = [q]
    if stage == "observed":
        q["observed_at"] = q["read"]["start"] = t
    if stage != "consumed":
        q["read"]["end"] = t
    q["decision"]["at"] = t
    e = downstream(trace, sites, event, "strict")
    assert (e[stage] is not None) is expected
    assert (e["consumed"] is not None) is expected


def test_all_in_window_proposals_including_wrong_old_sources(trace):
    w = trace["windows"][0]
    t = w["ack"]
    orig = deepcopy(trace["subscription"]["wakes"][0])
    d = orig["decision"]
    d.update(kind="open", at=t, xy=[0, 0])
    proposals = [deepcopy(orig)]
    d.update(kind="missing", xy=None)
    proposals.append(deepcopy(orig))
    d.update(kind="page", xy=[16, 16], at=w["until"])
    proposals.append(orig)
    trace["subscription"]["wakes"] = proposals
    counts = disagreements(trace, w)
    assert counts["proposals"] == counts["missing"] == len(counts["wrong"]) == 1
    assert counts["wrong"][0]["source_end_ns"] < 0
    assert correct({"kind": "open", "xy": [32, 32]}, [16, 16])
    assert not correct({"kind": "open", "xy": [nextafter(32.0, 33.0), 32]}, [16, 16])


def test_all_groups_rebuilt_from_a_synthetic_copy_with_known_latencies(old_rows):
    rows, sites = old_rows
    items = design()
    synthetic_rows = [
        synthetic(rows[i // 6 * 2 + i % 2], item) for i, item in enumerate(items)
    ]
    study = analyze(synthetic_rows, sites)
    assert len(study["events"]) == 72 and len(study["groups"]) == 12
    assert len(study["pairs"]["40"]) == 13
    for d, n in ((40, (25, 37)), (75, (33, 32))):
        for role in ROLES:
            for mode, expected in zip(("paced", "priority"), n, strict=True):
                group = study["groups"][f"{role}-{mode}-{d}"]
                assert group["strict"]["published"]["n"] == expected
                if role == "C":
                    assert group["strict"]["consumed"]["n"] == expected
                    assert group["reads"] == group["wakes"] == group["notifications"]
                else:
                    assert "consumed" not in group["strict"] and "reads" not in group
    for bad in (synthetic_rows[:-1], synthetic_rows[::-1]):
        with pytest.raises(ValueError):
            analyze(bad, sites)


def test_exposure_boundary_and_counts_for_both_misses():
    left = {
        (i // 16, i % 2, i % 16): {
            "exposure_ns": 40_000_000,
            "strict_publish_ns": None,
            "busy": True,
        }
        for i in range(48)
    }
    right = deepcopy(left)
    for i, k in enumerate(left):
        right[k]["exposure_ns"] += 1_500_000 + (i % 2)
        if i < 3:
            left[k]["strict_publish_ns"] = 30_000_000
        if i < 2 or i == 4:
            right[k]["strict_publish_ns"] = 29_999_999
    result = paired(left, right, "published")
    assert result["matched"]["pairs"] == len(result["excluded"]) == 24
    assert result["all"]["hits"] == {
        "both": 2,
        "left_only": 1,
        "right_only": 1,
        "neither": 44,
        "net": 0,
    }
    assert result["all"]["under_30_ms"]["right_only"] == 3
    assert result["all"]["median_right_minus_left_ms"] == -0.000001
    assert contrast([], "published")["median_right_minus_left_ms"] is None
    right.popitem()
    with pytest.raises(ValueError):
        paired(left, right, "published")


@pytest.mark.parametrize(
    "net,layouts,wrong,take",
    [(1, 2, 0, True), (0, 3, 0, False), (1, 1, -1, False), (2, 3, 1, False)],
)
def test_no_automatic_adoption_without_all_three_conditions(net, layouts, wrong, take):
    comparison = {
        "all": {"hits": {"net": net}},
        "by_seed": {k: {"hits": {"net": int(k < layouts)}} for k in range(3)},
    }
    result = followup(
        comparison, {"in_window_wrong": 1}, {"in_window_wrong": wrong + 1}
    )
    assert result["prioritize_priority"] is take
