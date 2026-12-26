"""CPU simulation of real, passive Duplex scheduling. No measured study scores."""

import asyncio
import threading
from copy import deepcopy
from hashlib import sha256
from time import sleep

import numpy as np
import pytest
import torch

from openskydive.duplex.streams import DuplexEyes
from openskydive.paired.record import BrowserLatest, Journal, Prediction
from openskydive.reencode import ledger, policy
from openskydive.reencode.plan import ARMS
from openskydive.relay.model import View
from openskydive.transient.consumption_audit import check_subscription


def decide(arm, **options):
    args = {
        "used": 0,
        "active": True,
        "adjacent_match": True,
        "gap": 5_000_000,
        "roi": False,
        "original_gap": None,
    }
    return policy.branch(arm, **{**args, **options})


@pytest.mark.parametrize(
    "arm,expected", [("A", "shadow"), ("S", "paced"), ("F", "repeat"), ("R", "repeat")]
)
def test_exact_eligibility_and_budget(arm, expected):
    assert decide(arm) == decide(arm, used=7) == expected
    for options in (
        {"used": 8},
        {"active": False},
        {"adjacent_match": False},
        {"gap": None},
        {"gap": 4_999_999},
    ):
        assert decide(arm, **options) == "stock"


@pytest.mark.parametrize("arm", ARMS)
def test_reservation_requires_both_end_timestamps_and_actual_change(arm):
    expect = "reserve" if arm == "R" else "stock"
    options = {
        "used": 8,
        "adjacent_match": False,
        "roi": True,
        "original_gap": 25_000_000,
    }
    assert decide(arm, **options) == expect
    for changes in (
        {"gap": 4_999_999},
        {"original_gap": 24_999_999},
        {"original_gap": None},
        {"active": False},
        {"roi": False},
    ):
        assert decide(arm, **{**options, **changes}) == "stock"
    with pytest.raises(ValueError):
        decide("unknown")


@pytest.mark.parametrize(
    "changed",
    [
        {"gap": 5e6},
        {"gap": True},
        {"original_gap": 25e6},
        {"used": True},
        {"used": -1},
        {"used": 9},
        {"active": 1},
        {"roi": 1},
        {"adjacent_match": 1},
    ],
)
def test_reject_mistyped_entry_inputs(changed):
    with pytest.raises(ValueError):
        decide("R", **changed)


class Reader:
    def __init__(self):
        self.calls = []

    def see(self, rgb):
        n = int(rgb[16, 16, 0])
        self.calls.append(n)
        scores, cells = torch.zeros(29), torch.zeros(29, dtype=torch.int64)
        if n < 2:
            scores[0], cells[0] = 0.5, n
        if n == 2:
            scores[12] = 0.9
        return View(scores, cells)


def frame(value):
    return np.full((576, 960, 3), value, np.uint8)


def test_only_model_open_routes_can_arm():
    reader = Reader()
    views = [reader.see(frame(n)) for n in range(4)]
    assert [policy.open_route(v, "A") for v in views] == [
        [16, 16],
        [48, 16],
        None,
        None,
    ]
    assert policy.open_route(None, "A") is None
    assert policy.open_route(views[0], None) is None
    assert policy.open_route(Prediction(views[0].scores, views[0].cells), "A") == [
        16,
        16,
    ]


async def until(eyes, condition):
    async with asyncio.timeout(4):
        while not condition():
            if eyes.listener and eyes.listener.done():
                eyes.listener.result()
            eyes._check_producer()
            await asyncio.sleep(0)


async def simulate(folder, arm, *, branch="simple"):
    frames, j, reader = asyncio.Queue(), Journal(), Reader()
    async with BrowserLatest(frames.get, j) as source:
        eyes = policy.BoundedEyes(source, reader, j, arm)

        async def next_image(value):
            expected = source.count + 1
            frames.put_nowait(frame(value))
            await until(eyes, lambda: eyes.cursor == expected)

        async with eyes:
            frames.put_nowait(frame(0))
            await eyes.get(0)
            eyes.active(True)
            eyes.demand(1, "A")
            eyes.subscribe()
            when = j.at()
            await next_image(1)
            # The real floor is deliberately crossed by this synthetic producer.
            await asyncio.to_thread(sleep, 0.008)
            if branch == "changed":
                await next_image(0)
            elif branch == "inactive":
                eyes.active(False)
                await next_image(1)
                eyes.active(True)
            elif branch == "unrelated":
                rgb = frame(1)
                rgb[-1, -1, 2] ^= 1
                frames.put_nowait(rgb)
                await until(eyes, lambda: eyes.cursor == 3)
            elif branch == "replace":
                frames.put_nowait(frame(1))
                await until(eyes, lambda: eyes.gate is not None and eyes.gate["pace"])
                await next_image(0)
            else:
                await next_image(1)
            await next_image(0 if branch in ("changed", "replace") else 1)
            if branch == "simple":
                await asyncio.to_thread(sleep, 0.027)
                await next_image(0)
            eyes.active(False)
            j.decoding.append({"end": j.at()})
            eyes.stop()
            end = j.at()
        frames.put_nowait(frame(0))
    row = {
        "role": "C",
        "mode": "priority",
        "arm": arm,
        "observed_ms": end,
        "publication_audit": True,
        "windows": [{"until": when}],
        "background_at": when,
        "producer": {"paced_waits": eyes.paced_waits},
        **j.dump(folder),
    }
    check_subscription(row)
    regions = ledger.region_hashes([row], folder)
    ledger.verify_regions([row], regions)
    results = ledger.check_entries(row, regions)
    assert len(results) == len(j.readings) == len(j.publications)
    assert len(reader.calls) == eyes.gpu_calls
    assert eyes._fresh_generation == 0 and not j.rejects and not j.boundaries
    assert not j.bindings and not j.effects and not j.receipts
    assert len(j.reads) == 1
    assert not torch.cuda.is_initialized() or not any(
        torch.is_tensor(x) and x.is_cuda for x in reader.calls
    )
    return row, results, regions


@pytest.mark.parametrize("arm", ARMS)
def test_actual_producer_and_read_are_bound_to_returned_source(tmp_path, arm):
    row, records, _ = asyncio.run(simulate(tmp_path, arm))
    expected = {"A": "shadow", "S": "paced", "F": "repeat", "R": "repeat"}[arm]
    assert records[2]["branch"] == expected
    assert records[2]["repeat"] is (arm != "A")
    assert records[3]["branch"] == "stock"
    assert records[4]["branch"] == ("reserve" if arm == "R" else "stock")
    assert row["readings"][2]["reason"] == ("cache" if arm == "A" else "normal")
    origins = [x["source"] for x in row["subscription"]["wakes"]]
    assert origins == ([2, 2, 2, 5] if arm == "A" else [2, 3, 3, 5])
    assert [p["seq"] for p in row["publications"]] == [1, 2, 3, 4, 5]
    assert row["reencode"]["entries"][-1]["used"] == 1


@pytest.mark.parametrize("arm", ARMS)
@pytest.mark.parametrize("case", ("inactive", "unrelated", "changed"))
def test_expire_at_the_next_entry_even_for_one_off_grid_channel(tmp_path, case, arm):
    row, records, _ = asyncio.run(simulate(tmp_path, arm, branch=case))
    third = row["reencode"]["entries"][2]
    assert third["move"] == [[16, 16], [48, 16]]
    assert records[2]["branch"] == "stock" and third["used"] == 0
    if case == "inactive":
        assert not third["active"] and third["adjacent_match"]
    else:
        assert not third["adjacent_match"]
    if case != "changed":
        assert records[3]["branch"] == "stock"
        assert row["reencode"]["entries"][3]["move"] is None


def test_stock_pacing_can_replace_a_requested_repeat_with_a_real_change(
    tmp_path, monkeypatch
):
    original = DuplexEyes._pace_priority

    async def controlled(eyes, f):
        # Force the update to arrive inside the original wait interval, even
        # under a stalled CI event loop. The original still refetches latest.
        if f.seq == 3:
            await eyes.feed.get(seq=f.seq)
        return await original(eyes, f)

    monkeypatch.setattr(DuplexEyes, "_pace_priority", controlled)
    row, records, _ = asyncio.run(simulate(tmp_path, "S", branch="replace"))
    assert records[2]["branch"] == "paced"
    assert records[2]["outcome"] == "replacement_changed"
    assert not records[2]["repeat"]
    assert row["readings"][2]["entry_seq"] == 3
    assert row["readings"][2]["seq"] == 4
    assert row["readings"][2]["reason"] == "target_roi"


@pytest.mark.parametrize("arm", ["F", "R"])
def test_close_during_repeat_drains_work_without_publishing_or_localizing(
    tmp_path, arm
):
    entered, release = threading.Event(), threading.Event()

    class Controlled(Reader):
        def see(self, rgb):
            if len(self.calls) == 2:
                entered.set()
                if not release.wait(4):
                    raise AssertionError("fixture did not release the Reader")
            return super().see(rgb)

    async def scenario():
        queue, j, reader = asyncio.Queue(), Journal(), Controlled()
        async with BrowserLatest(queue.get, j) as source:
            async with policy.BoundedEyes(source, reader, j, arm) as eyes:
                queue.put_nowait(frame(0))
                await eyes.get(0)
                eyes.active(True)
                eyes.demand(1, "A")
                eyes.subscribe()
                before = j.at()
                queue.put_nowait(frame(1))
                await until(eyes, lambda: eyes.cursor == 2)
                await asyncio.to_thread(sleep, 0.008)
                queue.put_nowait(frame(1))
                await until(eyes, entered.is_set)
                eyes.active(False)
                j.decoding.append({"end": j.at()})
                eyes.stop()
                end = j.at()
                asyncio.get_running_loop().call_soon(release.set)
            queue.put_nowait(frame(1))
        row = {
            "role": "C",
            "mode": "priority",
            "arm": arm,
            "observed_ms": end,
            "publication_audit": True,
            "windows": [{"until": before}],
            "background_at": before,
            "producer": {"paced_waits": eyes.paced_waits},
            **j.dump(tmp_path),
        }
        check_subscription(row)
        events = ledger.check_entries(row, ledger.region_hashes([row], tmp_path))
        assert events[-1]["repeat"] and reader.calls == [0, 1, 1]
        assert row["publications"][-1]["status"] == "terminal_unpublished"
        assert row["publications"][-1]["terminal_reason"] == "closing"
        assert [w["seq"] for w in row["subscription"]["wakes"]] == [2]
        assert eyes.latest.frame.seq == 2 and eyes.cursor == 2
        assert eyes.worker.done() and eyes.listener.done()

    asyncio.run(scenario())


@pytest.mark.parametrize("arm", ARMS)
def test_eight_opportunities_maximum_and_repeated_static_frames_cannot_rearm(arm):
    async def scenario():
        queue, j, reader = asyncio.Queue(), Journal(), Reader()
        async with BrowserLatest(queue.get, j) as source:
            async with policy.BoundedEyes(source, reader, j, arm) as eyes:
                queue.put_nowait(frame(0))
                await eyes.get(0)
                eyes.active(True)
                eyes.demand(1, "A")
                eyes.subscribe()
                for i in range(9):
                    value = 1 - i % 2
                    for jx in range(3):
                        if jx == 1:
                            await asyncio.to_thread(sleep, 0.007)
                        seq = source.count + 1
                        queue.put_nowait(frame(value))
                        await until(eyes, lambda seq=seq: eyes.cursor == seq)
                    assert eyes.used == min(8, i + 1)
                    assert eyes.log["entries"][-1]["branch"] == "stock"
                eyes.active(False)
                eyes.stop()
            queue.put_nowait(frame(0))
        assert eyes.log["entries"][-2]["adjacent_match"]
        assert eyes.log["entries"][-2]["branch"] == "stock"
        assert len(reader.calls) == 1 + 9 + (8 if arm != "A" else 0)
        assert not j.bindings and not j.boundaries

    asyncio.run(scenario())


@pytest.fixture(scope="module")
def sample(tmp_path_factory):
    return asyncio.run(simulate(tmp_path_factory.mktemp("origin"), "R"))


@pytest.mark.parametrize(
    "index,field,value",
    [
        (0, "active", True),
        (1, "source", False),
        (1, "entry_seq", 1),
        (2, "returned", 4),
        (2, "adjacent_match", False),
        (2, "move", None),
        (2, "latest", 4),
        (2, "at", 0),
        (2, "begin", 0),
        (2, "gap_ns", 1),
        (2, "branch", "paced"),
        (2, "used", True),
        (2, "pace.skip", False),
        (2, "pace.waited", True),
        (2, "pace.start", 0),
        (2, "pace.end", 0),
        (3, "used", 2),
        (3, "pace", {}),
        (4, "roi", False),
        (4, "anchor", 1),
        (4, "branch", "stock"),
        (4, "original_gap_ns", None),
        (4, "extra", 42),
    ],
)
def test_independent_reconstruction_rejects_corruption(sample, index, field, value):
    row, _, regions = sample
    bad = deepcopy(row)
    target = bad["reencode"]["entries"][index]
    path = field.split(".")
    for p in path[:-1]:
        target = target[p]
    target[path[-1]] = value
    with pytest.raises(ValueError):
        ledger.check_entries(bad, regions)


def test_recomputed_regions_and_all_entry_counts_are_mandatory(sample):
    row, _, regions = sample
    changed = deepcopy(regions)
    for entries in changed.values():
        for k in entries:
            entries[k] = sha256(b"constant patch").hexdigest()
    with pytest.raises(ValueError, match="model-region"):
        ledger.check_entries(row, changed)
    with pytest.raises(ValueError):
        ledger.verify_regions([row], {})
    for mutate in ("missing", "count", "arm", "claim"):
        candidate = deepcopy(row)
        if mutate == "missing":
            candidate["reencode"]["entries"].pop()
        elif mutate == "count":
            candidate["producer"]["paced_waits"] += 1
        elif mutate == "arm":
            candidate["arm"] = "A"
        else:
            candidate["readings"][2]["reason"] = "cache"
        with pytest.raises(ValueError):
            ledger.check_entries(candidate, regions)
