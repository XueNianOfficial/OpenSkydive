"""No browser, weights, network, display, or GPU. Model-free capture contracts."""

import asyncio
import base64
from collections import Counter
from dataclasses import replace
from hashlib import sha256
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from openskydive.capture_study import breakdown, page, probe
from openskydive.capture_study.instrument import CLOCKS, TimedGrab
from openskydive.capture_study.page import AUTOMATION, FLAGS, RATE, VSYNC, switches
from openskydive.paired.evidence import load
from openskydive.paired.exposure import stamp_ns
from openskydive.paired.record import BrowserLatest, Journal
from openskydive.relay import HEIGHT, WIDTH
from openskydive.studio.capture import browser_feed


class Session:
    def __init__(self):
        image = np.full((HEIGHT, WIDTH, 3), [190, 28, 50], np.uint8)
        image[22:54, 120:356] = [15, 146, 202]
        self.data = base64.b64encode(cv2.imencode(".jpg", image)[1]).decode()
        self.calls = []

    async def send(self, method, args):
        self.calls.append((method, args))
        await asyncio.sleep(0)
        return {"data": self.data}


def test_browser_loop_and_stock_decoder_on_identical_payloads(tmp_path):
    async def exercise():
        cdp = Session()
        stock = await browser_feed(cdp).acquire()
        timed = TimedGrab(cdp, 10)
        j = Journal()
        async with BrowserLatest(timed, j) as source:
            assert (await source.get(seq=2)).seq >= 3
        assert all(
            req
            == (
                "Page.captureScreenshot",
                {"optimizeForSpeed": True, "quality": 92, "format": "jpeg"},
            )
            for req in cdp.calls
        )
        assert len(cdp.calls) == len(j.frames) + 1
        assert all(np.array_equal(f.rgb, stock) for f in j.frames)
        assert all(not f.rgb.flags.writeable for f in j.frames)
        spans = timed.evidence(j, tmp_path)
        frames = j.dump(tmp_path)["captures"]
        parts = breakdown.durations(frames, spans)
        for i, (f, r) in enumerate(zip(frames, parts, strict=True)):
            assert r["total"] == stamp_ns(f["end"]) - stamp_ns(f["start"])
            assert sum(r[k] for k in breakdown.PARTS) == r["total"]
            assert r["entry"] + r["cdp"] + r["after_cdp"] == r["total"]
            if i:
                assert r["period"] == parts[i - 1]["total"] + r["gap"]
            assert spans[i]["jpeg"] == sha256(base64.b64decode(cdp.data)).hexdigest()
        assert len(list((tmp_path / "jpeg").glob("*.jpg"))) == 1
        assert len(list((tmp_path / "images").glob("*.png"))) == 1
        assert timed.evidence(j, tmp_path) == spans
        with pytest.raises(ValueError, match="missing capture timing"):
            timed.evidence(Journal(), tmp_path)
        backup = timed.spans[0]
        timed.spans[0] = replace(backup, times=(0, *backup.times[1:]))
        with pytest.raises(ValueError, match="clock"):
            timed.evidence(j, tmp_path)
        timed.spans[0] = backup
        j.frames[0].rgb.setflags(write=True)
        with pytest.raises(ValueError, match="RGB"):
            timed.evidence(j, tmp_path)
        j.frames[0].rgb.setflags(write=False)
        next((tmp_path / "jpeg").iterdir()).write_bytes(b"different")
        with pytest.raises(ValueError, match="JPEG"):
            timed.evidence(j, tmp_path)

    asyncio.run(exercise())


def test_invalid_and_failed_grabs_are_never_published():
    async def exercise():
        cdp = Session()
        grab = TimedGrab(cdp, 1)
        await grab()
        with pytest.raises(ValueError, match="bound"):
            await grab()
        assert len(grab.spans) == len(cdp.calls) == 1
        cdp.data = base64.b64encode(b"invalid").decode()
        failed = TimedGrab(cdp, 2)
        with pytest.raises(cv2.error):
            await failed()
        assert failed.spans == []
        with pytest.raises(ValueError):
            TimedGrab(cdp, True)

    asyncio.run(exercise())


def test_statics_use_the_correct_acquirer(tmp_path):
    class Desk:
        async def reset(self, seed):
            self.log, self.opens, self.saves = [], [], []

    async def exercise():
        for item in probe.schedule()[:3]:
            n = await probe.observe(item, Desk(), Session(), {}, tmp_path)
            row = load(tmp_path / (item["run"] + ".json"))
            assert row["windows"] == [] and row["background_at"] is None
            assert len(row["spans"]) == (n if item["kind"] == "timed" else 0)
            assert len(row["captures"]) == n >= (4 if item["kind"] == "warm" else 12)
            assert row["stop"] <= row["drained"]
            assert row["captures"][-1]["end"] <= row["drained"]

    asyncio.run(exercise())


def test_design_balances_browser_order_and_counterbalances_static_controls():
    plan = probe.schedule()
    assert len(plan) == len({i["run"] for i in plan}) == 40
    assert (
        probe.fingerprint(plan)
        == "c485c5e32b190f6a095b95ee3a147fb5cf5a3376718bbd34eb8bd251d8b73ea3"
    )
    assert probe.ORDER == "ALVBBVLA" and set(probe.ORDER) == FLAGS.keys()
    for arm in FLAGS:
        rows = [i for i in plan if i["arm"] == arm]
        assert [i["kind"] for i in rows if not i["duration_ms"]] == [
            "warm",
            "plain",
            "timed",
            "warm",
            "timed",
            "plain",
        ]
        assert Counter(
            (i["seed"], i["duration_ms"]) for i in rows if i["kind"] == "pulse"
        ) == {(seed, ms): 1 for seed in (7650, 7654) for ms in (40, 75)}


@pytest.mark.parametrize("headless", ["--headless", "--headless=new"])
def test_options_emit_only_the_two_named_switches(headless):
    for flags in FLAGS.values():
        args = [
            "private",
            "--user-data-dir=secret",
            headless,
            AUTOMATION,
            *reversed(flags),
        ]
        assert switches(args) == list(flags)


@pytest.mark.parametrize(
    "args",
    [
        [],
        [AUTOMATION, RATE],
        ["--headless"],
        ["--headless", AUTOMATION, AUTOMATION],
        ["--headless", AUTOMATION, AUTOMATION + "=false"],
        ["--headless=false", AUTOMATION],
        ["--headless", AUTOMATION, VSYNC, VSYNC],
        ["--headless", AUTOMATION, RATE + "=false"],
        ["--headless", AUTOMATION, 1],
    ],
)
def test_reject_unclear_options(args):
    with pytest.raises(ValueError):
        switches(args)


def test_automation_check_precedes_page_creation_and_keeps_no_command_line(monkeypatch):
    from unittest.mock import AsyncMock, MagicMock

    async def check(arm, actual, valid):
        launch = AsyncMock()
        browser = launch.return_value
        browser.version = "test"
        control = browser.new_browser_cdp_session.return_value
        control.send.return_value = {"arguments": ["secret", "--headless", *actual]}
        pw = MagicMock()
        pw.__aenter__.return_value = SimpleNamespace(
            chromium=SimpleNamespace(launch=launch)
        )
        monkeypatch.setattr(page, "async_playwright", lambda: pw)
        if valid:
            async with page.page(arm) as (_, _, info):
                assert info == {
                    "edge": "test",
                    "automation": True,
                    "headless": True,
                    "switches": list(FLAGS[arm]),
                }
                control.detach.assert_awaited_once()
        else:
            with pytest.raises(ValueError):
                async with page.page(arm):
                    pytest.fail("unverified browser")
            browser.new_page.assert_not_called()
        launch.assert_awaited_once_with(
            channel="msedge", headless=True, args=[AUTOMATION, *FLAGS[arm]]
        )
        control.send.assert_awaited_once_with("Browser.getBrowserCommandLine")
        control.detach.assert_awaited_once()
        browser.close.assert_awaited_once()

    for arm, extra in FLAGS.items():
        asyncio.run(check(arm, [AUTOMATION, *extra], True))
        asyncio.run(check(arm, extra, False))
    asyncio.run(check("B", [AUTOMATION, RATE], False))


def test_exact_stage_split_and_untimed_controls():
    f = {"seq": 1, "start": 1, "end": 9, "rgb": "b" * 64}
    span = {
        "seq": 1,
        "jpeg": "a" * 64,
        "bytes": 4242,
        **dict(zip(CLOCKS, range(2, 9), strict=True)),
    }
    (r,) = breakdown.durations([f], [span])
    assert all(r[k] == 1_000_000 for k in breakdown.PARTS)
    assert r["total"] == 8_000_000 and r["after_cdp"] == 6_000_000
    assert breakdown.durations([f], [], timed=False) == [
        {"gap": None, "total": 8_000_000, "period": None}
    ]
    for wrong in (
        {"jpeg": "secret"},
        {"seq": True},
        {"bytes": False},
        {"worker": 2.999999},
        {"send": 0},
        {"resumed": 10},
        {"path": "secret"},
    ):
        with pytest.raises(ValueError):
            breakdown.durations([f], [{**span, **wrong}])
    with pytest.raises(ValueError, match="unexpected"):
        breakdown.durations([f], [])
    with pytest.raises(ValueError, match="unexpected"):
        breakdown.durations([f], [span], timed=False)


def test_pixel_ties_late_and_missing_acquisitions_remain_in_denominator():
    row = {
        "background_at": 0.5,
        "windows": [
            {
                "state": 1 - i % 2,
                "begin": 1 + 41 * i,
                "ack": 2 + 41 * i,
                "until": 42 + 41 * i,
            }
            for i in range(8)
        ],
        "captures": [],
        "stop": 334,
        "drained": 340,
    }
    sites = {}

    def frame(i, a, b, state):
        t = 2 + 41 * i
        key = str(state)
        sites[key] = {"state": state}
        row["captures"].append(
            {"seq": len(row["captures"]) + 1, "start": t + a, "end": t + b, "rgb": key}
        )

    frame(0, -1, 4, 1)
    frame(0, 5, 29.999999, 1)
    frame(0, 30, 35, 1)
    frame(1, 0, 30, 0)
    frame(2, 0, 40, 1)
    frame(3, 0, 3, None)
    frame(3, 4, 13, 0)
    frame(4, 1, 8, 0)
    frame(4, 8, 20, 1)
    frame(4, 20, 29, 1)
    frame(7, 40, 41, 0)
    events = breakdown.changes(row, sites)
    result = breakdown.summarize(events)
    assert result["n"] == 8 and result["crossing_current"] == result["in_flight"] == 1
    assert result["first_status"] == {
        "current": 2,
        "late": 1,
        "opposite": 1,
        "unknown": 1,
        "no_start": 3,
    }
    assert result["first_match"]["n"] == 4 and result["first_match"]["under_30_ms"] == 3
    assert (
        result["second_match"]["n"] == 2 and result["second_match"]["under_30_ms"] == 1
    )
    assert result["matching_under_30"] == 4
    assert events[0]["wait"] == 5_000_000 and events[0]["matched"] == [2, 3]
    for extra in ({"background_at": 0}, {"stop": 329}, {"windows": []}):
        with pytest.raises(ValueError, match="stimulus"):
            breakdown.changes({**row, **extra}, sites)
    row["windows"][1]["begin"] += 1
    with pytest.raises(ValueError, match="stimulus"):
        breakdown.changes(row, sites)


def telemetry(t, load=15, free=20480, temp=82):
    return (t, load, 1024, free, temp, 50)


def board(values):
    return SimpleNamespace(
        samples=values, error=None, under_pressure=probe.Board.under_pressure
    )


def test_cold_admission_resets_after_a_single_high_sample(monkeypatch):
    current = [45]
    monkeypatch.setattr(probe, "now", lambda: current[0])
    samples = [telemetry(t, load=16 if t == 20 else 15) for t in range(46)]

    async def add(_):
        current[0] += 1
        samples.append(telemetry(current[0]))

    monkeypatch.setattr(probe.asyncio, "sleep", add)
    assert asyncio.run(probe.admit(board(samples), 0)) == 52
    assert current[0] == 51
    with pytest.raises(TimeoutError):
        asyncio.run(probe.admit(board(samples), -129))


@pytest.mark.parametrize(
    "sample",
    [
        telemetry(7, free=12287),
        telemetry(7, temp=85),
        telemetry(7, load=float("nan")),
        telemetry(6.9999),
        telemetry(10.01),
    ],
)
def test_fail_closed_on_invalid_samples(monkeypatch, sample):
    monkeypatch.setattr(probe, "now", lambda: 10)
    with pytest.raises(ValueError):
        probe.sample(board([sample]))
    assert probe.sample(board([telemetry(7, free=12288)]))["age_ms"] == 3000
