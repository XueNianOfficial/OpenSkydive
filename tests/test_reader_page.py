"""Synthetic wiring, bounded resource checks and fail-closed supervision. No page or weights."""

import asyncio
import base64
import gzip
import io
import json
from collections import Counter
from contextlib import asynccontextmanager, redirect_stdout
from datetime import UTC, datetime, timedelta
from threading import Barrier
from time import perf_counter
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch

from openskydive.online import run
from openskydive.online.models import CPUVision
from openskydive.online.publication_study import fingerprint
from openskydive.page_study import collect, load, plan, reader, supervise
from openskydive.paired import ROOT, evidence
from openskydive.paired.evidence import digest, run_path, write
from openskydive.recall.verified import ONLINE_PUBLICATION
from openskydive.relay import CLASSES


def test_design_order_and_reversal():
    assert plan.design() == plan.DESIGN
    assert fingerprint(plan.DESIGN) == plan.ORDER_SHA
    assert set(plan.ORDERS) == set(range(17, 23))
    assert {d: digest(ROOT / d) for d in plan.DOCS} == plan.DOCS
    for wave in [1, 2]:
        names = plan.wave(wave)
        assert len(names) == 12
        assert Counter(plan.DESIGN[k][-1] for k in names[::2]) == {"H": 3, "P4": 3}
        for name, other in zip(names, reversed(plan.wave(3 - wave)), strict=True):
            n, off, arm = plan.DESIGN[name]
            assert [3 - n, off, arm] == plan.DESIGN[other]
            spec = plan.selection(name)
            assert spec["layout_order"] == fingerprint(run.order(1, off))
            assert spec["halo_pixels"] == (48 if arm == "P4" else 0)
            assert spec["columns"] == ([0, 9, 15, 21, 30] if arm == "P4" else [0, 30])
            assert [x["seed"] for x in run.order(1, off)] == [416315 + off] * 2
            assert plan.arguments(name, "fixed")[-4:] == [
                "--child",
                name,
                "--pin",
                "fixed",
            ]
    with pytest.raises(ValueError):
        plan.arguments("rpage25", "fixed")
    with pytest.raises(ValueError):
        plan.wave(True)


@pytest.mark.parametrize(
    "dt,idle,ok",
    [
        (899_999_999, 100, False),
        (900_000_000, 65, True),
        (1_250_000_000, 65, True),
        (1_250_000_001, 100, False),
        (1_000_000_000, 64, False),
    ],
)
def test_cpu_admission_boundaries(dt, idle, ok):
    assert load.eligible([dt, idle, 100]) is ok


@pytest.mark.parametrize(
    "bad",
    [
        [1, 2, 1],
        [0, 1, 1],
        [1, -1, 2],
        [1, True, 2],
        [1, 0, 0],
        [1, 1, 2, 3],
        None,
    ],
)
def test_fail_on_bad_system_totals(bad):
    with pytest.raises(ValueError):
        load.eligible(bad)


def test_first_eligible_contiguous_suffix():
    good = [load.SECOND, 65, 100]
    broken = [load.SECOND, 64, 100]
    samples = [good] * 14 + [broken] + [good] * 15
    load.verify(samples)
    for bad in (samples[:-1], samples[1:14], [good] * 16, samples + [broken] + samples):
        with pytest.raises(ValueError):
            load.verify(bad)


def test_meter_flushes_each_difference(monkeypatch):
    stream = io.StringIO()
    totals = iter([(100, 10, 20), (120, 80, 120), (150, 130, 210)])
    monkeypatch.setattr(load, "totals", lambda: next(totals))
    meter = load.Monitor(stream)
    meter.sample()
    assert json.loads(stream.getvalue()) == [20, 70, 100]
    meter.sample()
    assert meter.samples == [[20, 70, 100], [30, 50, 90]]


def sample_guard(index=1):
    start = datetime.now(UTC) - timedelta(seconds=15)
    return {
        "wave": index,
        "screen": "trace-raw-rpage-screen-" + start.strftime("%Y%m%d-%H%M%S-%f"),
        "start": start.isoformat(),
        "admitted": (start + timedelta(seconds=15)).isoformat(),
        "latest": (start + timedelta(seconds=60)).isoformat(),
        "samples": [[load.SECOND, 70, 100]] * 15,
    }


def test_clock_and_sample_identity(monkeypatch, tmp_path):
    monkeypatch.setattr(evidence, "OUT", tmp_path)
    g = sample_guard()
    folder = run_path(g["screen"])
    folder.mkdir()
    path = folder / "samples.jsonl"
    path.write_text("\n".join(map(json.dumps, g["samples"])))
    load.original_guard(g, 1)
    for change in (
        {"wave": 2},
        {"admitted": g["start"]},
        {"latest": g["admitted"]},
        {"screen": "other"},
        {"samples": [[load.SECOND, 66, 100]] * 15},
    ):
        with pytest.raises(ValueError):
            load.original_guard({**g, **change}, 1)


def trace(a, b):
    return {
        "start": a,
        "bound_at": a,
        "model_start": a,
        "model_end": b,
        "returned_at": b,
        "end": b,
        "original": [16, 16],
        "active": [0, 16],
        "on_return": [0, 16],
        "restored": [16, 16],
        "threads": 1,
        "before_class": 1,
        "after_class": 1,
        "same_processor": False,
        "cycles": 91,
    }


def synthetic_row():
    return {
        "readings": [
            {"seq": 1, "source": 1, "reason": "normal", "start": 1, "end": 5},
            {"seq": 2, "source": 1, "reason": "cache", "start": 6, "end": 7},
        ],
        "timings": {"cpu_reader": [{"start": 2, "end": 4}]},
        "reader_teams": [["caller", *reader.HELPERS]],
        "reader_stripes": [[trace(2_000_010 + i, 3_000_010 + i) for i in range(4)]],
    }


def test_outer_forward_and_real_concurrent_scopes():
    r = synthetic_row()
    result = reader.measured(r, "P4", ["d" * 64])
    assert list(result) == [1]
    x = result[1]
    assert x["sum_ns"] == 4_000_000
    assert x["union_ns"] == 1_000_003
    assert x["full_ns"] == 999_997
    assert x["before_ns"] == x["after_ns"] == 1_000_000
    assert x["forward_ns"] == 2_000_000 and x["cycles"] == 364
    r["reader_stripes"][0][-1] = trace(3_000_020, 3_999_999)
    r["reader_teams"][0][-1] = reader.HELPERS[0]
    assert reader.measured(r, "P4", ["d" * 64])[1]["full_ns"] == 0


@pytest.mark.parametrize(
    "change",
    [
        lambda r: r["reader_stripes"][0].pop(),
        lambda r: r["reader_stripes"][0][0].update(restored=[0, 16]),
        lambda r: r["reader_stripes"][0][0].update(cycles=True),
        lambda r: r["reader_stripes"][0][0].update(end=4_000_001),
        lambda r: r["reader_stripes"][0][0].update(before_class=0),
        lambda r: r["reader_stripes"][0][0].update(thread_id=18),
        lambda r: r["reader_teams"][0].reverse(),
        lambda r: r["reader_teams"][0].__setitem__(2, "alpha"),
        lambda r: r["timings"]["cpu_reader"][0].update(before_class=1),
        lambda r: r["timings"]["cpu_reader"][0].update(start=0),
        lambda r: r["timings"]["cpu_reader"].clear(),
        lambda r: r["readings"][0].update(source=0),
        lambda r: r["readings"][1].update(reason="normal"),
    ],
)
def test_incomplete_or_mixed_worker_evidence_is_rejected(change):
    r = synthetic_row()
    change(r)
    with pytest.raises(ValueError):
        reader.measured(r, "P4", ["d" * 64])


@pytest.mark.parametrize("arm,keys", [("H", ["a" * 64]), ("P4", []), ("P4", ["bad"])])
def test_reject_wrong_arm_or_missing_grid(arm, keys):
    with pytest.raises(ValueError):
        reader.measured(synthetic_row(), arm, keys)


class TestWorker:
    """Synthetic grid; the stripe barrier forces all four host scopes to overlap."""

    __test__ = False

    def __init__(self, arm):
        self.barrier = Barrier(4 if arm == "P4" else 1, timeout=5)
        self.clock = reader.SessionClock()

    def sentinel(self, barrier):
        barrier.wait()
        return {"active": [0, 16], "normal": [16, 16], "exception": [16, 16]}

    def __call__(self, image):
        assert torch.is_inference_mode_enabled()
        start = self.clock()
        self.barrier.wait()
        pixels = image[0, ::16, ::16, 0].float()
        output = pixels[None, None].expand(1, CLASSES, -1, -1).clone()
        return output, trace(start, self.clock())


class FakeCDP:
    """Only a fixed synthetic JPEG, no browser."""

    def __init__(self):
        rgb = np.arange(576 * 960 * 3, dtype=np.uint8).reshape(576, 960, 3)
        self.data = base64.b64encode(cv2.imencode(".jpg", rgb)[1]).decode("ascii")

    async def send(self, method, options):
        assert method == "Page.captureScreenshot" and options["quality"] == 92
        await asyncio.sleep(0.008)
        return {"data": self.data}


class FakeDesk:
    page = SimpleNamespace(
        context=SimpleNamespace(browser=SimpleNamespace(version=plan.EDGE))
    )
    dispatch = None

    async def reset(self, *_):
        self.log, self.notes, self.opens, self.saves = [], {}, [], []


@asynccontextmanager
async def fake_page():
    yield FakeDesk(), FakeCDP()


async def one_image(actor, desk, item):
    """Use the real Actor, journal, continuous producer and publication contract."""
    assert actor.memory._publication_schema == ONLINE_PUBLICATION
    assert actor.memory._lane is None
    actor.submit("init_work")
    obs = await actor.eyes.get(perf_counter())
    actor.command(obs, 1, "init_work")
    actor.j.end = actor.j.at()
    actor.j.ticks = actor.memory.session.tick


@pytest.mark.parametrize("name", ["rpage01", "rpage02"])
def test_synthetic_episode_and_receipt_without_browser_or_weights(
    monkeypatch, name, tmp_path
):
    monkeypatch.setattr(evidence, "OUT", tmp_path)
    monkeypatch.setattr(run, "drive", one_image)
    monkeypatch.setattr(collect, "desktop", fake_page)
    monkeypatch.setattr(plan, "cpu_only", lambda: None)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    with gzip.open(ROOT / "research/online/rclass02.jsonl.gz") as file:
        meta = json.loads(next(file))["manifest"]
    vision = CPUVision.__new__(CPUVision)
    vision.receipt, vision.reader = None, object()
    original = vision.reader

    def delta(x, state):
        return torch.zeros((1, 1, 13)), None

    fake = SimpleNamespace(
        vision=vision, nets={"delta": delta, "gate": None}, meta=meta["models"]
    )
    files = {"test": "synthetic"}
    config = {
        "revision": "synthetic",
        **{k: meta[k] for k in ("edge", "python", "packages")},
    }
    monkeypatch.setattr(plan, "prepare", lambda: (config, files, fake))
    monkeypatch.setattr(plan, "check_sources", lambda: ("synthetic", files))
    monkeypatch.setattr(collect, "imported", lambda: ["test"])
    arm = plan.DESIGN[name][-1]
    monkeypatch.setattr(reader, "worker_for", lambda _: TestWorker(arm))
    pre = asyncio.run(supervise.preflight())
    pin = fingerprint(pre)
    console = io.StringIO()
    with redirect_stdout(console):
        asyncio.run(collect.run(name, pin))
    folder = run_path(name)
    assert vision.reader is original
    post = evidence.load(folder / "postflight.json")
    assert len(post["grid_index"]) == 2
    for key, grids in post["grid_index"].items():
        row = evidence.load(folder / f"{key}.json")
        records = reader.measured(row, arm, grids)
        assert row["ticks"] == 1 and len(row["reads"]) == 1
        assert all(v["full_ns"] > 0 for v in records.values())
        assert all(
            len(v["workers"]) == (1 if arm == "H" else 4) for v in records.values()
        )
        assert all(digest(folder / "grids" / (v + ".f32")) == v for v in grids)
    private = plan.private(name)
    private.mkdir()
    (private / "console.log").write_text(console.getvalue(), encoding="utf8")
    write(
        private / "launch.json",
        {
            "args": plan.arguments(name, pin),
            "head": "synthetic",
            "threads": 1,
            "cuda_mask_empty": True,
            "start": "a",
        },
    )
    write(
        private / "exit.json",
        {
            "head": "synthetic",
            "status": 0,
            "end": "z",
            "files": {x.name: digest(x) for x in folder.glob("*.json")},
        },
    )
    assert len(supervise.verify_batch(name, "synthetic", pin)) == 3
    with pytest.raises(ValueError):
        supervise.available(1, pre)
    with pytest.raises(FileExistsError):
        asyncio.run(collect.run(name, pin))
    (private / "console.log").write_text("unexpected")
    with pytest.raises(ValueError, match="progress"):
        supervise.verify_batch(name, "synthetic", pin)


def test_no_admission_never_consumes_a_wave_or_name(tmp_path, monkeypatch):
    monkeypatch.setattr(evidence, "OUT", tmp_path)
    monkeypatch.setattr(load, "screen", lambda *_: None)
    assert supervise.run_wave(1, {"settings": {"revision": "x"}}, None) == 2
    assert not list(tmp_path.iterdir())
    with pytest.raises(FileNotFoundError):
        supervise.available(2, {})


def test_stop_after_first_failure_and_preserve_partial_evidence(tmp_path, monkeypatch):
    monkeypatch.setattr(evidence, "OUT", tmp_path)
    g = sample_guard()
    monkeypatch.setattr(load, "screen", lambda *_: g)
    monkeypatch.setattr(load, "original_guard", lambda *_: None)
    monkeypatch.setattr(supervise, "head", lambda: "x")
    values = iter([(10, 10, 100), (20, 75, 200)])
    monkeypatch.setattr(load, "totals", lambda: next(values))
    sequence = []

    def attempt(name, *_):
        sequence.append(name)
        if name == "rpage03":
            raise ValueError("injected supervision failure")
        return {}

    monkeypatch.setattr(supervise, "launch", attempt)
    with pytest.raises(ValueError, match="injected"):
        supervise.run_wave(
            1,
            {"settings": {"revision": "x"}},
            datetime.now(UTC) + timedelta(seconds=90),
        )
    assert sequence == plan.wave(1)[:3]
    assert not (plan.series(1) / "complete.json").exists()
    assert load.ledger(plan.series(1) / "during.jsonl") == [[10, 65, 100]]
    with pytest.raises(ValueError, match="already"):
        supervise.available(1, {})
