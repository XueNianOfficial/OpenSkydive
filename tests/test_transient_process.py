"""Synthetic fault paths and process receipts. No CUDA, browser or model loader."""

import asyncio
from datetime import UTC, datetime, timedelta
from pathlib import Path
from time import perf_counter

import numpy as np
import pytest
import torch

from openskydive.paired.evidence import digest, load, write
from openskydive.paired.record import Prediction
from openskydive.transient import consumption_plan as plan
from openskydive.transient import consumption_run as run
from openskydive.transient.consumption_audit import check_subscription


@pytest.mark.parametrize("seconds", [-0.001, 0, 126, 180, 180.000001])
def test_admission_ceiling(seconds):
    start = datetime.now(UTC)
    current = start + timedelta(seconds=seconds)
    if 0 <= seconds <= 180:
        run.admission_in_slot(start.isoformat(), current)
    else:
        with pytest.raises(ValueError, match="admission slot"):
            run.admission_in_slot(start.isoformat(), current)


@pytest.mark.parametrize(
    "fault", ["", "status", "launch", "pid", "uuid", "session", "postflight", "head"]
)
def test_supervision_checks_returned_process_and_preserves_failures(
    tmp_path, monkeypatch, fault
):
    card = "fixture-device"
    logs = tmp_path / ("trace-raw-" + plan.NAME)
    run_dir = tmp_path / plan.NAME
    pre = {"head": "fixture"}
    popen = plan.subprocess.Popen
    revision = pre["head"]

    class Process:
        pid = 42

        def __init__(self, args, **opts):
            if fault == "launch":
                raise OSError("fake launch")
            assert args[1:] == plan.ARGS
            assert opts["env"]["CUDA_VISIBLE_DEVICES"] == card
            self.session = opts["env"][plan.TOKEN]
            assert (
                len(self.session) == 32
                and self.session == load(logs / "launch.json")["session"]
            )
            assert Path(opts["stdout"].name) == logs / "console.log"

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def wait(self):
            nonlocal revision
            run_dir.mkdir()
            write(run_dir / "example.json", {"fixture": True})
            if fault == "status":
                return 19
            write(run_dir / "postflight.json", {"fixture": True})
            write(
                logs / "child.json",
                {
                    "session": self.session
                    if fault != "session"
                    else self.session + "a",
                    "pid": self.pid if fault != "pid" else self.pid + 1,
                    "device": card if fault != "uuid" else card + "1",
                    "postflight": digest(run_dir / "postflight.json")
                    if fault != "postflight"
                    else "0" * 64,
                },
            )
            if fault == "head":
                revision = "new-head"
            return 0

    monkeypatch.setattr(plan, "run_path", lambda name: tmp_path / name)
    monkeypatch.setattr(plan, "head", lambda: revision)
    monkeypatch.setattr(plan, "physical_zero", lambda: card)
    monkeypatch.setattr(plan.subprocess, "Popen", Process)
    monkeypatch.setattr(plan.subprocess, "check_output", lambda *args, **opts: revision)
    if fault:
        with pytest.raises(OSError if fault == "launch" else ValueError):
            plan.supervise(pre)
    else:
        plan.supervise(pre)
    monkeypatch.setattr(plan.subprocess, "Popen", popen)
    record = load(logs / "exit.json")
    assert record["status"] == {"status": 19, "launch": None}.get(fault, 0)
    assert record["pid"] == (None if fault == "launch" else Process.pid)
    assert record["files"] == {p.name: digest(p) for p in run_dir.glob("*.json")}
    with pytest.raises(ValueError, match="unoccupied"):
        plan.supervise({"head": revision})


def test_no_child_without_fresh_parent(monkeypatch, tmp_path):
    monkeypatch.setattr(run, "run_path", lambda name: tmp_path / name)
    monkeypatch.setattr(
        run, "prepare", lambda *args, **kw: pytest.fail("must not prepare")
    )
    with pytest.raises(ValueError, match="missing private"):
        run.run()
    log_dir = tmp_path / ("trace-raw-" + plan.NAME)
    log_dir.mkdir()
    write(log_dir / "launch.json", {"preflight": {}, "session": "0" * 32})
    monkeypatch.delenv(plan.TOKEN, raising=False)
    with pytest.raises(ValueError, match="supervisor"):
        run.run()


class SimDesk:
    def __init__(self):
        self.page = self
        self.log, self.opens, self.saves = [], [], []
        self.screen = 0
        self.images = []

    async def reset(self, seed):
        assert seed == 7650

    async def evaluate(self, code, url):
        assert "window.show" in code and url.startswith("data:image/png;base64,")
        self.images.append(url)
        self.screen += 1

    async def acquire(self):
        await asyncio.sleep(0.002)
        return np.full((576, 960, 3), self.screen, np.uint8)


class SimModels:
    def __init__(self, fail):
        self.fail = fail
        self.qwen = self.vision = self.tok = self

    @staticmethod
    def apply_chat_template(*args, **kw):
        return "synthetic text"

    def generate_stream_json(self, prompt, limit, publish, cancelled):
        assert prompt == "synthetic text" and limit == 32 and not cancelled()
        publish("搜索 |")
        publish("搜索 | 相机")
        return "搜索 | 相机", 2

    def see(self, rgb):
        if self.fail and rgb[0, 0, 0]:
            raise ArithmeticError("failed test Reader")
        return Prediction(torch.ones(29), torch.arange(29))

    @staticmethod
    def timings(j, board, end):
        assert board is None and j.origin < end <= perf_counter()
        return {}


@pytest.mark.parametrize("fault", [False, True])
def test_stimulus_and_shutdown_preserve_evidence_on_reader_fault(
    monkeypatch, tmp_path, fault
):
    desk = SimDesk()
    item = plan.warmups()[2]
    shadow = SimModels(fault)
    called = []
    monkeypatch.setattr(run, "browser_feed", lambda cdp: desk)
    monkeypatch.setattr(run.torch.cuda, "reset_peak_memory_stats", lambda: None)

    async def timer(seconds, timer):
        called.append((seconds, timer))
        await asyncio.sleep(0.008)

    monkeypatch.setattr(run, "hold", timer)

    async def exercise():
        return await run.observe(item, shadow, None, desk, None, tmp_path)

    if fault:
        with pytest.raises(ArithmeticError, match="test Reader"):
            asyncio.run(asyncio.wait_for(exercise(), 5))
        assert not (tmp_path / "warm-C.json").exists()
        row = load(tmp_path / "warm-C.error.json")
        assert row["error_type"] == "ArithmeticError"
    else:
        asyncio.run(asyncio.wait_for(exercise(), 5))
        row = load(tmp_path / "warm-C.json")
        check_subscription(row)
        assert row["subscription"]["wakes"]
        assert not row["effects"] and not row["bindings"] and not row["boundaries"]
    assert [w["state"] for w in row["windows"]] == [1, 0] * 4
    assert row["decoding"][0]["raw"] == "搜索 | 相机"
    assert row["captures"] and row["publications"]
    assert called == [(0.11, "wall"), (0.08, "wall")] + [(0.04, "wall")] * 8
    assert len(desk.images) == 9 and len(set(desk.images)) == 2
    assert not desk.opens and not desk.saves
