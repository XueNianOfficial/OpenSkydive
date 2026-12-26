"""Synthetic fault paths and process receipts. No CUDA, browser or model loader."""

import asyncio
import io
import os
from copy import deepcopy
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
from openskydive.transient import process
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
    "fault",
    [
        "",
        "status",
        "launch",
        "pid",
        "parent",
        "uuid",
        "session",
        "postflight",
        "head",
        "started",
        "runtime",
        "created",
        "file_change",
        "extra",
        "missing",
    ],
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
        pid = os.getpid() + 1

        def __init__(self, args, **opts):
            if fault == "launch":
                raise OSError("fake launch")
            assert args[1:] == plan.ARGS
            assert opts["stdin"] == plan.subprocess.PIPE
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

        def communicate(self, msg):
            nonlocal revision
            assert msg == process.handshake(self.session, os.getpid(), self.pid, 8374)
            run_dir.mkdir()
            if fault != "missing":
                write(run_dir / "example.json", {"fixture": True})
            if fault == "extra":
                write(run_dir / "extra.json", {"fixture": True})
            runtime = process.runtime_identity()
            who = process.request(self.session, os.getpid(), self.pid, 8374)
            write(
                logs / "started.json",
                {
                    **who,
                    "pid": self.pid if fault != "started" else self.pid + 1,
                    "runtime": runtime,
                    "verified_utc": datetime.now(UTC).isoformat(),
                },
            )
            if fault == "status":
                self.returncode = 19
                return
            write(run_dir / "postflight.json", {"fixture": True})
            write(
                logs / "child.json",
                {
                    "session": self.session
                    if fault != "session"
                    else self.session + "a",
                    "pid": self.pid if fault != "pid" else self.pid + 1,
                    "parent_pid": os.getpid() if fault != "parent" else os.getpid() + 2,
                    "created": 8375 if fault == "created" else 8374,
                    "files": {p.name: digest(p) for p in run_dir.glob("*.json")},
                    "runtime": runtime if fault != "runtime" else "0" * 64,
                    "device": card if fault != "uuid" else card + "1",
                    "postflight": digest(run_dir / "postflight.json")
                    if fault != "postflight"
                    else "0" * 64,
                },
            )
            if fault == "head":
                revision = "new-head"
            if fault == "file_change":
                (run_dir / "example.json").write_bytes(b"{}")
            self.returncode = 0

    monkeypatch.setattr(plan, "run_path", lambda name: tmp_path / name)
    monkeypatch.setattr(plan, "head", lambda: revision)
    monkeypatch.setattr(plan, "physical_zero", lambda: card)
    monkeypatch.setattr(plan, "creation_ticks", lambda proc: 8374)
    monkeypatch.setattr(
        plan, "evidence_names", lambda: {"example.json", "postflight.json"}
    )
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
    assert (logs / "accepted.json").exists() == (fault == "")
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


@pytest.mark.skipif(os.name != "nt", reason="Windows process handle and venv launcher")
@pytest.mark.parametrize(
    "fault", [None, "pid", "parent", "session", "short", "runtime", "created"]
)
def test_real_direct_interpreter_without_cuda(fault):
    assert process.probe(fault) is (fault is None)


@pytest.mark.parametrize(
    "key", ["session", "supervisor_pid", "runtime", "message", "pid", "tail"]
)
def test_worker_rejects_wrong_private_handshake(monkeypatch, key):
    session = "a" * 32
    monkeypatch.setenv(process.TOKEN, session)
    monkeypatch.setattr(process, "creation_ticks", lambda: 1234)
    live = {
        "session": session,
        "supervisor_pid": os.getppid(),
        "runtime": process.runtime_identity(),
    }
    incoming = process.handshake(session, os.getppid(), os.getpid(), 1234)
    assert process.authenticate(live, io.BytesIO(incoming)) == process.request(
        session, os.getppid(), os.getpid(), 1234
    )
    forged = live.copy()
    if key in forged:
        del forged[key]
    elif key == "message":
        incoming = incoming[:-1]
    elif key == "tail":
        incoming += b"x"
    else:
        incoming = process.handshake(session, os.getppid(), os.getpid() + 1000, 1234)
    with pytest.raises(ValueError):
        process.authenticate(forged, io.BytesIO(incoming))


@pytest.mark.parametrize(
    "section,keys",
    [
        (0, ("session", "supervisor_pid", "runtime")),
        (1, ("session", "parent_pid", "pid", "runtime", "created")),
        (2, ("session", "parent_pid", "pid", "runtime", "created")),
        (3, ("session", "supervisor_pid", "pid", "status", "created")),
    ],
)
def test_supervisor_rejects_missing_crossed_and_boolean_process_records(section, keys):
    nonce = "1" * 32
    launch = {"session": nonce, "supervisor_pid": 1, "runtime": "a" * 64}
    child = {**process.request(nonce, 1, 2, 1234), "runtime": "a" * 64}
    exit_record = {
        "session": nonce,
        "pid": 2,
        "supervisor_pid": 1,
        "status": 0,
        "created": 1234,
    }
    records = [launch, child, child.copy(), exit_record]
    process.verify_direct(*records)
    for k in keys:
        for value in (None, True, False, "2" * 32, 333):
            copy = deepcopy(records)
            if value is None:
                copy[section].pop(k)
            else:
                copy[section][k] = value
            with pytest.raises(ValueError):
                process.verify_direct(*copy)


@pytest.mark.parametrize(
    "parent,worker", [(1, 1), (True, 2), (1, 2.0), (0, 1), (2, -1)]
)
def test_no_intermediate_pid_exception(parent, worker):
    with pytest.raises(ValueError):
        process.request("b" * 32, parent, worker, 1234)


def test_no_nested_launcher_override():
    with pytest.raises(ValueError):
        process.interpreter({process.LAUNCHER: "another-environment"})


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
