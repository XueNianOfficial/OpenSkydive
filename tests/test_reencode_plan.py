"""Offline checks of pulse06 order, clocks and the worker admission boundary."""

import ast
import inspect
import os
from collections import Counter
from copy import deepcopy
from datetime import datetime, timedelta
from itertools import pairwise, permutations
from types import SimpleNamespace

import pytest

from openskydive.overlap.disclosure import fingerprint
from openskydive.paired import ROOT
from openskydive.paired.evidence import digest, load, write
from openskydive.paired.hardware import Board
from openskydive.reencode import launch, plan, policy, worker
from openskydive.transient import consumption_run

START, END = map(datetime.fromisoformat, plan.SLOT)
MICRO = timedelta(microseconds=1)


def test_preregistration_text_and_all_directed_neighbors():
    assert len(plan.design()) == 96 and len(plan.jobs()) == 100
    assert len(plan.evidence_names()) == 103
    assert [(r["arm"], r["seed"], r["duration_ms"]) for r in plan.warmups()] == [
        (a, 7650, 40) for a in "ASFR"
    ]
    for doc, sha in plan.DOCS.items():
        assert digest(ROOT / doc) == sha
        text = (ROOT / doc).read_text(encoding="utf8")
        cells = [
            line.strip("|").split("|")
            for line in text.splitlines()
            if line.startswith("|76")
        ]
        assert len(cells) == 6
        for _, _, *orders in cells:
            assert len(orders) == 4
            assert all(set(s) == set("ASFR") for s in zip(*orders, strict=True))
            assert Counter(p for s in orders for p in pairwise(s)) == Counter(
                permutations("ASFR", 2)
            )
        raw = [
            [int(seed), int(ms), index, arm]
            for index in range(4)
            for seed, ms, *orders in cells
            for arm in orders[index]
        ]
        assert fingerprint(raw) == plan.ORDER and plan.ORDER in text
        assert raw == [
            [r["seed"], r["duration_ms"], r["pair"], r["arm"]] for r in plan.design()
        ]
        assert [r["position"] for r in plan.design()] == list(range(4)) * 24
    assert all(
        r["timer"] == "wall"
        and r["mode"] == "priority"
        and r["role"] == "C"
        and r["publication_audit"] is True
        for r in plan.jobs()
    )


def test_no_oracle_inputs_or_dispatch_and_same_physical_collection():
    assert worker.stimulate is consumption_run.stimulate
    assert worker.measure is consumption_run.measure
    src = ast.parse(inspect.getsource(policy))
    names = (
        {n.id for n in ast.walk(src) if isinstance(n, ast.Name)}
        | {n.attr for n in ast.walk(src) if isinstance(n, ast.Attribute)}
        | {n.value for n in ast.walk(src) if isinstance(n, ast.Constant)}
    )
    assert not names.intersection(
        {
            "ack",
            "until",
            "seed",
            "pair",
            "position",
            "duration_ms",
            "templates",
            "windows",
            "expected_centers",
            "desk",
            "stimulate",
            "measure",
            "dispatch",
            "request_fresh",
            "notify_action_dispatched",
            "materials",
            "COMMAND",
        }
    )
    assert set(inspect.signature(policy.BoundedEyes).parameters) == {
        "source",
        "vision",
        "journal",
        "arm",
    }
    assert "desk.dispatch" not in inspect.getsource(worker)
    assert "MeasuredPipeline(models.qwen, eyes, None," in inspect.getsource(worker)


@pytest.mark.parametrize("launching", [True, False])
def test_utc_slot_includes_start_and_rejects_inadequate_remaining_time(launching):
    stop = END - timedelta(seconds=600 if launching else 30)
    for time in (START, stop - MICRO):
        launch.check_slot(time, launching=launching)
    for time in (START - MICRO, stop, END):
        with pytest.raises(ValueError):
            launch.check_slot(time, launching=launching)


def fake_clock(monkeypatch, *stamps):
    it = iter(stamps)
    monkeypatch.setattr(
        worker,
        "datetime",
        SimpleNamespace(now=lambda _: next(it), fromisoformat=datetime.fromisoformat),
    )


@pytest.mark.parametrize("late", [False, True])
@pytest.mark.parametrize("fail", [False, True])
def test_admission_stops_timer_even_on_error(monkeypatch, fail, late):
    calls = []

    class TimerProbe:
        def __init__(self, timeout, cb):
            assert timeout == 150 and callable(cb)

        def start(self):
            calls.append("start")

        def cancel(self):
            calls.append("cancel")

        def join(self):
            calls.append("join")

    def prepare(name, suite, jobs, *, scope):
        assert (name, suite, jobs, scope) == (
            plan.NAME,
            plan.SUITE,
            plan.design(),
            plan.SCOPE,
        )
        calls.append("prepare")
        if fail:
            raise RuntimeError("fixture admission failed")
        return "stub"

    fake_clock(
        monkeypatch,
        START + timedelta(seconds=30),
        START + timedelta(seconds=180) + late * MICRO,
    )
    monkeypatch.setattr(worker, "Timer", TimerProbe)
    monkeypatch.setattr(worker, "prepare", prepare)
    if fail or late:
        with pytest.raises(RuntimeError if fail else ValueError):
            worker.admit(START.isoformat())
    else:
        assert worker.admit(START.isoformat()) == "stub"
    assert calls == ["start", "prepare", "cancel", "join"]


@pytest.mark.parametrize(
    "index,value",
    [
        (0, 96.999999),
        (0, 100.000001),
        (1, 101),
        (2, -1),
        (3, 12287.99),
        (3, float("nan")),
        (4, 85),
        (4, float("nan")),
        (5, float("inf")),
    ],
)
def test_resident_checks_block_pressure_and_stale_samples(monkeypatch, index, value):
    fake_clock(monkeypatch, START, START, START)
    monkeypatch.setattr(worker, "now", lambda: 100)
    board = Board()
    row = [97, 100, 10000, 12288, 84.99, 30]
    board.samples.append(row)
    assert worker.before_request(board, "test") == {
        "run": "test",
        "sample": row[1:],
        "age_ms": 3000,
    }
    row[index] = value
    with pytest.raises(ValueError):
        worker.before_request(board, "test")
    board.error = RuntimeError("telemetry failed")
    with pytest.raises(ValueError):
        worker.before_request(board, "test")


def test_reject_changed_preflight_and_occupied_study_before_board_or_launch(
    tmp_path, monkeypatch
):
    def never():
        pytest.fail("unexpected hardware query")

    monkeypatch.setattr(launch, "physical_zero", never)
    monkeypatch.setattr(launch, "run_path", lambda name: tmp_path / name)
    monkeypatch.setattr(launch, "inventory", dict)
    monkeypatch.setattr(launch, "head", lambda: "test")
    pre = launch.declaration("test", {})
    for key in pre:
        with pytest.raises(ValueError):
            launch.supervise({**pre, key: None})
    for prefix in ("", "trace-raw-"):
        dest = tmp_path / (prefix + plan.NAME)
        dest.mkdir()
        with pytest.raises(ValueError):
            launch.supervise(pre)
        dest.rmdir()


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    folder = tmp_path_factory.mktemp("synthetic-receipts")
    for name in plan.evidence_names():
        write(folder / name, {"stub": name})
    return folder, {k: digest(folder / k) for k in plan.evidence_names()}


@pytest.mark.parametrize(
    "failure",
    [
        None,
        "worker_pid",
        "created",
        "parent",
        "device",
        "digest",
        "head",
        "file_missing",
        "extra_file",
        "worker_error",
        "exit_time",
        "late_accept",
        "runtime",
        "early_start",
    ],
)
def test_final_acceptance_is_bound_to_103_files_and_direct_identity(
    files, tmp_path, monkeypatch, failure
):
    folder, hashes = files
    monkeypatch.setattr(launch, "head", lambda: "rev")
    monkeypatch.setattr(launch, "inventory", dict)
    monkeypatch.setattr(launch, "runtime_identity", lambda: "a" * 64)
    monkeypatch.setattr(
        launch,
        "datetime",
        SimpleNamespace(
            now=lambda _: END if failure == "late_accept" else END - MICRO,
            fromisoformat=datetime.fromisoformat,
        ),
    )
    pid = os.getpid() + 10
    session = "b" * 32
    info = {
        "supervisor_pid": os.getpid(),
        "start": START.isoformat(),
        "device": "example",
        "session": session,
        "args": plan.ARGS,
        "runtime": "a" * 64,
        "preflight": launch.declaration("rev", {}),
    }
    identity = {
        "session": session,
        "pid": pid,
        "parent_pid": os.getpid(),
        "created": 700,
        "runtime": info["runtime"],
    }
    started = {**identity, "verified_utc": (START + MICRO).isoformat()}
    child = {
        **identity,
        "device": "example",
        "postflight": hashes["postflight.json"],
        "files": deepcopy(hashes),
    }
    exit_record = {
        "session": session,
        "supervisor_pid": os.getpid(),
        "pid": pid,
        "created": 700,
        "status": 0,
        "head": "rev",
        "end": (END - 2 * MICRO).isoformat(),
        "files": child["files"],
    }
    if failure == "worker_pid":
        child["pid"] += 1
    elif failure == "created":
        started["created"] += 1
    elif failure == "parent":
        started["parent_pid"] += 1
    elif failure == "device":
        child["device"] += "-other"
    elif failure == "digest":
        child["files"]["manifest.json"] = "a" * 64
    elif failure == "head":
        exit_record["head"] = "other"
    elif failure == "file_missing":
        child["files"].pop("warmup.json")
    elif failure == "extra_file":
        child["files"]["extra.json"] = "b" * 64
    elif failure == "worker_error":
        exit_record["status"] = 1
    elif failure == "exit_time":
        exit_record["end"] = START.isoformat()
    elif failure == "runtime":
        child["runtime"] = "c" * 64
    elif failure == "early_start":
        info["start"] = (START - MICRO).isoformat()
    for name, data in zip(
        ("launch", "started", "child", "exit"),
        (info, started, child, exit_record),
        strict=True,
    ):
        write(tmp_path / (name + ".json"), data)
    result = tmp_path / "accepted.json"
    if failure:
        with pytest.raises(ValueError):
            launch.accept(tmp_path, folder, info, pid, 700)
        assert not result.exists()
    else:
        launch.accept(tmp_path, folder, info, pid, 700)
        assert load(result)["receipts"] == {
            n: digest(tmp_path / (n + ".json"))
            for n in ("launch", "started", "child", "exit")
        }
        with pytest.raises(FileExistsError):
            launch.accept(tmp_path, folder, info, pid, 700)
