"""Worker-only synthetic controls. Never change the test process's scheduling."""

import asyncio
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from itertools import count, permutations
from types import SimpleNamespace

import pytest

from openskydive.online import affinity, reader_plan, run, supervise
from openskydive.online.affinity import (
    INVENTORY,
    Schedule,
    declaration,
    verify_affinity,
)
from openskydive.online.placement import Placement, verify_placement
from openskydive.online.publication_study import fingerprint
from openskydive.paired import evidence
from openskydive.recall.verified import ONLINE_PUBLICATION


class ThreadAPI:
    def __init__(self):
        self.mask = (1 << 32) - 1
        self.reads = 0
        self.writes = []
        self.fail_read = -1
        self.fail_set = -1

    def read(self):
        self.reads += 1
        if self.reads == self.fail_read:
            raise OSError("synthetic read failure")
        return self.mask

    def apply(self, value):
        self.writes.append(value)
        if len(self.writes) == self.fail_set:
            raise OSError("synthetic set failure")
        previous, self.mask = self.mask, value
        return previous


def placement():
    p = Placement.__new__(Placement)
    p.classes = {(0, i): i % 2 for i in range(32)}
    return p


@pytest.fixture
def worker(monkeypatch):
    monkeypatch.setattr(affinity.torch, "get_num_threads", lambda: 1)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    monkeypatch.setenv("MKL_NUM_THREADS", "1")
    with ThreadPoolExecutor(1) as pool:
        yield pool


@pytest.mark.parametrize(
    "arm,mask", [("A", 0xFFFFFFFF), ("H", 0xAAAAAAAA), ("L", 0x55555555)]
)
@pytest.mark.parametrize("fail", [True, False])
def test_only_forward_restricted_and_restored_on_same_worker(worker, arm, mask, fail):
    api = ThreadAPI()
    scope = Schedule(placement(), arm, api=api)
    assert scope.manifest()["arm"] == arm
    steps = count()

    def reader(x):
        assert api.mask == mask
        if fail:
            raise ArithmeticError("Reader failed")
        return x + 1

    vision = SimpleNamespace(reader=reader)
    j = SimpleNamespace(at=lambda: next(steps))
    wrapped = scope.wrap(vision, j)
    assert wrapped is not vision and vision.reader is reader
    assert api.writes == []
    task = worker.submit(wrapped.reader, 41)
    if fail:
        with pytest.raises(ArithmeticError):
            task.result()
    else:
        assert task.result() == 42
    assert worker.submit(api.read).result() == scope.full
    assert api.writes == ([] if arm == "A" else [mask, scope.full])
    assert j.reader_affinity == [
        {
            "start": 0,
            "threads": 1,
            "original": [16, 16],
            "active": scope.info["requested"],
            "bound_at": 1,
            "returned_at": 2,
            "on_return": scope.info["requested"],
            "restored": [16, 16],
            "end": 3,
        }
    ]


@pytest.mark.parametrize("index", [1, 2, 3, 4])
def test_readback_failures_stop_and_restore(worker, index):
    api = ThreadAPI()
    api.fail_read = index
    s = Schedule(placement(), "H", api=api)
    with pytest.raises(OSError, match="read failure"):
        worker.submit(s.call, lambda x: x, 3, lambda: 1, []).result()
    assert api.mask == s.full
    assert len(api.writes) == (0 if index == 1 else 2)


@pytest.mark.parametrize("index", [1, 2])
def test_apply_or_restore_failure_is_fatal(worker, index):
    api = ThreadAPI()
    api.fail_set = index
    s = Schedule(placement(), "L", api=api)
    records = []
    with pytest.raises(OSError, match="set failure"):
        worker.submit(s.call, lambda x: x, 3, lambda: 1, records).result()
    assert "restored" not in records[0]
    assert len(api.writes) == index


def test_no_override_of_existing_thread_restriction_or_main_thread(worker):
    api = ThreadAPI()
    s = Schedule(placement(), "L", api=api)
    with pytest.raises(ValueError, match="worker"):
        s.call(lambda x: x, 1, lambda: 1, [])
    api.mask = 127
    with pytest.raises(ValueError, match="already restricted"):
        worker.submit(s.call, lambda x: x, 1, lambda: 1, []).result()
    assert api.writes == [] and api.mask == 127


def test_change_during_model_rejected_and_restored(worker):
    api = ThreadAPI()
    s = Schedule(placement(), "H", api=api)

    def faulty(_):
        api.mask = s.full

    with pytest.raises(ValueError, match="mask at restoration"):
        worker.submit(s.call, faulty, 1, lambda: 1, []).result()
    assert api.mask == s.full


@pytest.mark.parametrize("field", ["group", "size", "too_wide", "class", "other"])
def test_inventory_restrictions(field):
    p = placement()
    x = p.classes
    if field == "group":
        x[1, 1] = x.pop((0, 1))
    if field == "size":
        x.pop((0, 14))
    if field == "too_wide":
        x[0, 64] = x.pop((0, 0))
    if field == "class":
        x[0, 2] = 2
    if field == "other":
        x[0, 0] = 1
    with pytest.raises(ValueError, match="processor group"):
        Schedule(p, "H", api=ThreadAPI())


@pytest.mark.parametrize(
    "field", ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "CUDA_VISIBLE_DEVICES", "torch"]
)
def test_no_cuda_or_multiple_threads(worker, monkeypatch, field):
    if field == "torch":
        monkeypatch.setattr(affinity.torch, "get_num_threads", lambda: 2)
    else:
        monkeypatch.setenv(field, "2")
    api = ThreadAPI()
    s = Schedule(placement(), "A", api=api)
    with pytest.raises(ValueError, match="supervisor"):
        s.manifest()
    if field == "torch":
        with pytest.raises(ValueError, match="intra-op"):
            worker.submit(s.call, lambda x: x, 1, lambda: 1, []).result()
        assert api.reads == 0


def sample(arm):
    m = {
        "reader_placement": deepcopy(INVENTORY),
        "reader_affinity": declaration(arm),
        "close_in_reader": False,
        "comparison": True,
        "receipt_publication_schema": ONLINE_PUBLICATION,
    }
    kind = affinity.CLASSES[arm]
    selected = m["reader_affinity"]["requested"]
    return m, {
        "readings": [
            {"reason": "normal", "start": 1, "end": 8},
            {"reason": "cache", "start": 9, "end": 10},
        ],
        "timings": {
            "cpu_reader": [
                {
                    "start": 4,
                    "end": 5,
                    "before_class": 0 if kind is None else kind,
                    "after_class": 1 if kind is None else kind,
                    "same_processor": False,
                }
            ]
        },
        "reader_affinity": [
            {
                "start": 2,
                "bound_at": 3,
                "returned_at": 6,
                "end": 7,
                "threads": 1,
                "original": [16, 16],
                "active": selected.copy(),
                "on_return": selected.copy(),
                "restored": [16, 16],
            }
        ],
    }


@pytest.mark.parametrize("arm", ["A", "H", "L"])
def test_valid_scope_and_optional_legacy(arm):
    m, row = sample(arm)
    verify_placement(m, row["timings"]["cpu_reader"])
    verify_affinity(m, row)
    del m["reader_affinity"], row["reader_affinity"]
    verify_affinity(m, row)


@pytest.mark.parametrize(
    "field",
    [
        "removed",
        "extra",
        "uncounted",
        "overlap",
        "reversed",
        "cache",
        "before",
        "after",
        "start",
        "end",
        "declared",
        "manifest",
        "returned",
        "mixed",
        "duplicate",
        "bound",
        "on_return",
        "clock",
        "negative",
        "threads",
        "width",
        "old",
        "natural",
        "publication",
        "restored",
        "mask",
        "nan",
        "infinite",
        "schema",
    ],
)
def test_scope_forgeries(field):
    m, row = sample("H")
    a = m["reader_affinity"]
    span = row["timings"]["cpu_reader"][0]
    rec = row["reader_affinity"][0]
    if field == "removed":
        del row["reader_affinity"]
    if field == "extra":
        rec["processor"] = 2
    if field == "uncounted":
        row["timings"]["cpu_reader"].clear()
    if field == "overlap":
        rec["end"] = 8.1
    if field == "reversed":
        span["end"] = 3
    if field == "cache":
        row["readings"][1]["reason"] = "normal"
    if field == "before":
        span["before_class"] = 0
    if field == "after":
        span["after_class"] = 0
    if field == "start":
        rec["start"] = 0.9
    if field == "end":
        rec["end"] = 4.9
    if field == "declared":
        a["arm"] = "A"
    if field == "manifest":
        del m["reader_affinity"]
    if field == "returned":
        rec["returned_at"] = 4.9
    if field == "mixed":
        rec["active"] = [1, 15]
    if field == "duplicate":
        row["reader_affinity"] *= 2
    if field == "bound":
        rec["bound_at"] = 4.1
    if field == "on_return":
        rec["on_return"] = [16, 16]
    if field == "clock":
        rec["start"] = True
    if field == "negative":
        row["readings"][0]["start"] = -1
    if field == "threads":
        rec["threads"] = True
    if field == "width":
        a["requested"][0] = False
    if field == "old":
        rec["original"] = [0, 16]
    if field == "natural":
        m["close_in_reader"] = True
    if field == "publication":
        m["receipt_publication_schema"] = None
    if field == "restored":
        rec["restored"] = [16, 15]
    if field == "mask":
        rec["active"][0] = False
    if field == "nan":
        rec["returned_at"] = float("nan")
    if field == "infinite":
        rec["bound_at"] = float("inf")
    if field == "schema":
        a["format"] = "legacy"
    with pytest.raises(ValueError):
        verify_affinity(m, row)


def test_all_six_orders_and_exact_child_options():
    assert set(reader_plan.SEQUENCES) == {"".join(t) for t in permutations("AHL")}
    assert all(
        Counter(a) == Counter(A=2, H=2, L=2)
        for a in zip(*reader_plan.SEQUENCES, strict=True)
    )
    assert list(reader_plan.DESIGN) == [f"rclass{i:02d}" for i in range(1, 19)]
    for name, (arm, off) in reader_plan.DESIGN.items():
        assert fingerprint(run.order(1, off)) == reader_plan.ORDERS[off]
        args = supervise.arguments(name, off, True, False, reader_schedule=arm)
        assert args == supervise.arguments(name, off, True, False) + [
            "--reader-schedule",
            arm,
        ]
    assert "--reader-schedule" not in supervise.arguments("memory08", 14, True, False)


@pytest.mark.parametrize(
    "arm,explicit,probe",
    [
        ("A", False, False),
        ("L", True, True),
        ("H", False, True),
        ("X", True, False),
        (1, True, False),
    ],
)
def test_no_unplanned_combination(arm, explicit, probe):
    with pytest.raises(ValueError):
        supervise.arguments("sample", 17, explicit, probe, reader_schedule=arm)
    with pytest.raises(ValueError, match="scheduling requires"):
        asyncio.run(
            run.run(
                "sample",
                1,
                17,
                verify_publication=explicit,
                close_in_reader=probe,
                cpu_placement=True,
                reader_schedule=arm,
            )
        )


def test_preflight_errors_pause_before_second_process(tmp_path, monkeypatch):
    monkeypatch.setattr(evidence, "OUT", tmp_path)
    monkeypatch.setattr(reader_plan, "head", lambda: "a" * 40)
    calls = []

    def fake(name, off, **kwargs):
        calls.append((name, off, kwargs))
        return 1

    monkeypatch.setattr(reader_plan, "supervise", fake)
    with pytest.raises(ValueError, match="pause"):
        reader_plan.collect({"head": "a" * 40})
    assert calls == [("rclass01", 17, {"explicit": True, "reader_schedule": "A"})]
    with pytest.raises(FileExistsError):
        reader_plan.collect({"head": "a" * 40})
    assert len(calls) == 1


def test_record_failed_setup_before_opening_browser(tmp_path, monkeypatch):
    monkeypatch.setattr(evidence, "OUT", tmp_path)
    monkeypatch.setattr(run, "cpu_models", lambda: None)
    monkeypatch.setattr(run.torch, "set_num_threads", lambda n: None)
    monkeypatch.setattr(run, "Placement", placement)

    def fail(*args):
        raise OSError("local fault")

    monkeypatch.setattr(run, "Schedule", fail)
    with pytest.raises(OSError):
        asyncio.run(
            run.run(
                "unavailable",
                1,
                17,
                cpu_placement=True,
                verify_publication=True,
                reader_schedule="A",
            )
        )
    assert evidence.load(tmp_path / "unavailable" / "affinity.error.json") == {
        "stage": "reader_affinity_init",
        "exception": "OSError",
    }
