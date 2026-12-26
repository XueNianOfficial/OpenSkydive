"""No GPU. Check old immutable host traces, synthetic launcher failures and private fields."""

import json
import sqlite3
from copy import deepcopy
from types import SimpleNamespace

import pytest

from openskydive.overlap import PHASES, archive, disclosure
from openskydive.overlap.archive import SUPERVISED, archived, report
from openskydive.overlap.disclosure import VERSION, strict_json
from openskydive.overlap.proof import (
    bind_cuda,
    host_hashes,
    physical_zero,
    verify_completion,
)
from openskydive.overlap.supervise import SESSION, supervise
from openskydive.paired import ROOT
from openskydive.paired.evidence import digest, write

CARD = "GPU-00000000-1111-2222-3333-444444444444"


def test_reviewed_supervision_code():
    for key, pin in SUPERVISED.items():
        assert digest(ROOT / "openskydive" / "overlap" / key) == pin


def test_device_selection_is_not_an_ordinal_guess(monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    answer = ["0, " + CARD + "\n"]
    monkeypatch.setattr("subprocess.check_output", lambda *a, **kw: answer[0])
    assert physical_zero() == CARD
    cuda = SimpleNamespace(
        device_count=lambda: 1,
        current_device=lambda: 0,
        get_device_properties=lambda ordinal: SimpleNamespace(uuid=CARD[4:]),
    )
    with pytest.raises(ValueError):
        bind_cuda({"device": CARD}, cuda)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", CARD)
    assert bind_cuda({"device": CARD}, cuda) == CARD
    with pytest.raises(ValueError):
        bind_cuda({"device": "0"}, cuda)
    cuda.get_device_properties = lambda i: SimpleNamespace(uuid=CARD[:-1] + "0")
    with pytest.raises(ValueError):
        bind_cuda({"device": CARD}, cuda)
    for mask in ("", "0", "1", CARD + "0", "-1"):
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", mask)
        with pytest.raises(ValueError):
            physical_zero()
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    for value in ("", "1, " + CARD, "0, " + CARD + "\n1, " + CARD, "0, uuid"):
        answer[0] = value
        with pytest.raises(ValueError):
            physical_zero()


@pytest.mark.parametrize("status", [0, 1, 3])
def test_supervisor_forwards_actual_process_result(tmp_path, monkeypatch, status):
    logs = tmp_path / "artifacts" / "paired" / "trace-raw-window42"
    logs.mkdir(parents=True)
    write(logs / "launcher.json", {})
    context = {}

    def run(argv, *, cwd, check, env):
        assert cwd == tmp_path and check is False
        assert argv[-4:] == [
            "openskydive.overlap.run",
            "window42",
            "graph",
            "--traced-process",
        ]
        context["session"] = env[SESSION]
        return SimpleNamespace(returncode=status)

    monkeypatch.setattr("subprocess.run", run)
    assert supervise("window42", "graph", True, root=tmp_path) == status
    assert json.loads((logs / "child-exit.json").read_bytes()) == {
        **context,
        "status": status,
    }
    assert len(context["session"]) == 32
    with pytest.raises(ValueError):
        supervise("window42", "graph", True, root=tmp_path)


def logged(tmp_path, traced=True):
    root = tmp_path / "run"
    logs = tmp_path / "logs"
    root.mkdir()
    logs.mkdir()
    for phase in ["manifest", "startup", *PHASES]:
        write(root / (phase + ".json"), {"test": phase})
    launch = {
        "device": CARD,
        "mode": "native",
        "traced": traced,
        "version": VERSION if traced else None,
    }
    write(logs / "launcher.json", launch)
    write(logs / "process.json", {"pid": 313, "device": 0, "uuid": CARD})
    write(logs / "exit.json", {"status": 0})
    write(
        logs / "finished.json",
        {"session": "a" * 32, "pid": 313, "host": host_hashes(root)},
    )
    write(logs / "child-exit.json", {"session": "a" * 32, "status": 0})
    run = {
        "id": "window42",
        "startup": {
            "mode": "native",
            "nsys_version": launch["version"],
            "trace_requested": traced,
        },
    }
    if traced:
        write(logs / "nvtx.json", [])
        (logs / "report.nsys-rep").write_bytes(
            b"NVIDIA Tegra Profiler Report " + b"X" * 80
        )
        db = sqlite3.connect(":memory:")
        db.executescript("""
            CREATE TABLE TARGET_INFO_CUDA_DEVICE(cudaId,pid,uuid);
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start,end,globalPid,deviceId);
            CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME(correlationId);
            CREATE TABLE NVTX_EVENTS(start);
            CREATE TABLE StringIds(id);
            INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES(2,7,(313 << 24),0);
        """)
        db.execute("INSERT INTO TARGET_INFO_CUDA_DEVICE VALUES(0,313,?)", (CARD[4:],))
        (logs / "report.sqlite").write_bytes(db.serialize())
        db.close()
    return root, logs, run


@pytest.mark.parametrize("traced", [True, False])
def test_local_completion_includes_only_observed_files(tmp_path, traced):
    folder, logs, run = logged(tmp_path, traced)
    receipt = verify_completion(folder, logs, run, sealing=True)
    assert set(receipt["files"]) == (
        {"report.nsys-rep", "report.sqlite"} if traced else set()
    )
    with pytest.raises(ValueError):
        verify_completion(folder, logs, run)
    write(logs / "completion.json", receipt)
    assert verify_completion(folder, logs, run) == receipt
    assert CARD not in json.dumps(receipt)


@pytest.mark.parametrize(
    "missing",
    [
        "report.nsys-rep",
        "report.sqlite",
        "exit.json",
        "child-exit.json",
        "finished.json",
        "process.json",
        "nvtx.json",
        "launcher.json",
    ],
)
def test_outer_success_and_measurement_do_not_suffice(tmp_path, missing):
    folder, logs, run = logged(tmp_path)
    assert (folder / "measure.json").exists()
    (logs / missing).unlink()
    with pytest.raises(ValueError):
        verify_completion(folder, logs, run, sealing=True)


@pytest.mark.parametrize(
    "bad",
    [
        "marker",
        "sidecar",
        "report",
        "sqlite",
        "phase",
        "warmup",
        "raw_replaced",
        "changed_session",
        "different_pid",
        "wrong_uuid",
        "false_zero",
        "child_failure",
        "outer_failure",
        "historical",
    ],
)
def test_collected_but_invalid_attempt(tmp_path, bad):
    folder, logs, run = logged(tmp_path)
    seal = verify_completion(folder, logs, run, sealing=True)
    write(logs / "completion.json", seal)

    def alter(name, **k):
        path = logs / (name + ".json")
        path.write_text(json.dumps({**json.loads(path.read_bytes()), **k}))

    if bad == "marker":
        (logs / "error.log").touch()
    if bad == "sidecar":
        (logs / "report.sqlite-wal").touch()
    if bad == "report":
        (logs / "report.nsys-rep").write_bytes(b"")
    if bad == "sqlite":
        (logs / "report.sqlite").write_bytes(b"SQLite format 3\x00" + b"bad" * 100)
    if bad == "phase":
        (folder / "measure.json").write_bytes(b"{}")
    if bad == "warmup":
        (folder / "warm1.json").write_bytes(b"{}")
    if bad == "raw_replaced":
        (logs / "report.nsys-rep").write_bytes(
            b"NVIDIA Tegra Profiler Report " + b"0" * 150
        )
    if bad == "changed_session":
        alter("finished", session="a" * 31 + "b")
    if bad == "different_pid":
        alter("finished", pid=314)
    if bad == "wrong_uuid":
        alter("process", uuid=CARD[:-1] + "7")
        alter("launcher", device=CARD[:-1] + "7")
    if bad == "false_zero":
        alter("child-exit", status=False)
    if bad == "child_failure":
        alter("child-exit", status=1)
    if bad == "outer_failure":
        alter("exit", status=1)
    if bad == "historical":
        run["id"] = "window05"
    with pytest.raises(ValueError):
        verify_completion(folder, logs, run)


@pytest.fixture(scope="module")
def public():
    return archived("overlap01")[0]


@pytest.mark.parametrize(
    "where",
    [
        (),
        ("runs", 1),
        ("runs", 1, "manifest"),
        ("runs", 1, "startup"),
        ("runs", 1, "startup", "graph"),
        ("runs", 1, "manifest", "backbone"),
        ("runs", 1, "manifest", "packages"),
        ("runs", 1, "manifest", "sources"),
        ("runs", 1, "manifest", "published_audit", "parallel"),
        ("runs", 1, "manifest", "sha256"),
        ("runs", 1, "manifest", "shards"),
        ("runs", 1, "manifest", "order", 0),
        ("runs", 1, "rows", 0),
        ("runs", 1, "rows", 1, "qwen"),
        ("runs", 1, "rows", 2, "reader", 0),
        ("runs", 1, "rows", 1, "reader_cuda", 0),
    ],
)
@pytest.mark.parametrize("supervised", [True, False])
def test_no_unknown_fields_in_host_export(public, where, supervised, monkeypatch):
    data = deepcopy(public)
    if supervised:
        # Exercise structural checks even without the whole-row history pins.
        monkeypatch.setattr(
            disclosure, "REVIEWED_SOURCES", disclosure.HISTORICAL_SOURCES
        )
        for i, r in enumerate(data["runs"]):
            r["id"] = f"window{80 + i}"
            r["startup"]["collector"] = SUPERVISED
        report(data)
    obj = data
    for key in where:
        obj = obj[key]
    obj["private_local_path"] = "example"
    with pytest.raises(ValueError):
        report(data)


@pytest.mark.parametrize(
    "missing",
    [
        "report.sqlite",
        "report.nsys-rep",
        "child-exit.json",
        "finished.json",
        "completion.json",
    ],
)
def test_gather_cannot_rescue_partial_measurement(
    public, tmp_path, monkeypatch, missing
):
    folder, logs, run = logged(tmp_path)
    trial = deepcopy(public["runs"][2])
    trial["id"] = run["id"]
    trial["startup"]["collector"] = SUPERVISED
    monkeypatch.setattr(disclosure, "REVIEWED_SOURCES", disclosure.HISTORICAL_SOURCES)
    monkeypatch.setattr(
        archive,
        "run_path",
        lambda name: logs if name.startswith("trace-raw-") else folder,
    )
    for key, value in [
        ("manifest", trial["manifest"]),
        ("startup", trial["startup"]),
        *zip(PHASES, trial["rows"], strict=True),
    ]:
        (folder / (key + ".json")).write_text(json.dumps(value), encoding="utf8")
    (logs / "finished.json").write_text(
        json.dumps({"session": "a" * 32, "pid": 313, "host": host_hashes(folder)})
    )
    write(
        logs / "completion.json", verify_completion(folder, logs, trial, sealing=True)
    )
    (logs / missing).unlink()
    with pytest.raises(ValueError, match="missing"):
        archive.gather(run["id"])


def test_parse_duplicate_or_nonfinite():
    for raw in ['{"a":0,"a":0}', '{"x":{"inner":1,"inner":2}}', '{"x":NaN}']:
        with pytest.raises(ValueError):
            strict_json(raw)
