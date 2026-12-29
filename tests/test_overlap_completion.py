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
from openskydive.paired.run import sources
from openskydive.transient.review import PULSE_SOURCES

CARD = "GPU-00000000-1111-2222-3333-444444444444"


def test_reviewed_supervision_code():
    for key, pin in SUPERVISED.items():
        assert digest(ROOT / "openskydive" / "overlap" / key) == pin


def test_real_merged_source_inventory(public):
    # Pin the merged tree (3555d4c) independently of the historical export gates.
    inventory = sources()
    assert len(inventory) == 110
    assert (
        disclosure.fingerprint(inventory)
        == "c4621396882364ee0abccf80553765d9f09e30d31332c0c4a900422722c60169"
    )
    # Only this test reconstructs the earlier snapshots. Collectors keep all files.
    additions = {
        "openskydive/duplex/causal_dispatch_audit.py",
        "openskydive/duplex/causal_dispatch_controls.py",
        "openskydive/duplex/causal_headless_controls.py",
        "openskydive/duplex/causal_headless_evidence.py",
        "openskydive/duplex/causal_headless_supervisor.py",
        "openskydive/duplex/causal_live_audit.py",
        "openskydive/duplex/causal_live_controls.py",
        "openskydive/duplex/transaction_ast.py",
    }
    assert additions <= inventory.keys()
    reviewed = {k: v for k, v in inventory.items() if k not in additions}
    assert len(reviewed) == 102
    assert disclosure.fingerprint(reviewed) == disclosure.REVIEWED_SOURCES
    listwise = {
        "openskydive/duplex/listwise_navigation_data.py",
        "openskydive/duplex/listwise_navigation_protocol.py",
        "openskydive/duplex/listwise_navigation_verifier.py",
    }
    pulse = {k: v for k, v in reviewed.items() if k not in listwise}
    assert len(pulse) == 99
    assert disclosure.fingerprint(pulse) == PULSE_SOURCES

    data = deepcopy(public)
    for i, r in enumerate(data["runs"]):
        r["id"] = f"window{90 + i}"
        r["startup"]["collector"] = SUPERVISED
        r["manifest"]["sources"] = inventory
    with pytest.raises(ValueError, match="unreviewed"):
        report(data)
    for r in data["runs"]:
        r["manifest"]["sources"] = reviewed
    report(data)
    reviewed["openskydive/duplex/listwise_navigation_protocol.py"] = "0" * 64
    with pytest.raises(ValueError, match="unreviewed"):
        report(data)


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
        "rows": [{"qwen_cuda": [{}] * 4}],
        "startup": {
            "mode": "native",
            "nsys_version": launch["version"],
            "trace_requested": traced,
        },
    }
    if traced:
        (logs / "report.nsys-rep").write_bytes(
            b"NVIDIA Tegra Profiler Report " + b"X" * 80
        )
        db = sqlite3.connect(":memory:")
        db.executescript("""
            CREATE TABLE TARGET_INFO_CUDA_DEVICE(cudaId,pid,uuid);
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start,end,globalPid,deviceId,contextId,streamId);
            CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME(correlationId);
            CREATE TABLE NVTX_EVENTS(start,end,globalTid,eventType,domainId,text,textId);
            CREATE TABLE StringIds(id,value);
            INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES(12,17,(1 << 56) | (313 << 24),0,1,7);
        """)
        closed = [(10, 500, 1, "openskydive.measure"), (11, 160, 2, "openskydive.qwen")]
        closed.extend(
            (12 + i * 10, 20 + i * 10, 3, "openskydive.reader") for i in range(16)
        )
        records = []
        for a, b, tid, label in closed:
            db.execute(
                "INSERT INTO NVTX_EVENTS VALUES(?,?,?,59,0,?,NULL)",
                (a, b, (1 << 56) | (313 << 24) | tid, label),
            )
            records.extend([(a, [tid, label, -1]), (b, [tid, None, -1])])
        write(logs / "nvtx.json", [r for _, r in sorted(records)])
        db.execute("INSERT INTO TARGET_INFO_CUDA_DEVICE VALUES(0,313,?)", (CARD[4:],))
        db.commit()
        (logs / "report.sqlite").write_bytes(db.serialize())
        db.close()
    return root, logs, run


@pytest.mark.parametrize(
    "backend",
    [None, [], {}, False, "", [[1, "openskydive.measure", -1]], [[1]], ["abc"]],
)
def test_no_marker_bypass_even_before_sealing(tmp_path, backend):
    folder, logs, run = logged(tmp_path)
    (logs / "nvtx.json").write_text(json.dumps(backend))
    with pytest.raises(ValueError):
        verify_completion(folder, logs, run, sealing=True)


@pytest.mark.parametrize(
    "change",
    [
        "globalPid=(313 << 24)",
        "globalPid=globalPid+1",
        "deviceId=1",
        "start=4,end=10",
        "start=500,end=503",
        "start=12,end=12",
        "end=NULL",
        "start=-1",
    ],
)
def test_only_complete_pid_and_in_window_kernel_accepted(tmp_path, change):
    folder, logs, run = logged(tmp_path)
    path = logs / "report.sqlite"
    db = sqlite3.connect(":memory:")
    original = path.read_bytes()
    db.deserialize(original)
    db.execute("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET " + change)
    # For a deserialized database serialize() can expose the original backing
    # bytes until the transaction actually commits.
    db.commit()
    path.write_bytes(db.serialize())
    db.close()
    assert path.read_bytes() != original
    with pytest.raises(ValueError, match="in-window"):
        verify_completion(folder, logs, run, sealing=True)


def test_missing_stack_check_blocks_seal(tmp_path, monkeypatch):
    from openskydive.overlap import device

    folder, logs, run = logged(tmp_path)
    monkeypatch.setattr(device, "inspect", lambda *a, **k: ({}, {}))
    with pytest.raises(ValueError, match="stack check"):
        verify_completion(folder, logs, run, sealing=True)


@pytest.mark.parametrize("mutation", ["board", "changed", "mixed"])
def test_controls_must_bind_the_same_device(tmp_path, monkeypatch, mutation):
    monkeypatch.setattr(archive, "run_path", lambda name: tmp_path / name)
    trials = [{"id": f"window{60 + i}"} for i in range(4)]
    for trial in trials:
        path = tmp_path / ("trace-raw-" + trial["id"])
        path.mkdir()
        write(path / "process.json", {"uuid": CARD})
        write(
            path / "completion.json",
            {
                "evidence": disclosure.fingerprint(trial),
                "private": {"process.json": digest(path / "process.json")},
            },
        )
    archive.same_board(trials)
    proc = path / "process.json"
    proc.write_text(json.dumps({"uuid": CARD[:-1] + "0"}))
    if mutation == "board":
        (path / "completion.json").write_text(
            json.dumps(
                {
                    "evidence": disclosure.fingerprint(trial),
                    "private": {"process.json": digest(proc)},
                }
            )
        )
    if mutation == "mixed":
        trials[0]["id"] = "window01"
    with pytest.raises(ValueError):
        archive.same_board(trials)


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
