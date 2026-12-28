"""Fabricated receipts and in-memory samples. No system monitor, Job, launch, or weights."""

from copy import deepcopy
from dataclasses import asdict
from datetime import UTC, datetime, timedelta

import pytest

from openskydive.check_forward import ADDENDUM, DESIGN, FORMAT
from openskydive.check_forward import supervise as sup
from openskydive.check_forward.chain import (
    PHASES,
    Series,
    drained,
    files,
    launch_prefix,
    monitor_evidence,
    resource_checks,
)
from openskydive.check_forward.child import identity
from openskydive.check_forward.job import Job, anchor_matches
from openskydive.check_forward.plan import PINS, ROOT, plan, population, sessions
from openskydive.check_forward.store import (
    Store,
    blob,
    blob_path,
    digest,
    fingerprint,
    read,
    stable,
    verify_files,
    write,
)

ORIGIN = datetime(2001, 2, 3, tzinfo=UTC)
SECOND = 10**9


def synthetic():
    spec = plan()
    sources = {
        "revision": "a" * 40,
        "runtime": "b" * 64,
        "format": FORMAT,
        "pins": PINS,
        "edge": sup.EDGE,
        "design": DESIGN,
        "addendum": ADDENDUM,
    }
    booking = {
        "stage": sup.STAGE,
        "sources": fingerprint(sources),
        "root": str(ROOT),
        "revision": sources["revision"],
        "spec": fingerprint(spec),
        "scope": "owned_relay_headless_cpu_only",
        "idle_monitor": True,
        "single_use": True,
        "synthetic_receipt": "c" * 64,
        "preflight_receipt": "d" * 64,
        "discussion": "e" * 64,
        "proposal": 9000000001,
        "approval": 9000000002,
        "confirmation": 9000000003,
        "open": ORIGIN.isoformat(),
        "stop": (ORIGIN + timedelta(hours=1)).isoformat(),
    }
    names = [p + a for p, _, _, a, _ in sessions(spec)]
    manifest = {
        "booking": booking,
        "start": ORIGIN.isoformat(),
        "names": names,
        "planned": [asdict(r) for r in population(spec)],
        "sources": sources,
    }
    ticket = {
        "name": names[0],
        "index": 0,
        "parent": 100,
        "manifest": fingerprint(manifest),
        "prior": fingerprint(manifest),
        "stage": sup.STAGE,
        "edge": sup.EDGE,
        "revision": sources["revision"],
        "runtime": sources["runtime"],
        "scope": booking["scope"],
        "booking": fingerprint(booking),
        "stop": (ORIGIN + timedelta(seconds=90)).isoformat(),
    }
    return manifest, ticket


@pytest.mark.parametrize(
    "field,value",
    [
        ("stage", "preflight"),
        ("edge", "changed"),
        ("name", "P02C"),
        ("index", 1),
        ("index", -1),
        ("index", False),
        ("parent", 103),
        ("manifest", "0" * 64),
        ("prior", "0" * 64),
        ("revision", "1" * 40),
        ("runtime", "1" * 64),
        ("scope", "elsewhere"),
        ("booking", "2" * 64),
        ("stop", ORIGIN.isoformat()),
    ],
)
def test_child_rejects_rehashed_wrong_ticket(field, value):
    manifest, ticket = synthetic()
    args = (100, manifest["sources"]["runtime"], ORIGIN, fingerprint(manifest))
    name = manifest["names"][0]
    identity(name, fingerprint(ticket), manifest, ticket, *args)
    changed = {**ticket, field: value}
    with pytest.raises(ValueError):
        identity(name, fingerprint(changed), manifest, changed, *args)
    with pytest.raises(ValueError):
        identity(name, fingerprint(changed), manifest, ticket, *args)


@pytest.mark.parametrize(
    "field,value",
    [
        ("approval", 8117706011),
        ("confirmation", 9000000002),
        ("idle_monitor", False),
        ("single_use", 1),
        ("spec", "0" * 64),
        ("scope", "desktop"),
        ("root", "other"),
        ("preflight_receipt", None),
        ("synthetic_receipt", "x" * 64),
        ("discussion", "missing"),
        ("open", "2001-02-03T00:00:00"),
        ("stop", (ORIGIN + timedelta(seconds=sup.RESERVE - 1)).isoformat()),
    ],
)
def test_formal_gate_cannot_reuse_design_review(field, value, monkeypatch):
    manifest, _ = synthetic()
    b = manifest["booking"]
    monkeypatch.setattr(sup, "clock", lambda: ORIGIN)
    assert sup.authorized(b, fingerprint(b), sup.STAGE, manifest["sources"]) > ORIGIN
    changed = {**b, field: value}
    with pytest.raises((ValueError, TypeError)):
        sup.authorized(changed, fingerprint(changed), sup.STAGE, manifest["sources"])
    monkeypatch.setattr(sup, "clock", lambda: ORIGIN + timedelta(minutes=39))
    with pytest.raises(ValueError):
        sup.authorized(b, fingerprint(b), sup.STAGE, manifest["sources"])


@pytest.mark.parametrize(
    "field,value",
    [
        ("pid", 100),
        ("pid", False),
        ("parent", 101),
        ("runtime", "c" * 64),
        ("created_ticks", 53422),
        ("ticket", "0" * 64),
        ("name", "P01C"),
    ],
)
def test_parent_binds_pid_creation_and_runtime(field, value):
    _, t = synthetic()
    receipt = {"pid": 101, "created_ticks": 53421}
    anchor = {
        **receipt,
        "parent": 100,
        "name": t["name"],
        "runtime": t["runtime"],
        "ticket": fingerprint(t),
    }
    assert anchor_matches(anchor, t, receipt, 100)
    assert not anchor_matches({**anchor, field: value}, t, receipt, 100)
    assert not anchor_matches(anchor, t, receipt, 102)


def point(t, active=2, total=4, user=10):
    return {
        "before": t,
        "after": t + 1,
        "active": active,
        "total": total,
        "user": user,
        "kernel": 0,
        "terminated": 0,
        "faults": 1,
    }


def receipt_fixture():
    a = 33 * SECOND
    end = a + 10 * SECOND
    final = point(end + 80, 0, user=90)
    return {
        "status": 0,
        "member": True,
        "closed": True,
        "forced_exit": False,
        "limits": 0x2000,
        "created": 31 * SECOND,
        "suspended": 31 * SECOND + 1,
        "assigned": 31 * SECOND + 2,
        "initial": point(31 * SECOND + 3, 1, 1, 0),
        "resumed": 31 * SECOND + 5,
        "t0": a,
        "samples": [point(a), point(end, user=80)],
        "exited": end + 50,
        "checked": end + 90,
        "drain": [point(end + 51, 2, user=85), point(end + 60, 1, user=88), final],
        "final": deepcopy(final),
    }


@pytest.mark.parametrize("where", ["sample", "drain", "late_drain"])
def test_active_count_can_increase_only_with_enough_new_members(where):
    r = receipt_fixture()
    points = [r["samples"][1], *r["drain"]]
    start = {"sample": 0, "drain": 1, "late_drain": 2}[where]
    points[start]["active"] = 3
    with pytest.raises(ValueError, match="Job accounting regressed"):
        drained(r)
    for point_record in points[start:]:
        point_record["total"] = 5
    r["final"] = deepcopy(points[-1])
    drained(r)


@pytest.mark.parametrize(
    "change",
    [
        "no_probe",
        "late",
        "unclosed",
        "killed",
        "zero_then_more",
        "active",
        "reversed",
        "regression",
        "negative",
        "wrong_final",
        "limits",
        "status",
        "unassigned",
        "termination",
    ],
)
def test_natural_drain_requires_complete_accounting(change):
    r = receipt_fixture()
    drained(r)
    if change == "no_probe":
        r["drain"].clear()
    elif change == "late":
        r["checked"] = r["final"]["before"]
    elif change == "unclosed":
        r["closed"] = False
    elif change == "killed":
        r["forced_exit"] = True
    elif change == "zero_then_more":
        r["drain"][0]["active"] = 0
    elif change == "active":
        r["drain"][-1]["active"] = r["final"]["active"] = 1
    elif change == "reversed":
        r["drain"][0]["before"] = r["exited"] - 1
    elif change == "regression":
        r["drain"][1]["user"] = 7
    elif change == "negative":
        r["samples"][0]["active"] = -1
    elif change == "wrong_final":
        r["final"]["user"] += 1
    elif change == "limits":
        r["limits"] |= 0x0800
    elif change == "status":
        r["status"] = 124
    elif change == "unassigned":
        r["member"] = False
    else:
        r["drain"][0]["terminated"] = 1
    with pytest.raises(ValueError):
        drained(r)


def test_job_waits_for_measured_zero_without_system_handles(monkeypatch):
    import openskydive.check_forward.job as win

    job = Job.__new__(Job)
    history = []
    states = iter([point(1), point(3, 1), point(5, 0)])
    job.account = lambda: next(states)
    monkeypatch.setattr(win, "sleep", lambda secs: None)
    monkeypatch.setattr(win, "now", lambda: 6)
    assert job.drain(7, history) == history[-1]
    assert [s["active"] for s in history] == [2, 1, 0]
    job.account = lambda: point(8, 1)
    with pytest.raises(ValueError):
        job.drain(6, history)
    assert history[-1]["active"] == 1


def samples():
    raw = [[i * SECOND, 15.0, 1000.0, 20480.0, 60.0, 80.0] for i in range(61)]
    checks = [
        {
            "phase": "cold",
            "index": i,
            "at": i * SECOND,
            "cursor": i + 1,
            "cpu": [SECOND, 65, 100],
        }
        for i in range(1, 31)
    ]
    for i in range(24):
        for kind in ("launch", "exit"):
            stamp = 30 * SECOND + (len(checks) - 29) * (SECOND // 2)
            checks.append(
                {
                    "phase": kind,
                    "index": i,
                    "at": stamp,
                    "cursor": stamp // SECOND + 1,
                    "cpu": None,
                }
            )
    checks.append(
        {
            "phase": "finish",
            "index": 0,
            "at": 55 * SECOND,
            "cursor": 56,
            "cpu": [25 * SECOND, 60, 100],
        }
    )
    return (
        raw,
        checks,
        {
            "complete": True,
            "chain": list(range(25)),
            "monitor_origin": 0,
            "intents": [p + a for p, _, _, a, _ in sessions(plan())],
        },
    )


@pytest.mark.parametrize(
    "change",
    [
        "gpu",
        "low_memory",
        "cpu",
        "too_hot",
        "missing_launch",
        "missing_exit",
        "cursor",
        "gap",
        "out_of_order",
        "duplicate",
        "nonfinite",
        "wrong_duration",
        "changed_key",
    ],
)
def test_recount_first_cold_screen_and_whole_series(change):
    raw, checks, exit_record = samples()
    proof = resource_checks(raw, checks, exit_record)
    assert len(proof["bounds"]) == 24 and proof["cold_checks"] == 30
    if change == "gpu":
        raw[4][1] = 16.0
    elif change == "low_memory":
        raw[30][3] = 20479.0
    elif change == "cpu":
        checks[15]["cpu"][1] = 64
    elif change == "too_hot":
        raw[36][4] = 85.0
    elif change == "missing_launch":
        del checks[30]
    elif change == "missing_exit":
        del checks[-2]
    elif change == "cursor":
        checks[32]["cursor"] -= 1
    elif change == "gap":
        del raw[31:36]
    elif change == "out_of_order":
        checks[31]["index"] = 2
    elif change == "duplicate":
        checks.insert(29, checks[29])
    elif change == "nonfinite":
        raw[39][2] = float("nan")
    elif change == "wrong_duration":
        checks[-1]["cpu"][0] = SECOND
    else:
        checks[-1]["extra"] = 0
    with pytest.raises(ValueError):
        resource_checks(raw, checks, exit_record)


def test_interrupted_series_preserves_only_the_sealed_prefix():
    raw, checks, _ = samples()
    exit_record = {
        "complete": False,
        "chain": [0, 1],
        "monitor_origin": 5,
        "intents": ["one"],
        "attempts": {"one": {}},
    }
    prefix = resource_checks(raw, checks[:33], exit_record)
    assert prefix["bounds"] == [(30_500_000_005, 31_000_000_005)]
    assert prefix["active_cpu_pct"] is None
    assert resource_checks(raw, checks[:31], exit_record)["bounds"] == []
    exit_record.update(chain=[0], intents=[], attempts={})
    assert not resource_checks(raw, checks[:20], exit_record)["bounds"]


@pytest.mark.parametrize(
    "change",
    [
        {"intents": ["P01C"]},
        {"intents": ["P01F", "P01C"]},
        {"attempts": {"P01C": {}}},
        {"complete": True},
        {"complete": 0},
        {"chain": ["a" * 64, "a" * 64]},
        {"chain": ["a" * 64, "b" * 64, "c" * 64]},
        {"chain": ["bad"]},
        {"chain": []},
    ],
)
def test_intent_is_independent_of_the_surviving_directories(change):
    names = [p + a for p, _, _, a, _ in sessions(plan())]
    record = {
        "chain": ["a" * 64],
        "intents": ["P01F"],
        "attempts": {},
        "complete": False,
    }
    assert launch_prefix(record, names) == 1
    with pytest.raises(ValueError):
        launch_prefix({**record, **change}, names)


def test_monitor_cannot_skip_an_intended_child():
    raw, checks, _ = samples()
    exit_record = {
        "complete": False,
        "chain": [0],
        "monitor_origin": 5,
        "intents": ["P01F"],
    }
    for n in (20, 30):
        with pytest.raises(ValueError):
            resource_checks(raw, checks[:n], exit_record)
    assert resource_checks(raw, checks[:31], exit_record)["bounds"] == []


@pytest.mark.parametrize(
    "damage,count",
    [
        ("truncated_check", 2),
        ("duplicate_key", 2),
        ("malformed_exit", 2),
        ("late_launch", 2),
        ("missing_finish", 24),
        ("missing_exit", 23),
        ("bad_board", 2),
        ("truncated_board", 2),
        ("bad_cold", 0),
        ("first_exit", 0),
        ("ambiguous_time", 0),
    ],
)
def test_damaged_monitor_never_skips_a_gap_or_establishes_completion(
    tmp_path, damage, count
):
    raw, checks, record = samples()
    board = [stable(r) + b"\n" for r in raw]
    ledger = [stable(c) + b"\n" for c in checks]
    if damage == "truncated_check":
        ledger = ledger[:34] + [ledger[34].rstrip(b"\n")]
    elif damage == "duplicate_key":
        ledger[34] = b'{"phase":"launch",' + ledger[34][1:]
    elif damage == "malformed_exit":
        ledger[35] = b"null\n"
    elif damage == "late_launch":
        ledger[34] = stable({**checks[34], "at": 90 * SECOND}) + b"\n"
    elif damage == "missing_finish":
        ledger.pop()
    elif damage == "missing_exit":
        ledger.pop(-2)
    elif damage == "bad_board":
        board[34] = b"[]\n"
    elif damage == "truncated_board":
        board = board[:34] + [b"[34"]
    elif damage == "bad_cold":
        ledger[5] = b"{}\n"
    elif damage == "first_exit":
        del ledger[31]
    else:
        board[39] = board[38]
    for name, rows in (("board", board), ("checks", ledger)):
        (tmp_path / (name + ".jsonl")).write_bytes(b"".join(rows))
    if not count:
        with pytest.raises(ValueError):
            monitor_evidence(tmp_path, record)
        return
    prefix = monitor_evidence(tmp_path, record)
    assert prefix["prefix_only"] is True and prefix["active_cpu_pct"] is None
    assert prefix["bounds"] == resource_checks(raw, checks, record)["bounds"][:count]
    assert (tmp_path / "checks.jsonl").read_bytes() == b"".join(ledger)
    assert (tmp_path / "board.jsonl").read_bytes() == b"".join(board)


def sealed(root):
    """One deliberately minimal process ledger; it contains no policy, frames or scores."""
    manifest, ticket = synthetic()
    name = ticket["name"]
    folder = root / name
    folder.mkdir()
    write(root / "manifest.json", manifest)
    raw, checks, _ = samples()
    checks = checks[:32]
    checks[-1].update(at=45 * SECOND, cursor=46)
    for identifier, items in (("board", raw[:46]), ("checks", checks)):
        with (root / (identifier + ".jsonl")).open("xb") as stream:
            for item in items:
                stream.write(stable(item) + b"\n")
    write(folder / "ticket.json", ticket)
    (folder / "console.log").touch()
    (folder / "raw").mkdir()
    t = 31 * SECOND
    key = {
        "pid": 101,
        "parent": 100,
        "runtime": ticket["runtime"],
        "ticket": fingerprint(ticket),
        "created_ticks": 431256,
    }
    write(folder / "started.json", {**key, "at": t + 10})
    write(folder / "clock.json", {**key, "name": name, "t0": 33 * SECOND})
    data = {
        "name": name,
        "format": FORMAT,
        "protocol": DESIGN,
        "addendum": ADDENDUM,
        "edge": sup.EDGE,
        "ticket": key["ticket"],
        "session": list(next(sessions(plan()))),
        "ready": True,
        "complete": True,
        "t0": 33 * SECOND,
        "models": {"fixture": True},
        "journal": {
            "run": name,
            "origin_bounds": [t + 11, t + 13],
            "origin_ns": t + 12,
            "decoding": [],
            "bindings": [],
        },
        "settings": {
            "torch_threads": 1,
            "opencv_threads": 32,
            "cuda_initialized": False,
        },
        "stages": [
            [p, t + 14 + i + (12 * SECOND if i >= 5 else 0)]
            for i, p in enumerate(PHASES)
        ],
        "events": [{"at": t + 20}, {"at": 43 * SECOND}],
    }
    write(folder / "events.json", data)
    write(
        folder / "evidence.json",
        {
            "captures": [],
            "draws": [],
            "inventory": {},
            "models": {k: [] for k in ("reader", "effect", "delta", "gate", "receipt")},
        },
    )
    self_seal = write(
        folder / "sealed.json",
        {
            "ticket": key["ticket"],
            "at": 43 * SECOND + 25,
            "complete": True,
            "cuda_initialized": False,
            "files": {
                k: digest(folder / k)
                for k in ("clock.json", "events.json", "evidence.json")
            },
        },
    )
    receipt = {
        **receipt_fixture(),
        "ticket": key["ticket"],
        "index": 0,
        "name": name,
        "sealed": self_seal,
        "start": (ORIGIN + timedelta(seconds=45)).isoformat(),
        "end": (ORIGIN + timedelta(seconds=60)).isoformat(),
        "stop": ticket["stop"],
        "pid": key["pid"],
        "created_ticks": key["created_ticks"],
        "files": {p.name: digest(p) for p in folder.iterdir() if p.is_file()},
    }
    write(folder / "receipt.json", receipt)
    write(
        root / "exit.json",
        {
            "complete": False,
            "failure": "fixture",
            "chain": [fingerprint(manifest), fingerprint(receipt)],
            "monitor_origin": 0,
            "end": (ORIGIN + timedelta(seconds=61)).isoformat(),
            "supervisor": 100,
            "files": {p.name: digest(p) for p in root.iterdir() if p.is_file()},
            "intents": [name],
            "attempts": sup.attempt_files(root, manifest["names"]),
        },
    )
    return manifest, ticket


@pytest.mark.parametrize("damage", ["bad_monitor", "lost_directory", "unsealed_intent"])
def test_only_a_pinned_uninterrupted_monitor_supports_absence(tmp_path, damage):
    manifest, ticket = sealed(tmp_path)
    r = read(tmp_path / "exit.json")
    if damage == "bad_monitor":
        with (tmp_path / "checks.jsonl").open("ab") as stream:
            stream.write(b"!\n")
        r["files"]["checks.jsonl"] = digest(tmp_path / "checks.jsonl")
    else:
        name = manifest["names"][1]
        r["intents"].append(name)
        with (tmp_path / "checks.jsonl").open("ab") as stream:
            stream.write(
                stable(
                    {
                        "phase": "launch",
                        "index": 1,
                        "at": 45 * SECOND + 1,
                        "cursor": 46,
                        "cpu": None,
                    }
                )
                + b"\n"
            )
        r["files"]["checks.jsonl"] = digest(tmp_path / "checks.jsonl")
        if damage == "lost_directory":
            r["attempts"][name] = {}
    (tmp_path / "exit.json").unlink()
    write(tmp_path / "exit.json", r)
    s = Series(tmp_path, plan(), ticket["booking"], manifest["sources"])
    s.integrity()
    assert s.count == 1 and not s.complete
    if damage == "bad_monitor":
        assert not s.absence_proven and s.present == 1
    else:
        assert s.absence_proven and s.present == 2 and s.partial == {name: False}
    with pytest.raises(ValueError, match="sealed launch"):
        s.session(1)


@pytest.mark.parametrize(
    "change",
    ["root", "anchor", "ticket", "prior", "receipt", "tail", "extra", "parent"],
)
def test_changed_session_or_chain_denied(tmp_path, change):
    manifest, t = sealed(tmp_path)
    folder = tmp_path / t["name"]
    args = (tmp_path, plan(), fingerprint(manifest["booking"]), manifest["sources"])
    initial = Series(*args)
    initial.integrity()
    assert initial.count == initial.present == 1 and initial.complete is False
    # A fabricated model bundle cannot pass the real collection contract.
    with pytest.raises(ValueError, match="session conditions"):
        initial.session(0)
    with pytest.raises(ValueError, match="sealed launch"):
        initial.session(1)
    if change in {"prior", "parent"}:
        path = tmp_path / "exit.json"
        exit_record = read(path)
        if change == "parent":
            exit_record["supervisor"] += 10
        else:
            exit_record["chain"][1] = "0" * 64
        path.unlink()
        write(path, exit_record)
    elif change == "tail":
        (tmp_path / manifest["names"][2]).mkdir()
    elif change == "extra":
        (folder / "unexpected").touch()
    else:
        path = {
            "root": tmp_path / "manifest.json",
            "anchor": folder / "clock.json",
            "ticket": folder / "ticket.json",
            "receipt": folder / "receipt.json",
        }[change]
        with path.open("ab") as stream:
            stream.write(b" ")
    with pytest.raises(ValueError) as exc:
        changed = Series(*args)
        changed.integrity()
        changed.session(0)
    assert "session conditions" not in str(exc.value)


def test_inventory_immutable_and_referenced_blobs_only(tmp_path):
    store = Store(tmp_path)
    key = store.keep("grid", b"fixture")
    assert store.keep("grid", b"fixture") == key
    assert blob(tmp_path, "grid", key) == b"fixture"
    verify_files(tmp_path, store.inventory)
    with pytest.raises(ValueError):
        blob_path(tmp_path, "grid", "../other")
    with pytest.raises(ValueError):
        blob_path(tmp_path, "other", key)
    with blob_path(tmp_path, "grid", key).open("ab") as stream:
        stream.write(b"!")
    with pytest.raises(ValueError):
        verify_files(tmp_path, store.inventory)
    meta = {"fixture": True}
    file = tmp_path / "one.json"
    pin = write(file, meta)
    with pytest.raises(FileExistsError):
        write(file, meta)
    files(tmp_path, {file.name: pin}, [file.name])
    with pytest.raises(ValueError):
        files(tmp_path, {file.name: pin}, [file.name, "missing"])
