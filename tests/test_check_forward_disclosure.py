"""Artificial damaged ledgers and scratch archives. Never open a study output directory."""

import gzip
from copy import deepcopy
from dataclasses import asdict

import pytest

from openskydive.check_forward import ADDENDUM, DESIGN, FORMAT, MS
from openskydive.check_forward import release as pub
from openskydive.check_forward.audit import lost, summarize, unverified
from openskydive.check_forward.disclosure import (
    WINDOW,
    Clock,
    duration,
    integer,
    note,
    number,
    partial_page,
    sha,
    value_or_xy,
    vector,
)
from openskydive.check_forward.plan import PINS, anchored, plan, schedule, sessions
from openskydive.check_forward.projection import projected
from openskydive.check_forward.rebuild import T0, Rebuild, components, recover
from openskydive.check_forward.store import digest, fingerprint, read, stable, write

BASE = 3_456_789_123_456_789
SECRET = "private-fixture-never-release"


def first():
    spec = plan()
    return spec, next(sessions(spec))


def test_relative_clock_uses_an_exact_integer_translation():
    before = BASE - 123_456_789
    clock = Clock(BASE, before)
    rebuilt = object.__new__(Rebuild)
    rebuilt.offset = clock.offset
    assert clock.host(BASE) == 0
    assert clock.journal(0) == -123_456_789
    assert clock.journal(1.000001) == -122_456_788
    assert clock.relative(123_456_790) == 1
    assert rebuilt.ms(-122_456_788) == 1.000001
    assert rebuilt.ms(1) == 123.45679
    assert clock.host(None) is clock.journal(None) is rebuilt.ms(None) is None
    assert duration(-WINDOW) == -WINDOW and duration(WINDOW) == WINDOW
    assert integer(2**53 - 1) == 2**53 - 1
    for callback, arg in (
        (clock.journal, 0.0000001),
        (clock.host, 1.0),
        (clock.host, True),
        (clock.host, 0),
        (clock.relative, False),
        (clock.relative, BASE),
        (rebuilt.ms, clock.offset - 1),
        (duration, WINDOW + 1),
        (duration, -WINDOW - 1),
        (duration, True),
        (integer, 2**53),
        (integer, -(2**53)),
    ):
        with pytest.raises(ValueError):
            callback(arg)


@pytest.mark.parametrize(
    "rejected",
    [
        {"pId": 7},
        {"thread_id": 1},
        {"tId": 2},
        {"Mask": 0},
        {"raw": {"affinity": [1]}},
        {"data": [{"Origin_NS": 0}]},
        {"TiCket": {}},
        {"traceback": []},
        {"command_line": []},
        {"runtime": "fixture"},
        {"token": None},
        {0: False},
        "file:local",
        "https:site",
        "A:\\fixture",
        "dir/file",
        "A\x00B",
        "<tag>",
        "a>b",
        "A&B",
        "a\nb",
        "x" * 91,
        "-".join("0" * width for width in (8, 4, 4, 4, 12)),
        "Bearer example",
        "github_pat_fixture",
        "--user-data-dir",
        2**53,
        float("nan"),
        float("inf"),
        b"image",
    ],
)
def test_private_keys_and_nonportable_values_are_vetoed(rejected):
    with pytest.raises(ValueError):
        pub.privacy({"safe": [rejected]})


def test_positive_field_selection_precedes_the_veto():
    pub.privacy(
        {">": ">", "labels": ["A", "项目进度09完成", "application:2"], "at": -345}
    )
    assert value_or_xy([0, 575]) == [0, 575]
    assert note("项目进度09完成") == "项目进度09完成"
    digest_text = "a" * 64
    assert sha(digest_text) == digest_text
    for fn, value in (
        (value_or_xy, [-1, 0]),
        (value_or_xy, [960, 0]),
        (value_or_xy, [0, 576]),
        (note, SECRET),
        (note, "项目进度10完成"),
        (note, "项目进度07完成 "),
        (sha, "A" * 64),
        (sha, digest_text[:-1]),
        (sha, "0" * 65),
        (number, True),
        (number, float("inf")),
        (number, 1_000_001),
        (lambda v: vector(v, 3), [0, 1]),
    ):
        with pytest.raises(ValueError):
            fn(value)


def damaged(anchored_times):
    """An interrupted D and R, with an incorrect write, a wrong visit and a repeat visit."""
    spec, session = first()
    agenda, _ = schedule(spec, session)
    events, page, actions, commands, calls = [], [], [], [], []
    setup, d, r = tuple(anchored(agenda, BASE))[:3]
    deliveries = [{"serial": 0, "item": asdict(setup), "inserted": BASE + 1}]
    for i, item in enumerate((d, r)):
        t = item.due + 1
        deliveries.append({"serial": i + 1, "item": asdict(item), "inserted": t})
        version = 4 + i
        for stage in ("received", "registered", "acquire"):
            events.append(
                {"kind": stage, "id": len(events), "request": i, "version": version}
            )
        commands.append({"version": version})
        calls.append({"id": i, "request": i})
        for j in range(i + 1):
            k = len(actions)
            actions.append({"version": version})
            start = t + (j + 1) * MS
            page.append(
                {
                    "kind": "input",
                    "slot": 0,
                    "action": k,
                    "id": len(page),
                    "at": start,
                    "start": start + 1,
                    "end": start + 2,
                    "input": "click" if i else "Enter",
                    "value": [64, 96] if i else None,
                    "error": SECRET,
                    "state": {"private": SECRET},
                }
            )
            page.append(
                {
                    "kind": "increment",
                    "slot": 0,
                    "action": k,
                    "id": len(page),
                    "at": start + 5,
                    "before": start + 4,
                    "index": j,
                    "effect": "opens" if i else "saves",
                    "value": ("C" if j else "L") if i else ["I", "项目进度00完成"],
                    "traceback": SECRET,
                }
            )
    return {
        "ready": True,
        "t0": BASE if anchored_times else None,
        "deliveries": deliveries,
        "events": events,
        "journal": {"actions": actions, "commands": commands},
        "page": page,
        "calls": calls,
        "trace": SECRET,
    }


def partial(folder, anchored_times=True):
    spec, session = first()
    raw = damaged(anchored_times)
    rows = lost(schedule(spec, session)[1], "page", folder, raw)
    summary = {
        "name": session[0] + session[3],
        "stage": "page",
        "supervision": False,
        "verified": False,
        "t0": raw["t0"],
        "rows": rows,
        "failure": SECRET,
    }
    return projected(spec, session, summary)


@pytest.mark.parametrize("anchored_times", [False, True])
def test_partial_facts_keep_identity_but_never_credit(tmp_path, anchored_times):
    public = partial(tmp_path, anchored_times)
    pub.privacy(public)
    assert SECRET.encode() not in stable(public) and str(BASE).encode() not in stable(
        public
    )
    assert "events" not in public and "frames" not in public and "cost" not in public
    assert len(public["rows"]) == 20
    d, r = public["rows"][:2]
    assert d["harm"] == {"application:0": ["wrong_write"]}
    assert r["harm"] == {
        "application:1": ["wrong_visit"],
        "application:2": ["extra_visit"],
    }
    assert all(x["status"] == "unknown" for x in (d, r))
    assert all(x["status"] == "not_arrived" for x in public["rows"][2:])
    assert not any(
        x["Y"] or x["T_a"] or x["T_d"] or x["side_effects_known"]
        for x in public["rows"]
    )
    assert d["actions"] is r["eligible"] is None
    assert d["seen"]["inputs"] == [0] and r["seen"]["increments"] == [3, 5]
    item = d["seen"]["page"][0]
    if anchored_times:
        assert d["times"] == {"arrival": 160 * MS + 1, "d": 160 * MS}
        assert item["start"] == 161 * MS + 2
    else:
        assert not d["times"] and not {"at", "start", "end"} & item.keys()
    result = recover(*first(), public)
    assert result["verified"] is result["supervision"] is False
    assert result["t0"] == T0
    assert stable(projected(*first(), result)) == stable(public)


@pytest.mark.parametrize(
    "path,value",
    [
        (("rows", 0, "harm"), {}),
        (("rows", 1, "harm"), {"application:1": ["wrong_visit"]}),
        (("rows", 0, "status"), "not_launched"),
        (("rows", 0, "status"), "correct"),
        (("rows", 0, "seen", "inputs"), []),
        (("rows", 0, "seen", "commands"), [0, 0]),
        (("rows", 0, "seen", "page", 0, "slot"), 1),
        (("rows", 0, "seen", "page", 1, "action"), 1),
        (("rows", 0, "seen", "page", 0, "input"), "click"),
        (("rows", 0, "seen", "page", 0, "pid"), 7),
        (("rows", 0, "seen", "page", 0, "end"), 0),
        (("rows", 1, "seen", "page", 1, "before"), WINDOW),
        (("rows", 1, "seen", "calls"), [0]),
        (("rows", 0, "seen", "received"), []),
        (("rows", 0, "seen", "stages"), ["received", "acquire"]),
        (("rows", 0, "version"), None),
        (("rows", 0, "version"), 5),
        (("rows", 0, "version"), 4.0),
        (("rows", 0, "T_d"), 1),
        (("rows", 0, "side_effects_known"), True),
        (("rows", 0, "times", "arrival"), 0),
        (("rows", 0, "times", "d"), 160),
        (("rows", 0, "actions"), []),
        (("rows", 2, "status"), "initialization_failed"),
        (("rows", 15, "status"), "unknown"),
        (("rows", 0, "expected_text"), SECRET),
        (("supervision",), True),
        (("stage",), "verified"),
        (("stage",), SECRET),
    ],
)
def test_partial_change_fails_closed(tmp_path, path, value):
    record = partial(tmp_path)
    target = record
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    with pytest.raises(ValueError):
        recover(*first(), record)


def test_partial_page_does_not_open_other_fields():
    record = damaged(True)["page"][0]
    assert set(partial_page(record, None)) == {
        "kind",
        "input",
        "value",
        "action",
        "slot",
        "id",
    }
    for invalid in (
        {"value": SECRET},
        {"kind": "draw"},
        {"slot": -1},
        {"action": None},
    ):
        with pytest.raises(ValueError):
            partial_page({**record, **invalid}, None)


def surviving(folder, raw):
    """A damaged stream must still support a public round trip for the remaining claims."""
    spec, session = first()
    data = {
        "format": FORMAT,
        "protocol": DESIGN,
        "addendum": ADDENDUM,
        "session": list(session),
        "name": "P01F",
        **raw,
    }
    original = write(folder / "events.json", data)
    summary = unverified(
        folder,
        "P01F",
        schedule(spec, session)[1],
        "page",
        None,
        SECRET,
        absent_proven=False,
    )
    published = projected(spec, session, summary)
    pub.privacy(published)
    assert SECRET.encode() not in stable(published)
    assert digest(folder / "events.json") == original
    assert not any(row["Y"] or row["side_effects_known"] for row in published["rows"])
    assert stable(
        projected(spec, session, recover(spec, session, published))
    ) == stable(published)
    return published["rows"]


@pytest.mark.parametrize(
    "field", ["deliveries", "calls", "page", "events", "actions", "commands"]
)
@pytest.mark.parametrize(
    "malformed", [None, 5, [SECRET], {}, {"kind": [], "id": [], "request": []}]
)
def test_one_unusable_record_does_not_erase_another_stream(tmp_path, field, malformed):
    raw = damaged(True)
    parent = raw["journal"] if field in raw["journal"] else raw
    parent[field].append(malformed)
    d, r, *tail = surviving(tmp_path.resolve(), raw)
    assert d["seen"]["inputs"] == [0] and r["seen"]["inputs"] == [2, 4]
    assert d["harm"] == {"application:0": ["wrong_write"]}
    assert r["harm"] == {
        "application:1": ["wrong_visit"],
        "application:2": ["extra_visit"],
    }
    if field == "deliveries":
        assert {row["status"] for row in tail} == {"unknown"}


@pytest.mark.parametrize(
    "changes",
    [
        {"before": None},
        {"at": True},
        {"before": SECRET},
        {"at": BASE - WINDOW - 1},
        {"at": BASE + WINDOW + 1},
        {"before": BASE + WINDOW},
    ],
)
def test_bad_clock_removes_only_the_local_interval(tmp_path, changes):
    raw = damaged(True)
    raw["page"][1].update(changes)
    d, r = surviving(tmp_path.resolve(), raw)[:2]
    assert d["harm"] == {"application:0": ["wrong_write"]}
    assert not {"at", "before"} & d["seen"]["page"][1].keys()
    assert d["seen"]["page"][0]["start"] == 161 * MS + 2
    assert r["seen"]["page"][1]["before"] == 561 * MS + 5


@pytest.mark.parametrize(
    "changes",
    [
        {"value": [SECRET, "项目进度00完成"]},
        {"effect": SECRET},
        {"index": True},
        {"action": False},
        {"slot": 1},
        {"value": None},
        {"id": -1},
        {"kind": []},
    ],
)
def test_bad_increment_does_not_remove_a_safe_input_or_other_visit(tmp_path, changes):
    raw = damaged(True)
    raw["page"][1].update(changes)
    d, r = surviving(tmp_path.resolve(), raw)[:2]
    assert not d["harm"] and not d["seen"]["increments"]
    assert d["seen"]["inputs"] == [0] and d["status"] == "unknown"
    assert r["seen"]["increments"] == [3, 5] and len(r["harm"]) == 2


def test_duplicate_page_identity_does_not_select_either_owner(tmp_path):
    raw = damaged(True)
    raw["page"][2]["id"] = 0
    raw["calls"][1]["id"] = 0
    raw["deliveries"].append(deepcopy(raw["deliveries"][1]))
    d, r = surviving(tmp_path.resolve(), raw)[:2]
    assert not d["seen"]["inputs"] and r["seen"]["inputs"] == [4]
    assert not d["seen"]["calls"] and not r["seen"]["calls"]
    assert not d["times"] and r["times"]["arrival"] == 560 * MS + 1
    assert d["harm"] and r["harm"]


@pytest.mark.parametrize(
    "gap",
    [
        "no_serial",
        "lost_setup",
        "lost_middle",
        "missing_request",
        "late_read",
        "later_slot",
        "future_command",
        "conflicting_serial",
        "duplicate_late_read",
        "wrong_version",
    ],
)
def test_absence_does_not_follow_from_an_inconsistent_arrival_prefix(tmp_path, gap):
    raw = damaged(True)
    if gap == "no_serial":
        del raw["deliveries"][1]["serial"]
    elif gap == "lost_setup":
        raw["deliveries"].pop(0)
    elif gap == "lost_middle":
        raw["deliveries"].pop(1)
    elif gap == "missing_request":
        raw["deliveries"].pop()
    elif gap == "late_read":
        raw["calls"].append({"id": 2, "request": 8})
    elif gap == "later_slot":
        raw["page"].append({"id": 7, "kind": "input", "slot": 1})
    elif gap == "future_command":
        raw["journal"]["commands"].append({"version": 8})
    elif gap == "conflicting_serial":
        raw["events"][0]["serial"] = 4
    elif gap == "duplicate_late_read":
        raw["calls"].append({"id": 1, "request": 5})
    else:
        raw["calls"][0]["version"] = 5
    d, r, *tail = surviving(tmp_path.resolve(), raw)
    assert {item["status"] for item in tail} == {"unknown"}
    assert d["harm"] and r["harm"]
    if gap == "wrong_version":
        assert d["seen"]["calls"] == []


def test_partial_intervals_require_all_endpoints_and_initialization_is_session_wide(
    tmp_path,
):
    raw = damaged(True)
    del raw["page"][0]["end"]
    del raw["page"][1]["before"]
    d = surviving(tmp_path.resolve(), raw)[0]
    assert all("at" not in event for event in d["seen"]["page"])
    assert d["harm"] and d["seen"]["inputs"]
    spec, session = first()
    rows = lost(schedule(spec, session)[1], "session", tmp_path, {"ready": False})
    assert {item["status"] for item in rows} == {"initialization_failed"}


@pytest.mark.parametrize("version", [True, None, 5, 4.0, -1, SECRET])
def test_wrong_registration_cannot_reassign_another_requests_page(tmp_path, version):
    raw = damaged(True)
    raw["events"][1]["version"] = version
    d, r = surviving(tmp_path.resolve(), raw)[:2]
    assert d["version"] is None and not d["seen"]["commands"] and not d["seen"]["page"]
    assert "registered" not in d["seen"]["stages"]
    assert r["version"] == 5 and r["seen"]["commands"] == [1]
    assert r["seen"]["increments"] == [3, 5]


@pytest.mark.parametrize(
    "changes",
    [
        {"name": "P01C"},
        {"format": SECRET},
        {"session": ["P01", 1, 0, "F", 1]},
        {"session": ["P01", 1, 0, "F", False]},
        {"protocol": "0" * 40},
        {"addendum": "f" * 40},
    ],
)
def test_partial_session_cannot_cross_the_assignment_boundary(tmp_path, changes):
    rows = surviving(tmp_path.resolve(), {**damaged(True), **changes})
    assert all(
        r["status"] == "unknown" and "seen" not in r and not r["harm"] for r in rows
    )


@pytest.mark.parametrize(
    "bad",
    [
        {"cpu_parts": [200, 200]},
        {"cpu_parts": [101, 199]},
        {"cpu_parts": [-100, 400]},
        {"lifetime_parts": [100, 500]},
        {"endpoints_ok": False},
        {"shutdown": 0},
        {"startup": 2},
        {"job_processes": 1},
        {"endpoint_errors": [[0, -1], [1, 2]]},
        {"endpoint_errors": [[0, 1], [5 * MS, 5 * MS + 1]]},
    ],
)
def test_public_cpu_claims_are_checked_without_querying_a_job(bad):
    record = {
        "cpu": 300,
        "lifetime_cpu": 600,
        "job_processes": 2,
        "cpu_parts": [200, 100],
        "lifetime_parts": [300, 300],
        "startup": MS,
        "shutdown": MS,
        "lifetime": 10002 * MS,
        "endpoint_errors": [[-5 * MS, 0], [2, 5 * MS]],
        "endpoints_ok": True,
    }
    assert components(record) == record
    with pytest.raises(ValueError):
        components({**record, **bad})


@pytest.fixture(scope="module")
def absent(tmp_path_factory):
    """No child, vectors, images, telemetry, real receipt, runtime probe or external path."""
    root = tmp_path_factory.mktemp("no-child").resolve()
    spec = plan()
    items, selected = {}, {}
    for session in sessions(spec):
        name = session[0] + session[3]
        item = items[name] = {
            "name": name,
            "stage": "series",
            "verified": False,
            "supervision": False,
            "failure": SECRET,
            "rows": lost(
                schedule(spec, session)[1], "series", root / name, absent_proven=True
            ),
        }
        selected[name] = projected(spec, session, item)
    report = summarize(spec, items)
    return items, {
        "format": pub.SCHEMA,
        "study": "force01",
        "protocol": DESIGN,
        "addendum": ADDENDUM,
        "revision": "a" * 40,
        "documents": PINS,
        "origin": "T0",
        "unit": "ns",
        "source": "owned_headless_relay_cpu",
        "model_bundle": spec["models"],
        "sessions": list(selected.values()),
        "report": report,
    }


def archive(folder, bundle, *, payload=None, **changes):
    raw = stable(bundle) + b"\n" if payload is None else payload
    encoded = pub.compressed(bundle) if payload is None else gzip.compress(raw, mtime=0)
    (folder / pub.FILE).write_bytes(encoded)
    return write(
        folder / "receipt.json",
        {
            "format": pub.SCHEMA,
            "revision": bundle["revision"],
            "length": len(raw),
            "content": pub.stable_hash(bundle),
            "gzip": digest(folder / pub.FILE),
            **changes,
        },
    )


def test_externally_pinned_absence_keeps_all_positions(tmp_path, absent):
    _, bundle = absent
    folder = tmp_path.resolve()
    pin = archive(folder, bundle)
    released = pub.inspect(folder, pin)
    assert stable(released) == stable(bundle)
    assert SECRET.encode() not in stable(released)
    assert pub.stable_hash(released) != fingerprint(released)
    assert pub.stable_hash(read(folder / "receipt.json")) == pin
    assert released["report"]["harm_pairs"]["neither"] == 240
    assert released["report"]["cells"]["T_a"]["neither"] == 240
    assert released["report"]["independent"]["requests"] == 480
    assert not released["report"]["eligible_for_review"]
    assert released["report"]["costs"] is None


@pytest.mark.parametrize(
    "damage",
    [
        "receipt",
        "external",
        "compressed",
        "extra",
        "short",
        "long",
        "oversize",
        "newline",
        "ambiguous",
        "document",
        "revision",
        "unit",
        "assignment",
        "reordered",
        "short_population",
        "known",
        "tail",
        "arm_total",
        "nomination",
        "unexpected",
        "gzip_hash",
        "content_hash",
    ],
)
def test_even_a_resealed_inconsistent_publication_is_rejected(tmp_path, absent, damage):
    folder = tmp_path.resolve()
    _, original = absent
    bundle = deepcopy(original)
    selected = bundle["sessions"]
    row = selected[0]["rows"][0]
    changes = {}
    if damage in {"short", "long"}:
        changes["length"] = len(stable(bundle)) + (0 if damage == "short" else 2)
    elif damage == "oversize":
        changes["length"] = pub.MAX_BYTES + 1
    elif damage == "newline":
        changes["payload"] = stable(bundle)
    elif damage == "ambiguous":
        changes["payload"] = b'{"unit":"ns",' + stable(bundle)[1:] + b"\n"
    elif damage == "document":
        bundle["documents"]["PLAN.json"] = "a" * 64
    elif damage == "revision":
        changes["revision"] = "b" * 40
    elif damage == "unit":
        bundle["unit"] = "ms"
    elif damage == "assignment":
        row["target"] = "A"
    elif damage == "reordered":
        selected.reverse()
    elif damage == "short_population":
        selected.pop()
    elif damage == "known":
        row["side_effects_known"] = False
    elif damage == "tail":
        for r in selected[1]["rows"]:
            r.update(status="missing_session", side_effects_known=False)
    elif damage == "arm_total":
        bundle["report"]["cells"]["Y"]["F"] += 1
    elif damage == "nomination":
        bundle["report"]["eligible_for_review"] = True
    elif damage == "unexpected":
        bundle["unexpected"] = "label"
    elif damage == "gzip_hash":
        changes["gzip"] = "a" * 64
    elif damage == "content_hash":
        # Deliberately use the hash without the single required newline.
        changes["content"] = fingerprint(bundle)
    pin = archive(folder, bundle, **changes)
    if damage == "receipt":
        with (folder / "receipt.json").open("ab") as stream:
            stream.write(b" ")
    elif damage == "external":
        pin = "1" * 64
    elif damage == "compressed":
        with (folder / pub.FILE).open("ab") as stream:
            stream.write(b"!")
    elif damage == "extra":
        (folder / "unspecified").touch()
    with pytest.raises(ValueError):
        pub.inspect(folder, pin)


def test_private_audit_binding_uses_only_the_temporary_fixture(
    tmp_path, monkeypatch, absent
):
    folder = tmp_path.resolve()
    root, audit = folder / "fixture", folder / "summary"
    root.mkdir()
    audit.mkdir()
    items, archive_data = absent
    sources = {"revision": archive_data["revision"], "format": FORMAT}
    monkeypatch.setattr(pub, "FOLDER", root)
    monkeypatch.setattr(pub, "AUDIT", audit)
    monkeypatch.setattr(pub, "source_lock", lambda: dict(sources))
    manifest = {"booking": {"fixture": True}, "sources": sources, "names": list(items)}
    files = {
        "manifest.json": write(root / "manifest.json", manifest),
        "board.jsonl": write(root / "board.jsonl", [0, 0.0, 1.0, 30000.0, 40.0, 60.0]),
    }
    (root / "checks.jsonl").touch()
    files["checks.jsonl"] = digest(root / "checks.jsonl")
    exit_pin = write(
        root / "exit.json",
        {
            "chain": [fingerprint(manifest)],
            "intents": [],
            "attempts": {},
            "complete": False,
            "failure": "fixture",
            "files": files,
            "monitor_origin": 0,
        },
    )
    start = write(
        audit / "started.json",
        {
            "booking": fingerprint(manifest["booking"]),
            "exit": exit_pin,
            "format": FORMAT,
            "spec": fingerprint(plan()),
            "documents": PINS,
            "revision": sources["revision"],
            "sources": fingerprint(sources),
        },
    )
    record = {
        "started": start,
        "monitor": {"bounds": [], "cold_checks": 0, "board_samples": 1},
        "positions": 480,
        "complete": False,
        "report": write(audit / "report.json", archive_data["report"]),
        "sessions": {k: write(audit / (k + ".json"), v) for k, v in items.items()},
    }
    pin = write(audit / "exit.json", record)
    assert stable(pub.assemble(pin, sources["revision"])) == stable(archive_data)
    with pytest.raises(ValueError):
        pub.assemble(pin, "b" * 40)
    with pytest.raises(ValueError):
        pub.audit_inputs(plan(), fingerprint(record))
    checks = root / "checks.jsonl"
    checks.write_bytes(b"{}\n")
    with pytest.raises(ValueError, match="metadata"):
        pub.assemble(pin, sources["revision"])
    checks.write_bytes(b"")
    (root / "P01F").mkdir()
    with pytest.raises(ValueError, match="absence"):
        pub.assemble(pin, sources["revision"])
    with (audit / "P01F.json").open("ab") as stream:
        stream.write(b" ")
    with pytest.raises(ValueError):
        pub.audit_inputs(plan(), pin)


def test_bound_private_session_cannot_change_between_walks(tmp_path):
    folder = tmp_path.resolve()
    raw = {"events.json": {"events": []}, "evidence.json": {"captures": []}}
    seal = {
        "name": folder.name,
        "files": {k: write(folder / k, v) for k, v in raw.items()},
    }
    file_hash = write(folder / "receipt.json", seal)
    identity = fingerprint(seal)
    summary = {"name": folder.name, "receipt": identity}
    assert pub.session_files(folder, summary, identity) == tuple(raw.values())
    with pytest.raises(ValueError):
        pub.session_files(folder, summary, file_hash)
    with (folder / "evidence.json").open("ab") as stream:
        stream.write(b" ")
    with pytest.raises(ValueError):
        pub.session_files(folder, summary, identity)
