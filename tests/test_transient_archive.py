"""Supervision and pixel controls for the local subscriber study (CPU only)."""

import json
from copy import deepcopy
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from zipfile import ZipFile

import cv2
import pytest

from openskydive.paired.evidence import digest, write
from openskydive.relay.desk import Scene, render
from openskydive.transient import channels as rgb
from openskydive.transient import consumption_archive as archive
from openskydive.transient import consumption_replay as replay
from openskydive.transient import pixels, proposal_order


def records():
    """Small private fixture, using real FILETIME units and independent file lists."""
    session = "a" * 32
    rt = "d" * 64
    device = "GPU-00000000-0000-0000-0000-000000000001"
    start = archive.stamp(archive.SLOT[0]) + timedelta(seconds=5)
    ticks = (start - datetime(1601, 1, 1, tzinfo=UTC)) // timedelta(
        microseconds=1
    ) * 10 + 10000
    files = {k: sha256(k.encode()).hexdigest() for k in archive.evidence_names()}
    parent = {"session": session, "supervisor_pid": 20}
    key = {"pid": 43, "created": ticks}
    worker = {**key, "session": session, "parent_pid": 20, "runtime": rt}
    return {
        "launch": {
            **parent,
            "runtime": rt,
            "device": device,
            "args": archive.ARGS,
            "preflight": {},
            "start": start.isoformat(),
        },
        "started": {
            **worker,
            "verified_utc": (start + timedelta(seconds=1)).isoformat(),
        },
        "child": {
            **worker,
            "device": device,
            "postflight": files["postflight.json"],
            "files": files.copy(),
        },
        "exit": {
            **parent,
            **key,
            "status": 0,
            "head": archive.COLLECTOR,
            "files": files,
            "end": (start + timedelta(seconds=170)).isoformat(),
        },
        "accepted": {
            **parent,
            **key,
            "accepted_utc": (start + timedelta(seconds=171)).isoformat(),
        },
    }


def emit(folder, data):
    for k in ("launch", "started", "child", "exit"):
        write(folder / (k + ".json"), data[k])
    hashes = {
        k: digest(folder / (k + ".json"))
        for k in ("launch", "started", "child", "exit")
    }
    write(folder / "accepted.json", {"receipts": hashes, **data["accepted"]})


def test_public_receipt_has_no_private_values_or_process_keys(tmp_path):
    data = records()
    emit(tmp_path, data)
    summary = archive.public_receipt(tmp_path)
    assert summary["local_direct_process_verified"] is True
    assert len(summary["exit"]["files"]) == 78
    raw = json.dumps(summary)
    for s in (
        "pid",
        "created",
        "device",
        "session",
        "runtime",
        "GPU-",
        data["launch"]["session"],
        data["launch"]["runtime"],
    ):
        assert s not in raw
    (tmp_path / "launch.json").write_bytes(
        (tmp_path / "launch.json").read_bytes() + b"\n"
    )
    with pytest.raises(ValueError):
        archive.public_receipt(tmp_path)


@pytest.mark.parametrize(
    "section,field,bad",
    [
        ("launch", "supervisor_pid", True),
        ("launch", "runtime", "9" * 64),
        ("launch", "device", "GPU-00000000-0000-0000-0000-000000000002"),
        ("started", "parent_pid", 1),
        ("started", "session", "e" * 32),
        ("started", "created", 1),
        ("started", "verified_utc", "2026-12-26T11:31:02+00:00"),
        ("child", "pid", 44),
        ("child", "runtime", "f" * 64),
        ("child", "session", "c" * 32),
        ("child", "device", "wrong"),
        ("child", "files", {}),
        ("child", "postflight", "0" * 64),
        ("exit", "pid", True),
        ("exit", "status", False),
        ("exit", "status", 8),
        ("exit", "files", {}),
        ("accepted", "session", "0" * 32),
        ("accepted", "pid", 43.0),
        ("accepted", "receipts", {}),
        ("accepted", "supervisor_pid", 43),
        ("accepted", "created", True),
    ],
)
def test_reject_crossed_private_evidence_even_with_updated_digests(
    tmp_path, section, field, bad
):
    data = records()
    data[section][field] = bad
    emit(tmp_path, data)
    with pytest.raises(ValueError):
        archive.public_receipt(tmp_path)


@pytest.mark.parametrize("record", ("launch", "started", "child", "exit", "accepted"))
def test_required_local_receipts(tmp_path, record):
    emit(tmp_path, records())
    (tmp_path / (record + ".json")).unlink()
    with pytest.raises(ValueError):
        archive.public_receipt(tmp_path)


@pytest.mark.parametrize(
    "wrong", ("miss", "weak", "unknown", "missing", "bool", "negative", "duplicate")
)
def test_per_channel_has_independent_bounds(wrong):
    n = rgb.N
    ok = [[[8 * n] * 3, [18 * n] * 3] for _ in range(2)]
    assert rgb.adjudicate(ok) == 0
    assert rgb.adjudicate([site[::-1] for site in ok]) == 1
    changed = deepcopy(ok)
    if wrong in ("miss", "weak", "unknown"):
        if wrong == "miss":
            changed[1][0][2] += 1
            changed[1][0][1] -= 1
        elif wrong == "weak":
            changed[0][1][0] -= 1
            changed[0][1][2] += 1
        else:
            changed[0].reverse()
        assert rgb.adjudicate(changed) is None
        sums = [[sum(plane) for plane in site] for site in changed]
        assert pixels.judge(sums) == (None if wrong == "unknown" else 0)
    else:
        if wrong == "missing":
            changed[1].pop()
        if wrong == "negative":
            changed[0][0][1] = -1
        if wrong == "bool":
            changed[1][1][2] = True
        if wrong == "duplicate":
            changed.append(changed[1])
        with pytest.raises(ValueError):
            rgb.adjudicate(changed)


def test_independent_planes_match_primary_and_fail_closed_on_altered_png(tmp_path):
    source, buttons, _ = render(Scene(7650, tick=1))
    centers = [list(buttons[k]) for k in "AB"]
    frame = source.copy()
    x, y = centers[0]
    frame[y - 10 : y + 10, x - 10 : x + 10, 0] ^= 255
    key = sha256(frame).hexdigest()
    (tmp_path / "images").mkdir()
    path = tmp_path / "images" / (key + ".png")
    assert cv2.imwrite(str(path), frame[:, :, ::-1])
    rows = [{"seed": 7650, "captures": [{"rgb": key}], "expected_centers": centers}]
    primary = pixels.check_images(rows, tmp_path)
    channels = rgb.read_channels(rows, tmp_path)
    assert channels["7650"][key][0][0][0] > 0
    assert channels["7650"][key][0][0][1:] == [0, 0]
    rgb.states(primary, channels)
    channels["7650"][key][0][0][1] += 1
    with pytest.raises(ValueError):
        rgb.states(primary, channels)
    with pytest.raises(ValueError):
        rgb.states(primary, {})
    assert cv2.imwrite(str(path), source[:, :, ::-1])
    with pytest.raises(ValueError):
        rgb.read_channels(rows, tmp_path)


def test_embedded_trace_escapes_html_and_checks_all_members(tmp_path):
    key = "b" * 64
    rows = [{"captures": [{"rgb": key}], "command": "</script><b>"}]
    (tmp_path / "images").mkdir()
    path = tmp_path / "images" / (key + ".png")
    path.write_bytes(b"fixture")
    index, n = replay.bundle("test", tmp_path, rows, {}, True)
    assert n == 1 and b"</script><b>" not in index.read_bytes()
    assert b"\\u003c/script>" in index.read_bytes()
    with ZipFile(tmp_path / "test.zip") as z:
        assert z.namelist() == ["index.html", "images/" + path.name]
    with pytest.raises(ValueError):
        replay.bundle("test", tmp_path, rows, {}, True)
    path.write_bytes(b"changed")
    with pytest.raises(ValueError):
        replay.bundle("test", tmp_path, rows, {}, False)


@pytest.fixture(scope="module")
def published():
    # Reconstruct the actual public trace. The controls below operate on copies.
    return archive.study()


def test_public_trace_accounting_including_all_failures(published):
    meta, rows, stats = published
    assert len(rows) == 72 and len(meta["warmup_trials"]) == 3
    assert len(stats["lifecycle"]) == 75
    assert set(archive.original_docs(meta, rows)) == archive.evidence_names()
    assert stats["formal"]["initial_reads"] == 72
    assert len(stats["groups"]) == 12
    for name, g in stats["groups"].items():
        assert g["windows"] == 48
        path = stats["diagnostic"]["groups"][name]
        assert sum(path["path"].values()) == 48
        role = name.split("-")[0]
        endpoint = {"C": "consumed", "O": "observed", "P": "published"}[role]
        assert path["path"].get("hit", 0) == g["strict"][endpoint]["n"]
        assert sum(g["strict"]["miss"].values()) + g["strict"][endpoint]["n"] == 48
        if role == "C":
            assert sum(path["wrong_origins"].values()) == g["in_window_wrong"]
            assert sum(path["wrong_pixels"].values()) == g["in_window_wrong"]
            assert (
                0
                <= path["hit_and_wrong"]
                <= min(g["windows_with_wrong"], path["path"].get("hit", 0))
            )
        else:
            assert "consumed" not in g["strict"] and "in_window_wrong" not in g
        assert stats["per_channel"]["groups"][name]["windows"] == 48
    for row in rows:
        life = stats["lifecycle"][row["run"]]
        assert life == archive.lifecycle(row)
        intervals = life["relative_to_stop_ns"]
        assert ("listener_end" in intervals) == (row["role"] != "P")
        assert list(intervals.values()) == sorted(intervals.values())
        events = stats["events"][row["run"]]
        details = stats["diagnostic"]["windows"][row["run"]]
        for e, d in zip(events, details, strict=True):
            if d["path"] == "hit":
                ending = {"C": "consumed", "O": "observed", "P": None}[row["role"]]
                ns = (
                    e["strict_downstream"][ending]["ns"]
                    if ending
                    else e["strict_publish_ns"]
                )
                assert sum(d["steps_ns"].values()) == ns
            else:
                assert (
                    "steps_ns" not in d and e["strict_downstream"]["miss"] is not None
                )


def test_first_proposal_is_distinct_from_any_hit(published):
    m, rows, stats = published
    groups = proposal_order.review(rows, m["pixels"], stats)
    assert len(groups) == 4
    for key, g in groups.items():
        context = g["context"]
        arm = stats["groups"]["C-" + key]
        assert context["any_strict"] == arm["strict"]["consumed"]["n"]
        assert (
            context["wrong"]
            == context["wrong_delivery_opposite"]
            == arm["in_window_wrong"]
        )
        assert context["wrong_delivery_began_before"] == context["wrong"]
        assert context["strict_with_later_wrong"] == 0
        assert g["all"]["in_windows"] == arm["in_window_proposals"]
        for policy in proposal_order.FILTERS:
            assert (
                sum(
                    g[policy].get(k, 0)
                    for k in ("strict", "aligned_non_strict", "wrong", "absent")
                )
                == 48
            )
    p = groups["priority-40"]
    assert p["context"]["strict_with_prior_wrong"] == 41
    assert p["all"]["wrong"] == 42 and not p["all"].get("strict")
    assert p["noncached"]["strict"] == 41 and p["noncached"]["absent"] == 1
    assert groups["paced-40"]["noncached"]["wrong"] == 11


def test_route_changes_use_the_whole_request_and_ignore_window_metadata():
    def wake(x, cached=False):
        return {
            "decision": {"goal": "A", "kind": "open", "xy": [x, 16]},
            "read": {"cached": cached},
        }

    stream = [wake(16), wake(16, True), wake(16), wake(48), wake(48, True)]
    assert list(proposal_order.retain(stream, "route_change")) == [stream[0], stream[3]]
    assert list(proposal_order.retain(stream, "noncached")) == [
        stream[i] for i in (0, 2, 3)
    ]
    assert list(proposal_order.retain(stream, "all")) == stream
    with pytest.raises(ValueError):
        list(proposal_order.retain(stream, "oracle"))


def test_public_receipt_forbids_hidden_faults(published):
    meta, rows, _ = published
    for path, value in [
        (("exit", "status"), False),
        (("exit", "head"), "0" * 40),
        (("preflight", "direct_process_test"), 1),
        (("preflight", "retry"), archive.PROTOCOL),
        (("preflight", "source_count"), 323),
        (("preflight", "order"), "0" * 64),
        (("preflight", "models"), "0" * 64),
        (("preflight", "sources"), "0" * 64),
        (("local_direct_process_verified",), 1),
        (("verified_utc",), meta["postflight"]["bound_utc"]),
        (("accepted_utc",), meta["manifest"]["admitted_utc"]),
        (("start",), "2026-12-26T11:59:00+00:00"),
        (("extra",), "private"),
    ]:
        receipt = deepcopy(meta["receipt"])
        obj = receipt
        for k in path[:-1]:
            obj = obj[k]
        obj[path[-1]] = value
        with pytest.raises(ValueError):
            archive.check_process({**meta, "receipt": receipt}, rows)


def test_public_inventory_and_runtime_fail_closed(published):
    meta, _, _ = published
    jobs = archive.warmups() + archive.design()
    for key, value in [
        ("imports", meta["postflight"]["imports"][:-1]),
        (
            "imports",
            sorted(
                meta["postflight"]["imports"] + ["openskydive/transient/channels.py"]
            ),
        ),
        ("inventory", {}),
        ("before_request", meta["postflight"]["before_request"][1:]),
        ("before_request", meta["postflight"]["before_request"][::-1]),
        ("net", {"dtype": "float32", "attention": "sdpa", "devices": 1}),
    ]:
        post = {**meta["postflight"], key: value}
        with pytest.raises(ValueError):
            archive.check_environment({**meta, "postflight": post}, jobs)
    for key, value in ((0, 101), (2, 12287), (3, 85)):
        post = deepcopy(meta["postflight"])
        post["before_request"][-1]["sample"][key] = value
        with pytest.raises(ValueError):
            archive.check_environment({**meta, "postflight": post}, jobs)
    for index, value in ((0, -29.99), (1, 16), (2, 20479)):
        m = deepcopy(meta["manifest"])
        m["idle"][-7][index] = value
        with pytest.raises(ValueError):
            archive.check_environment({**meta, "manifest": m}, jobs)


def test_each_raw_json_is_bound_to_identical_bytes(published):
    meta, rows, _ = published
    originals = archive.original_docs(meta, rows)
    assert len(originals) == 78
    for k, v in originals.items():
        assert archive.raw_digest(v) == meta["receipt"]["exit"]["files"][k]
        assert (
            archive.raw_digest({**v, "mutated": True})
            != meta["receipt"]["exit"]["files"][k]
        )
    changed = deepcopy(rows[-1])
    changed["captures"][-1]["rgb"] = "1" * 64
    with pytest.raises(ValueError, match="original JSON bytes"):
        archive.check_process(meta, [*rows[:-1], changed])


def test_public_archive_rejects_changed_bytes_and_refuses_overwrite(
    published, tmp_path, monkeypatch
):
    meta, rows, stats = published
    monkeypatch.setattr(archive, "ARCHIVE", tmp_path)
    raw, report = archive.paths()
    raw.write_bytes(b"occupied")
    report.write_bytes(b"{}")
    with pytest.raises(ValueError, match="study exists"):
        archive.save(meta, rows, stats)
    with pytest.raises(ValueError, match="unrecognized study"):
        archive.study()
    assert raw.read_bytes() == b"occupied" and report.read_bytes() == b"{}"
