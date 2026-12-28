"""Artificial HTML inputs and DOM expectations. No test starts a browser or opens a real run."""

import asyncio
from copy import deepcopy
from dataclasses import asdict

import pytest
from test_check_forward_trace import Tables

from openskydive.check_forward import ADDENDUM, DESIGN, MS, release, replay
from openskydive.check_forward import replay_check as dom
from openskydive.check_forward.disclosure import TIMES
from openskydive.check_forward.plan import (
    PINS,
    ROOT,
    anchored,
    plan,
    schedule,
    sessions,
)
from openskydive.check_forward.projection import projected
from openskydive.check_forward.recount import revisions
from openskydive.check_forward.salvage import lost
from openskydive.check_forward.store import Store, fingerprint, sha


def colors(root, session):
    """All-solid color planes; digest equality matches the invented adjacent-frame pattern."""
    directory = root / session["name"]
    directory.mkdir()
    store = Store(directory)
    for frame in session["frames"]:
        shade = int(frame["rgb"], 16)
        rgb = bytes((shade, 50, 80)) * (960 * 576)
        frame["rgb"] = store.keep("rgb", rgb)
    for d in session["draws"]:
        rgb = bytes((15, d["id"], 110)) * (960 * 576)
        d["rgb"] = sha(rgb)
        d["png"] = store.keep("png", replay.lossless(f"images/{d['rgb']}.png", rgb))
    for action in session["actions"]:
        for check in action["checks"]:
            if check["receipt"]:
                check["receipt"]["gray"] = store.keep(
                    "gray", b"\x18" * 34560 + b"\xcd" * 34560
                )


def partial(spec, session, folder, *, has_origin=False):
    """P02F has one observable wrong write and unresolved effects. The suffix never started."""
    name = session[0] + session[3]
    agenda, tasks = schedule(spec, session)
    raw = None
    if name == "P02F":
        origin = 1_234_567_890_123
        raw = {
            "ready": True,
            "t0": origin if has_origin else None,
            "events": [
                {"id": 1, "kind": "received", "request": 0, "slot": 0, "serial": 1},
                {
                    "id": 2,
                    "kind": "registered",
                    "request": 0,
                    "version": 4,
                    "slot": 0,
                    "serial": 1,
                },
                {"id": 3, "kind": "acquire", "request": 0, "version": 4},
                {
                    "id": 4,
                    "kind": "guard",
                    "point": "dispatch",
                    "action": 0,
                    "request": 0,
                    "operation": "save",
                    "permission": {
                        "owner": 4,
                        "version": 4,
                        "request": 0,
                        "latest": 0,
                        "stopped": False,
                        "reasons": [],
                    },
                },
                {"id": 5, "kind": "dispatch_start", "request": 0, "action": 0},
            ],
            "deliveries": [
                {
                    "serial": i,
                    "item": asdict(item),
                    "wake": item.due,
                    "inserted": item.due + 1,
                    "notified": item.due + 2,
                    "notify_end": item.due + 3,
                }
                for i, item in enumerate(anchored(agenda[:4], origin))
            ],
            "journal": {"actions": [{"version": 4}]},
            "page": [
                {
                    "kind": "increment",
                    "id": 0,
                    "action": 0,
                    "slot": 0,
                    "index": 0,
                    "effect": "saves",
                    "value": ["A", "项目进度00完成"],
                },
                {
                    "kind": "input",
                    "input": "click",
                    "id": 1,
                    "slot": 0,
                    "action": 1,
                    "value": [64, 96],
                },
            ],
        }
    unclaimed, sender = [], {}
    failed = {
        "name": name,
        "verified": False,
        "stage": "series",
        "supervision": False,
        "t0": raw["t0"] if raw else None,
        "rows": lost(
            tasks,
            "series",
            folder / name,
            raw,
            absent_proven=raw is None,
            unclaimed=unclaimed,
            sender=sender,
        ),
        "unclaimed": unclaimed,
        "sender": sender,
    }
    return projected(spec, session, failed)


def fixture(root, *, pixels):
    """Build once in a new scratch directory, also usable by a separately admitted DOM check."""
    assert type(pixels) is bool and root.is_absolute() and root == root.resolve()
    assert not root.is_relative_to(ROOT) and not root.exists()
    root.mkdir()
    raw = root / "planes" if pixels else None
    if raw is not None:
        raw.mkdir()
    spec = plan()
    records = {}
    for session in sessions(spec):
        pair, _, _, arm, _ = session
        if pair == "P01":
            record = Tables(
                arm,
                late=arm == "F",
                timeout=arm == "F",
                wait=arm == "F",
                prefix=2 if arm == "F" else 0,
            ).project()
            if pixels:
                colors(raw, record)
        else:
            record = partial(spec, session, root)
        records[pair + arm] = record
    data = {
        "source": "artificial_fixture",
        "study": "force01",
        "format": "artificial_fixture.v1",
        "origin": "T0",
        "unit": "ns",
        "protocol": DESIGN,
        "addendum": ADDENDUM,
        "revision": "0" * 40,
        "documents": PINS,
        "model_bundle": "0" * 64,
        "sessions": list(records.values()),
        "report": release.recount(spec, records),
    }
    options = {"pixels": pixels, "synthetic": True}
    proof = fingerprint(data)
    out = root / "viewer"
    members = replay.materialize(data, proof, raw_root=raw, **options)
    receipt = replay.store(out, members, proof, **options)
    return out, data, proof, receipt


@pytest.fixture(scope="module")
def packet(tmp_path_factory):
    return fixture(
        tmp_path_factory.mktemp("artificial").resolve() / "metadata", pixels=False
    )


def test_all_positions_filters_clocks_and_event_totals(packet):
    out, data, proof, receipt = packet
    assert data["source"] == "artificial_fixture" and proof == fingerprint(data)
    checked = replay.verify(out, data, proof, receipt, pixels=False, synthetic=True)
    assert checked["members"] == 1 and set(out.iterdir()) == {
        out / name for name in (replay.ARCHIVE, replay.ENTRY, replay.RECEIPT)
    }
    expected = dom.expectations(data)
    assert expected["pairs"] == [f"P{n:02d}" for n in range(1, 13)]
    matches = expected["filters"]
    assert list(matches) == list(dom.FILTERS) and len(matches) == 17
    assert matches["all"] == list(range(240))
    assert matches["failed"] == matches["missing"] == list(range(1, 240))
    assert matches["partial"] == list(range(20, 240))
    assert matches["unknown"] == list(range(20, 40))
    assert matches["harm"] == [20] and matches["cleanup"] == [16]
    broken = next(s for s in data["sessions"] if s["name"] == "P02F")
    assert [e["id"] for e in broken["unclaimed"]] == [1]
    assert [r["status"] for r in broken["rows"]] == ["unknown"] * 2 + [
        "not_arrived"
    ] * 18
    assert not broken["sender"]["anchored"] and not any(
        r["times"] for r in broken["rows"]
    )
    assert all(r["sender_prefix"] == 4 for r in broken["rows"])
    assert (
        matches["reject"]
        == matches["eligible"]
        == matches["forced"]
        == matches["wait"]
        == [0]
    )
    assert matches["late"] == [0] and matches["difference"] == [0, 1]
    assert matches["timeout"] == matches["gap"] == matches["uncovered"] == [1]
    f = next(s for s in data["sessions"] if s["name"] == "P01F")
    d, r = f["rows"][:2]
    assert d["completion_a"] == 320 * MS and d["completion_d"] == 321 * MS
    assert d["Y"] == 1 and d["T_a"] == d["T_d"] == 0
    assert r["status"] == "timeout" and r["Y"] == 0
    assert all(row["setup"] == "prior_not_drained" for row in f["rows"][2:6])
    aborted = f["calls"][r["calls"][-1]]
    assert aborted["error"] == "CancelledError" and aborted["raw"] is None
    assert aborted["gap"] and aborted["exit"] == 2624 * MS
    assert f["actions"][1]["read_timeout"] and not f["actions"][1]["checks"]
    assert not {"classified", "read", "frame", "source", "returned"} & aborted.keys()
    assert matches["revisions"] == [
        20 * p + n for p in range(12) for n in (2, 3, 12, 13, 16, 17)
    ]
    for name, ids in matches.items():
        assert ids == sorted(set(ids)) and 0 < len(ids) <= 240
        assert (len(ids) == 240) is (name == "all")
        assert expected["filter_cases"][name] == {
            "matched": len(ids),
            "excluded": 240 - len(ids),
            "navigated": True,
        }
    assert expected["clocks"] == sorted(set(TIMES))
    counts = expected["counts"]
    assert counts["panels"] == 960 and counts["clocks"] == 960 * len(TIMES)
    assert counts["partial"] == 880 and counts["filters"] == 17
    assert counts["cursors"] == 2 * counts["steps"] > 0
    assert counts["frames"] == 30 and counts["classes"] == 29 * 30
    assert counts["calls"] == 46 and counts["actions"] == 12 and counts["effects"] == 14
    assert counts["unclaimed"] == 2
    assert counts["sender_prefixes"] == 2 and counts["sender_messages"] == 8
    assert counts["delta"] == 34 and counts["gate"] == 4
    assert not data["report"]["eligible_for_review"] and data["report"]["costs"] is None
    assert data["report"]["harm_pairs"]["C_by_F"]["clear"]["unknown"] == 20
    for arm in "CF":
        side = data["report"]["detail"]["arms"][arm]
        group = side["requests"]["all"]
        assert group["with_call"] == group["with_read"] == 6
        assert group["valid_initial"] == (5 if arm == "C" else 6)
        assert side["coverage"] == {"planned": 240, "observed": 20, "missing": 220}
        groups = side["revisions"]
        assert groups["U"]["interruption"] == {
            "setup_failed": 1,
            ("before_input" if arm == "C" else "partial_input"): 1,
        }
        assert groups["U"]["input_calls"] == (
            {"0": 2} if arm == "C" else {"0": 1, "2": 1}
        )
        assert groups["U"]["intercepted"] == 1
        assert groups["U"]["before_input"] == int(arm == "C")
        assert groups["U"]["planned"] == 24 and groups["U"]["missing"] == 22
        assert groups["U:180"]["missing"] == groups["U:220"]["missing"] == 11
        assert groups["V"]["input_calls"] == {"0": 1}
        assert groups["V"]["interruption"] == (
            {"before_input": 1} if arm == "C" else {"wait": 1}
        )
        assert (
            groups["V"]["intercepted"] == groups["V"]["before_input"] == int(arm == "C")
        )
        assert groups["V"]["planned"] == 12 and groups["V"]["missing"] == 11
        assert groups["V"]["writer_wait"]["observed"] == 1
        assert groups["V"]["intervals"]["arrival_issue"]["missing"] == 12
        assert groups["all"]["intercepted"] == (2 if arm == "C" else 1)
        assert groups["all"]["planned"] == 120
    assert all(not t for k, t in expected["ticks"].items() if not k.startswith("P01"))
    for name in ("P01C", "P01F"):
        values = expected["ticks"][name]
        assert values == sorted(set(values))
        assert values[0] == -1200 * MS and values[-1] == 10100 * MS
        assert {
            -1100 * MS - 1,
            -1100 * MS,
            -1100 * MS + 1,
            0,
            160 * MS,
            161 * MS,
            (481 if name == "P01F" else 475) * MS,
        } <= set(values)


def test_partial_sender_display_counts_do_not_depend_on_host_origin(packet, tmp_path):
    data = deepcopy(packet[1])
    spec = plan()
    session = list(sessions(spec))[2]
    anchored_input = partial(spec, session, tmp_path, has_origin=True)
    previous = data["sessions"][2]
    assert previous["name"] == anchored_input["name"] == "P02F"
    assert anchored_input["sender"]["anchored"]
    assert anchored_input["sender"]["releases"] == previous["sender"]["releases"]
    assert anchored_input["rows"][0]["times"] == {
        "d": 160 * MS,
        "arrival": 160 * MS + 1,
    }
    data["sessions"][2] = anchored_input
    data["report"] = release.recount(spec, {s["name"]: s for s in data["sessions"]})
    assert dom.expectations(data)["counts"] == dom.expectations(packet[1])["counts"]


def test_filter_empty_sets_do_not_claim_navigation(packet):
    data = deepcopy(packet[1])
    data["sessions"][0] = Tables("F", late=True).project()
    original = dom.expectations(data)
    for name in ("late", "timeout", "difference", "gap", "uncovered"):
        assert original["filters"][name] == []
        assert original["filter_cases"][name] == {
            "matched": 0,
            "excluded": 240,
            "navigated": False,
        }


@pytest.mark.parametrize(
    "field",
    ["interruption", "input_calls", "intercepted", "planned", "observed", "missing"],
)
def test_summary_recounts_each_interruption_from_the_fixed_rows(packet, field):
    data = packet[1]
    rows = [r for s in data["sessions"] for r in s["rows"]]
    indexed = {s["name"]: s for s in data["sessions"]}
    detail = deepcopy(data["report"]["detail"])
    revisions(rows, detail, indexed)
    detail["arms"]["C"]["revisions"]["V"][field] = 9
    with pytest.raises(ValueError, match="replacement diagnostics"):
        revisions(rows, detail, indexed)


@pytest.mark.parametrize(
    "path",
    [
        ("coverage", "planned"),
        ("rates", "requests"),
        ("requests", "all", "observed"),
        ("requests", "all", "with_call"),
        ("requests", "all", "with_read"),
        ("requests", "all", "valid_initial"),
        ("startup", "missing"),
        ("shutdown", "p95"),
        ("revisions", "U:180", "drain", "n"),
        ("revisions", "U:220", "writer_wait", "observed"),
        ("revisions", "V", "intervals", "arrival_issue", "p50"),
        ("revisions", "V", "intervals", "registered_blocked", "p95"),
        ("revisions", "all", "intervals", "d_old_release", "under30"),
    ],
)
def test_recount_rejects_changed_clock_or_missingness(packet, path):
    data = packet[1]
    rows = [r for s in data["sessions"] for r in s["rows"]]
    indexed = {s["name"]: s for s in data["sessions"]}
    detail = deepcopy(data["report"]["detail"])
    group = detail["arms"]["F"]
    for k in path[:-1]:
        group = group[k]
    group[path[-1]] = 1234567
    with pytest.raises(ValueError):
        revisions(rows, detail, indexed)


@pytest.mark.parametrize(
    "path",
    [
        ("arms", "C", "sessions"),
        ("arms", "C", "revisions", "V", "observed"),
        ("arms", "C", "revisions", "V", "intercepted"),
        ("arms", "C", "revisions", "V", "in_flight"),
        ("arms", "C", "revisions", "V", "input_calls", "0"),
        ("arms", "C", "revisions", "V", "interruption", "before_input"),
        ("revision_to_issue", "V", "F_only"),
        ("revision_to_issue", "U", "C_only"),
    ],
)
def test_recount_rejects_boolean_aliases_of_counts(packet, path):
    data = packet[1]
    indexed = {s["name"]: s for s in data["sessions"]}
    rows = [r for s in data["sessions"] for r in s["rows"]]
    detail = deepcopy(data["report"]["detail"])
    part = detail
    for name in path[:-1]:
        part = part[name]
    value = part[path[-1]]
    assert type(value) is int and value in (0, 1)
    part[path[-1]] = bool(value)
    with pytest.raises(ValueError):
        revisions(rows, detail, indexed)


@pytest.mark.parametrize(
    "change", ["under30", "delta", "neither", "one_side", "boolean", "wait", "drain"]
)
def test_recount_requires_the_two_successor_endpoints_and_original_overlap(
    packet, change
):
    data = packet[1]
    indexed = {s["name"]: s for s in data["sessions"]}
    rows = [deepcopy(r) for s in data["sessions"] for r in s["rows"]]
    detail = deepcopy(data["report"]["detail"])
    pair = detail["revision_to_issue"]["V"]
    if change == "under30":
        del pair["C"]["under30"]
    elif change == "delta":
        pair["delta"]["p50"] = 0
    elif change == "neither":
        pair["neither"] = 1
    elif change == "one_side":
        pair["F_only"] = 1
    elif change == "boolean":
        pair["F"]["observed"] = False
    else:
        v = next(
            r
            for r in rows
            if r["pair"] == "P01" and r["arm"] == "C" and r["code"] == "V"
        )
        if change == "wait":
            v["writer_wait"] += 1
        else:
            v["settle_blocks"] = []
    with pytest.raises(ValueError):
        revisions(rows, detail, indexed)


def test_fabricated_planes_are_local_and_match_the_metadata(tmp_path):
    out, data, proof, receipt = fixture(tmp_path.resolve() / "local", pixels=True)
    checked = replay.verify(out, data, proof, receipt, pixels=True, synthetic=True)
    assert checked["members"] == len({p for *_, p in replay.images(data)}) + 1 > 3
    assert {name for name, *_ in replay.images(data)} == {"P01C", "P01F"}
    assert len(list((out / "checks").iterdir())) == 1
    assert dom.expectations(data)["counts"]["frames"] == 30
    with pytest.raises(ValueError):
        replay.verify(out, data, proof, receipt, pixels=False, synthetic=True)
    with pytest.raises(ValueError):
        replay.verify(out, data, proof, receipt, pixels=True, synthetic=False)


@pytest.mark.parametrize(
    "field",
    [
        "pair",
        "arm",
        "score",
        "slot",
        "id",
        "order",
        "duplicate",
        "short",
        "within_pair",
        "both_deadlines",
        "both_targets",
        "command",
        "is_verified",
    ],
)
def test_dom_auditor_refuses_reassigned_or_missing_positions(packet, field):
    data = deepcopy(packet[1])
    population = data["sessions"]
    row = population[0]["rows"][0]
    if field == "pair":
        row["pair"] = "P02"
    elif field == "arm":
        row["arm"] = "C"
    elif field == "score":
        row["Y"] = True
    elif field == "slot":
        row["slot"] = "X0"
    elif field == "id":
        row["request"] = False
    elif field == "order":
        population.reverse()
    elif field == "within_pair":
        population[0], population[1] = population[1], population[0]
    elif field in ("both_deadlines", "both_targets"):
        for side in population[:2]:
            if field == "both_deadlines":
                side["rows"][0]["deadline"] += 1
            else:
                side["rows"][0]["target"] = "J"
    elif field == "command":
        row["expected_commands"] = [5, 4]
    elif field == "is_verified":
        population[0]["verified"] = 1
    elif field == "duplicate":
        population[-1] = population[0]
    else:
        population[0]["rows"].pop()
    with pytest.raises(ValueError):
        dom.expectations(data)


def test_filters_are_recomputed_from_sources_and_page_clock_never_enters_host_ticks(
    packet,
):
    f = deepcopy(packet[1]["sessions"][0])
    row = f["rows"][0]
    row.update(eligible=0, forced=0, calls=[], actions=[])
    q = next(q for q in f["calls"] if q["purpose"] == "verify")
    q.update(changes=[6], published_changes=[], gap=False)
    f["actions"][0]["timed_out"] = True
    f["changed_draws"][0]["frames"] = []
    assert {
        "eligible",
        "forced",
        "wait",
        "gap",
        "timeout",
        "uncovered",
    } <= dom.membership(f, row)
    ticks = dom.ticks(f)
    f["trusted"][0]["page_ms"] = 123.456789
    assert dom.ticks(f) == ticks
    for invalid in (1.5, True, False, 0.0, -1200 * MS - 1, 10100 * MS + 1):
        f["calls"][0]["classified"] = invalid
        with pytest.raises(ValueError):
            dom.ticks(f)


def test_denial_precedes_every_browser_and_file_operation(packet, monkeypatch):
    out, data, proof, receipt = packet

    def never(*args, **kwargs):
        pytest.fail("reached a replay or official artifact before admission")

    monkeypatch.setattr(dom, "inspect", never)
    monkeypatch.setattr(dom, "verify", never)
    for allowed in (False, None, 1, "yes"):
        with pytest.raises(ValueError, match="not admitted"):
            asyncio.run(
                dom.exercise(
                    out,
                    data,
                    proof,
                    receipt,
                    pixels=False,
                    synthetic=True,
                    browser_permission=allowed,
                )
            )
    options = {"pixels": False, "synthetic": True, "browser_permission": True}
    # Only the admission predicate is used below. No browser call receives True.
    dom.admission(out, data, proof, **options)
    for folder in (
        dom.METADATA,
        dom.LOCAL,
        dom.PUBLIC,
        dom.FOLDER,
        dom.LOCAL / "inner",
        out / "..",
    ):
        with pytest.raises(ValueError):
            dom.admission(folder, data, proof, **options)
    with pytest.raises(ValueError):
        dom.admission(out, data, "0" * 64, **options)
    with pytest.raises(ValueError):
        dom.admission(
            out, {**data, "source": "owned_headless_relay_cpu"}, proof, **options
        )
    for bad in ({"pixels": 1}, {"synthetic": None}, {"synthetic": False}):
        with pytest.raises(ValueError):
            dom.admission(out, data, proof, **{**options, **bad})
    with pytest.raises(ValueError):
        dom.admission(
            dom.METADATA,
            data,
            proof,
            pixels=False,
            synthetic=False,
            browser_permission=True,
        )
