"""Artificial HTML inputs and DOM expectations. No test starts a browser or opens a real run."""

import asyncio
from copy import deepcopy
from dataclasses import asdict

import pytest
from test_check_forward_trace import Tables

from openskydive.check_forward import ADDENDUM, DESIGN, MS, release, replay
from openskydive.check_forward import replay_check as dom
from openskydive.check_forward.disclosure import TIMES
from openskydive.check_forward.plan import PINS, ROOT, plan, schedule, sessions
from openskydive.check_forward.projection import projected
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


def partial(spec, session, folder):
    """P02F has one observable wrong write and unresolved effects. The suffix never started."""
    name = session[0] + session[3]
    agenda, tasks = schedule(spec, session)
    raw = None
    if name == "P02F":
        raw = {
            "ready": True,
            "events": [
                {"id": 1, "kind": "received", "request": 0},
                {"id": 2, "kind": "registered", "request": 0, "version": 4},
            ],
            "deliveries": [
                {"serial": i, "item": asdict(item)} for i, item in enumerate(agenda[:2])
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
                }
            ],
        }
    failed = {
        "name": name,
        "verified": False,
        "stage": "series",
        "supervision": False,
        "rows": lost(tasks, "series", folder / name, raw, absent_proven=raw is None),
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
            record = Tables(arm, late=arm == "F").project()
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
    assert matches["failed"] == matches["missing"] == list(range(2, 240))
    assert matches["partial"] == list(range(20, 240))
    assert matches["unknown"] == list(range(20, 40))
    assert matches["harm"] == [20] and matches["cleanup"] == [16]
    assert (
        matches["reject"]
        == matches["eligible"]
        == matches["forced"]
        == matches["wait"]
        == [0]
    )
    assert matches["late"] == matches["timeout"] == matches["difference"] == []
    assert matches["revisions"] == [
        20 * p + n for p in range(12) for n in (2, 3, 12, 13, 16, 17)
    ]
    assert expected["clocks"] == sorted(set(TIMES))
    counts = expected["counts"]
    assert counts["panels"] == 960 and counts["clocks"] == 960 * len(TIMES)
    assert counts["partial"] == 880 and counts["filters"] == 17
    assert counts["cursors"] == 2 * counts["steps"] > 0
    assert counts["frames"] == 25 and counts["classes"] == 29 * 25
    assert counts["calls"] == 36 and counts["actions"] == 8 and counts["effects"] == 16
    assert counts["delta"] == 20 and counts["gate"] == 4
    assert not data["report"]["eligible_for_review"] and data["report"]["costs"] is None
    assert data["report"]["harm_pairs"]["C_by_F"]["clear"]["unknown"] == 20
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
            475 * MS,
        } <= set(values)


def test_fabricated_planes_are_local_and_match_the_metadata(tmp_path):
    out, data, proof, receipt = fixture(tmp_path.resolve() / "local", pixels=True)
    checked = replay.verify(out, data, proof, receipt, pixels=True, synthetic=True)
    assert checked["members"] == len({p for *_, p in replay.images(data)}) + 1 > 3
    assert {name for name, *_ in replay.images(data)} == {"P01C", "P01F"}
    assert len(list((out / "checks").iterdir())) == 1
    assert dom.expectations(data)["counts"]["frames"] == 25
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
