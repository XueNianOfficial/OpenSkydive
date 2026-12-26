"""Review the real scheduling records and isolate alterations from their measured scores."""

from collections import Counter
from copy import deepcopy
from statistics import median

import pytest

from openskydive.online.affinity import declaration
from openskydive.online.archive import archived, check
from openskydive.online.publication_study import fingerprint, raw_digest
from openskydive.online.reader_metrics import (
    ISSUE,
    compare_paths,
    deadlines,
    decision,
    delta,
    first_decisions,
    paths,
    steps,
    success,
)
from openskydive.online.reader_plan import DESIGN, SEQUENCES
from openskydive.online.reader_study import (
    PROOF,
    PROOF_DIGEST,
    STUDY,
    STUDY_DIGEST,
    batches,
    summarize,
    verify_plan,
    verify_selection,
)
from openskydive.online.replay import review
from openskydive.paired.evidence import digest, load


@pytest.fixture(scope="module")
def records():
    return batches(load(PROOF))


@pytest.fixture(scope="module")
def results(records):
    return summarize(records)


def test_real_records_reproduce_all_six_permutations(records, results):
    assert digest(PROOF) == PROOF_DIGEST and digest(STUDY) == STUDY_DIGEST
    assert fingerprint(results) == fingerprint(load(STUDY))
    assert len(results["sessions"]) == 36
    assert [layout["order"] for layout in results["by_layout"]] == list(SEQUENCES)
    for arm, detail in results["arms"].items():
        rows = [
            row
            for name, group in records.items()
            if DESIGN[name][0] == arm
            for row in group
        ]
        assert len(rows) == detail["sessions"] == 12
        assert detail["jobs"] == 132 and detail["queries"] == 264
        assert detail["decisions"]["correct"] == detail["clicks"]
        assert detail["decisions"]["issue"] == detail["ms"][ISSUE]
        assert (
            sum(
                d["queries"]
                for k, d in detail["strata"].items()
                if k in ("single_read", "reread")
            )
            == 264
        )
        assert detail["ms"]["reader_forward"]["n"] == sum(
            len(row["reader_affinity"]) for row in rows
        )
        assert (
            detail["affinity_ms"]["scope"]["n"] == detail["ms"]["reader_forward"]["n"]
        )
        assert detail["stale_reads"] == 0


def test_rederive_dispatch_from_initial_stamps_and_original_page_scores(
    records, results
):
    measured = {a: {} for a in "AHL"}
    eligible = {a: {} for a in "AHL"}
    for name, group in records.items():
        arm, off = DESIGN[name]
        raw = load(STUDY.parent / (name + ".json"))
        for r in group:
            correct = [
                ok for job in raw["runs"][r["run"]]["jobs"] for ok in job["navigation"]
            ]
            for i, (q, ok) in enumerate(zip(r["queries"], correct, strict=True)):
                key = off, r["run"], i
                act = r["actions"][q["first_action"] : q["action_end"]]
                duration = (
                    (round(act[0]["issue"] * 1_000_000) - round(q["start"] * 1_000_000))
                    if act
                    else None
                )
                measured[arm][key] = duration
                eligible[arm][key] = (
                    ok and duration is not None and duration < 30_000_000
                )
    for ref in "AL":
        name = f"H-{ref}"
        for offset in (*range(17, 23), None):
            report = (
                results["paired"]
                if offset is None
                else results["by_layout"][offset - 17]
            )[name]
            keys = [k for k in measured["H"] if offset is None or k[0] == offset]
            diffs = [
                measured["H"][k] - measured[ref][k]
                for k in keys
                if measured["H"][k] is not None and measured[ref][k] is not None
            ]
            counts = Counter((eligible["H"][k], eligible[ref][k]) for k in keys)
            x = report["paired"][ISSUE]
            assert (
                len(keys)
                == report["queries"]
                == x["total"]
                == (264 if offset is None else 44)
            )
            assert x["both_measured"] == len(diffs)
            assert x["median_H_minus_control_ms"] == pytest.approx(
                median(diffs) / 1_000_000, abs=0.000001
            )
            assert list(report["deadline_and_correct"].values()) == [
                counts[True, True],
                counts[True, False],
                counts[False, True],
                counts[False, False],
            ]


def test_decomposition_and_source_frame_replay(records):
    for name, group in records.items():
        summary = load(STUDY.parent / (name + ".json"))
        for r in group:
            display = review(r, summary)
            obs = [o for o in r["readings"] if o["reason"] != "cache"]
            scopes = {
                o["seq"]: s for o, s in zip(obs, r["reader_affinity"], strict=True)
            }
            for (_, index, position), item in steps(r):
                q = r["queries"][2 * index + position]
                frame = display["frames"][q["initial_seq"]]
                assert item["source"] == frame["source"]["seq"]
                assert frame["reader_affinity"] == scopes[item["source"]]
                assert item["identity"]["source_rgb"] == frame["source"]["rgb"]
                if item["issue"] is not None:
                    assert sum(item["stages"].values()) == pytest.approx(
                        item["issue"], abs=1e-6
                    )
                    assert item["stages"]["published_to_read"] >= item["signal_to_read"]
            assert all(
                s["active"]
                == s["on_return"]
                == declaration(DESIGN[name][0])["requested"]
                and s["original"] == s["restored"] == [16, 16]
                for s in scopes.values()
            )


@pytest.mark.parametrize(
    ("arm", "counts"),
    [
        ("A", [259, 237, 67, 66, 66, 54, 41, 26, 0]),
        ("H", [264, 249, 83, 82, 82, 60, 49, 32, 0]),
        ("L", [247, 208, 0, 0, 0, 0, 0, 0, 0]),
    ],
)
def test_posthoc_deadlines_from_first_query_start(arm, counts, records):
    rows = [
        r for name, group in records.items() if DESIGN[name][0] == arm for r in group
    ]
    assert list(deadlines(rows).values()) == counts


@pytest.mark.parametrize(
    "field",
    [
        "probe",
        "probe_error",
        "probe_class",
        "probe_boolean",
        "pre",
        "head",
        "complete",
        "protocol",
        "lost",
        "reordered",
        "archive",
        "source_count",
        "models",
        "extra",
    ],
)
def test_missing_preflight_or_series_evidence(field):
    proof = load(PROOF)
    pre = proof["preflight"]
    h = pre["probe"]["H"]
    if field == "probe":
        del pre["probe"]["A"]
    if field == "probe_error":
        h["restored_after_error"] = [0, 16]
    if field == "probe_class":
        h["endpoints"]["after_class"] = 0
    if field == "probe_boolean":
        h["active"][0] = False
    if field == "pre":
        pre["sources"] = "a" * 64
    if field == "head":
        pre["head"] = "b" * 40
    if field == "complete":
        proof["complete"]["batches"].pop()
    if field == "protocol":
        pre["protocol"] = "c" * 40
    if field == "lost":
        proof["processes"].pop("rclass05")
    if field == "reordered":
        proof["processes"] = dict(reversed(proof["processes"].items()))
    if field == "archive":
        proof["archives"].pop("rclass14")
    if field == "source_count":
        pre["source_count"] = 172.0
    if field == "models":
        pre["models"] = None
    if field == "extra":
        proof["console"] = "do not publish"
    with pytest.raises(ValueError):
        verify_plan(proof)


@pytest.fixture(scope="module")
def high():
    return archived("rclass02")[:2]


def test_generic_import_rejects_scheduling_appended_to_an_old_batch():
    meta, rows, _ = archived("memory08")
    meta["manifest"]["reader_affinity"] = declaration("A")
    for row in rows:
        row["reader_affinity"] = [
            {
                "threads": 1,
                "original": [16, 16],
                "active": [16, 16],
                "on_return": [16, 16],
                "restored": [16, 16],
                "start": span["start"],
                "bound_at": span["start"],
                "returned_at": span["end"],
                "end": span["end"],
            }
            for span in row["timings"]["cpu_reader"]
        ]
    with pytest.raises(ValueError, match="worker source"):
        check(meta, rows)


@pytest.mark.parametrize(
    "fault",
    [
        "missing_module",
        "missing_import",
        "unlisted",
        "reordered",
        "duplicate",
        "malformed",
        "blank",
        "bad_digest",
        "unsafe_name",
        "extra_pair",
        "bool_pair",
        "no_schedule",
        "stripped",
    ],
)
def test_generic_archive_requires_complete_worker_source_evidence(high, fault):
    meta, rows = deepcopy(high)
    m, p = meta["manifest"], meta["postflight"]
    key = "openskydive/online/affinity.py"
    imports = p["imported_sources"]
    if fault == "missing_module":
        del m["sources"][key]
    if fault == "missing_import":
        imports.remove(key)
    if fault == "unlisted":
        imports.append("openskydive/unlisted.py")
    if fault == "reordered":
        imports.reverse()
    if fault == "duplicate":
        imports.insert(0, imports[0])
    if fault == "malformed":
        imports[0] = []
    if fault == "blank":
        m["sources"].clear()
    if fault == "bad_digest":
        m["sources"][key] = "a"
    if fault == "unsafe_name":
        m["sources"]["openskydive/../extra.py"] = "f" * 64
    if fault == "extra_pair":
        m["pairs"] = 2
        p["sessions"] = 4
    if fault == "bool_pair":
        m["pairs"] = True
    if fault == "no_schedule":
        del m["reader_affinity"]
        for r in rows:
            del r["reader_affinity"]
    if fault == "stripped":
        del p["imported_sources"]
    with pytest.raises(ValueError, match="worker source"):
        check(meta, rows)


@pytest.mark.parametrize(
    "field",
    [
        "mode",
        "downgrade",
        "schedule",
        "sources",
        "models",
        "offset",
        "order",
        "postflight",
        "lost_import",
        "environment",
        "browser",
        "python",
        "torch_cuda",
        "startup",
        "exit",
        "arg",
        "later",
        "wrong_command",
        "session",
        "duplicate",
        "live",
        "missing",
        "sticky",
        "no_scope",
        "fake_time",
        "mismatch",
        "unexpected",
        "time_shift",
    ],
)
def test_cannot_relabel_or_strip_worker_evidence(high, field):
    meta, rows = deepcopy(high)
    m = meta["manifest"]
    p = meta["postflight"]
    name = "rclass02"
    receipt = load(PROOF)["processes"][name]
    r = rows[1]
    scope = r["reader_affinity"][4]
    if field == "mode":
        m["reader_affinity"] = declaration("A")
        receipt["launch"]["args"][-1] = "A"
        for row in rows:
            for s in row["reader_affinity"]:
                s["active"] = s["on_return"] = [16, 16]
    if field == "downgrade":
        del m["reader_affinity"]
        for row in rows:
            del row["reader_affinity"]
    if field == "schedule":
        m["reader_affinity"] = declaration("L")
    if field == "sources":
        m["sources"] = {}
    if field == "models":
        m["models"] = {}
    if field == "offset":
        m["offset"] += 1
    if field == "order":
        m["order"].reverse()
    if field == "postflight":
        p["imported_sources"] = []
    if field == "lost_import":
        p["imported_sources"].remove("openskydive/duplex/streams.py")
    if field == "environment":
        m["packages"].pop("torch")
    if field == "browser":
        m["edge"] = None
    if field == "python":
        m["python"] = "3.11"
    if field == "torch_cuda":
        p["torch_cuda_initialized"] = True
    if field == "startup":
        receipt["launch"]["args"].remove("--cpu-placement")
    if field == "exit":
        receipt["exit"]["status"] = False
    if field == "arg":
        receipt["launch"]["args"][-1] = "L"
    if field == "later":
        receipt["launch"]["start"] = p["ended_utc"]
    if field == "wrong_command":
        receipt["launch"]["args"][5] = "rclass01"
    if field == "session":
        rows.reverse()
    if field == "duplicate":
        rows[1] = rows[0]
    if field == "live":
        d = next(tx["delivery"] for tx in r["transactions"] if tx["delivery"])
        d["live_producer_end"] = True
    if field == "missing":
        r["reader_affinity"].pop()
    if field == "sticky":
        scope["restored"] = scope["active"]
    if field == "no_scope":
        del r["reader_affinity"]
    if field == "fake_time":
        scope["end"] = r["end"]
    if field == "mismatch":
        r["timings"]["cpu_reader"][4]["after_class"] = 0
    if field == "unexpected":
        p["imported_sources"].append("unexpected.py")
    if field == "time_shift":
        r["queries"][0]["start"] += 0.001
    if field != "time_shift":
        receipt["exit"]["files"] = {
            "manifest.json": raw_digest(m),
            "postflight.json": raw_digest(p),
            **{v["run"] + ".json": raw_digest(v) for v in rows},
        }
    with pytest.raises(ValueError):
        verify_selection(name, meta, rows, receipt)


def test_query_identity_and_strict_deadline():
    def item(t, correct):
        return {"issue": t, "correct": correct, "identity": {"logits": [0, 1]}}

    a = {
        ("s", 0, i): item(t, ok)
        for i, (t, ok) in enumerate(
            [(29.999999, True), (30, True), (20, False), (None, True), (10, True)]
        )
    }
    b = deepcopy(a)
    b["s", 0, 2]["correct"] = True
    b["s", 0, 4]["issue"] = 31
    b["s", 0, 4]["identity"]["logits"][0] += 1e-8
    x = compare_paths(a, b)
    assert x["deadline_and_correct"] == {
        "both": 1,
        "H_only": 1,
        "control_only": 1,
        "neither": 2,
    }
    assert x["equal"] == {"logits": 4}
    assert x["differences"] == [{"key": ["s", 0, 4], "fields": ["logits"]}]
    assert sum(success(v) for v in a.values()) == 2
    assert not first_decisions([a["s", 0, 3]])["deadline_and_correct"]
    assert delta({0: None}, {0: 11})["median_H_minus_control_ms"] is None
    with pytest.raises(ValueError):
        compare_paths(a, {})


def test_duplicates_never_change_paired_denominators(records):
    first = records["rclass01"][0]
    with pytest.raises(ValueError, match="duplicate decision"):
        paths([first, first])
    with pytest.raises(ValueError, match="mismatched sessions"):
        summarize({**records, "rclass01": [first, first]})
    with pytest.raises(ValueError, match="reordered"):
        summarize(dict(reversed(records.items())))


@pytest.mark.parametrize(
    "change", ["visits", "writes", "stale", "same", "three", "four", "missing", "tie"]
)
def test_followup_rule_requires_both_performance_and_safety(change):
    a = {
        "wrong_or_extra_visits": 0,
        "writes": {"incorrect_commits": 0},
        "stale_reads": 0,
        "decisions": {"deadline_and_correct": 7},
    }
    h = deepcopy(a)
    h["decisions"]["deadline_and_correct"] = 8
    d = [-1, -1, -1, -1, 1, 1]
    if change == "visits":
        h["wrong_or_extra_visits"] = 1
    if change == "writes":
        h["writes"]["incorrect_commits"] = 1
    if change == "stale":
        h["stale_reads"] = 1
    if change == "same":
        h["decisions"]["deadline_and_correct"] = 7
    if change == "three":
        d[3] = 1
    if change == "tie":
        d[3] = 0
    if change == "missing":
        d.pop()
    layouts = [
        {"H-A": {"paired": {ISSUE: {"median_H_minus_control_ms": x}}}} for x in d
    ]
    assert decision({"H": h, "A": a}, layouts)["consider_H_for_followup"] == (
        change == "four"
    )
