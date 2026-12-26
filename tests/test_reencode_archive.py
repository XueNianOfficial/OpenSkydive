"""Public CPU-only replay of the immutable pulse06 material and negative controls."""

import gzip
import json
import re
from copy import deepcopy
from zipfile import ZipFile

import pytest

from openskydive.overlap.disclosure import fingerprint, strict_json
from openskydive.paired.evidence import digest
from openskydive.reencode import archive, deadline, ledger, plan, replay, score, shadow


@pytest.fixture(scope="module")
def batch():
    return archive.study()


def test_pinned_data_and_public_content(batch):
    meta, rows, stats = batch
    raw, report = archive.paths()
    assert digest(raw) == archive.RAW_PIN
    assert digest(report) == archive.REPORT_PIN
    assert fingerprint(meta["receipt"]["exit"]["files"]) == archive.INPUTS
    assert len(meta["receipt"]["exit"]["files"]) == 103
    assert len(rows) == 96 and len(meta["warmup_trials"]) == 4
    assert len(stats["lifecycle"]) == 100
    assert stats["decision"] == score.followup(stats["groups"], stats["pairs"])
    assert set(stats["groups"]) == {f"{a}-{d}" for a in "ASFR" for d in (40, 75)}
    with gzip.open(raw, "rb") as f:
        text = f.read().decode()
    assert len(text.splitlines()) == 97
    assert not re.search(
        r'(?i)(?:[A-Z]:[\\/]|GPU-[0-9a-f]{8}-|"(?:pid|parent_pid|supervisor_pid|session|device|runtime|created|username|processor_mask|uuid)"\s*:|/home/|/Users/|\.venv[\\/])',
        text + report.read_text(encoding="utf8"),
    )
    assert not any(r["bindings"] or r["effects"] or r["receipts"] for r in rows)
    assert not stats["decision"]["input_authorized"]


def test_every_original_proposal_is_checked_before_window_selection(batch):
    meta, rows, stats = batch
    for r in rows:
        events = stats["events"][r["run"]]
        gates = ledger.check_entries(r, meta["regions"])
        trace = shadow.select(r, meta["pixels"][str(r["seed"])], events, gates)
        assert len(trace["windows"]) == 8
        for d, full in zip(
            trace["windows"], stats["diagnostic"][r["run"]]["windows"], strict=True
        ):
            assert all(full[k] == v for k, v in d.items())
            assert d["policies"]["retain"]["label"] not in ("abstain", "late")
            if d["policies"]["reject"]["label"] != "abstain":
                assert d["policies"]["reject"] == d["policies"]["one_more"]
    for g in stats["groups"].values():
        assert g["windows"] == 96
        for policy in shadow.POLICIES:
            assert sum(g["shadow"][policy][label] for label in shadow.LABELS) == 96
        assert (
            0
            <= g["shadow"]["repeat_after_aligned"]
            <= g["shadow"]["strict_from_repeat"]
            <= g["repeated_forwards"]
            <= g["cache_suppressions"]
            <= g["attempts"]
            <= 96
        )


def test_all_four_cells_and_reader_costs_reconstructed_from_requests(batch):
    _, rows, stats = batch
    runs = {r["run"]: r for r in rows}
    for duration, by_label in stats["pairs"].items():
        assert set(by_label) == {"S-A", "F-A", "R-A", "F-S", "R-F", "R-S"}
        for name, pair in by_label.items():
            right, left = name.split("-")
            assert pair["all"]["pairs"] == 96
            assert pair["matched"]["pairs"] + len(pair["excluded"]) == 96
            assert {entry["pairs"] for entry in pair["by_order"].values()} == {48}
            assert {entry["pairs"] for entry in pair["by_seed"].values()} == {32}
            diffs = pair["cost"]["paired_requests"]
            assert len(diffs) == 12
            for v in diffs:
                a, b = runs[v["left"]], runs[v["right"]]
                assert (a["arm"], b["arm"]) == (left, right)
                assert str(a["duration_ms"]) == str(b["duration_ms"]) == duration
                assert a["seed"] == b["seed"] and a["pair"] == b["pair"]
                assert v["reader"] == len(b["timings"]["reader"]) - len(
                    a["timings"]["reader"]
                )
            assert pair["cost"]["max_extra_reader"] == max(v["reader"] for v in diffs)
            for subset in (
                pair["all"],
                pair["matched"],
                *pair["by_seed"].values(),
                *pair["by_order"].values(),
            ):
                for k in ("hits", "under_30_ms"):
                    table = subset[k]
                    assert (
                        table["both"]
                        + table["left_only"]
                        + table["right_only"]
                        + table["neither"]
                        == subset["pairs"]
                    )
                    assert table["right_only"] - table["left_only"] == table["net"]


@pytest.mark.parametrize(
    "field",
    [
        "start",
        "verified_utc",
        "accepted_utc",
        "args",
        "local_direct_process_verified",
        "exit.status",
        "exit.head",
        "preflight.protocol",
        "preflight.models",
        "preflight.sources",
        "preflight.direct_process_test",
        "preflight.order",
    ],
)
def test_reject_receipt_drift(batch, field):
    meta, rows, _ = batch
    data = deepcopy(meta)
    path = field.split(".")
    obj = data["receipt"]
    for key in path[:-1]:
        obj = obj[key]
    obj[path[-1]] = False if field == "exit.status" else None
    with pytest.raises(ValueError):
        archive.check_process(data, rows)


@pytest.mark.parametrize(
    "field",
    [
        "before_request",
        "imports",
        "inventory",
        "settings",
        "net",
        "order",
        "startup",
        "board",
        "idle",
        "age",
        "sample",
    ],
)
def test_reject_unreviewed_environment(batch, field):
    data = deepcopy(batch[0])
    m, post = data["manifest"], data["postflight"]
    if field == "before_request":
        post[field].reverse()
    elif field in ("imports", "inventory"):
        post[field].clear()
    elif field in ("settings", "net"):
        post[field]["extra"] = 0
    elif field == "order":
        m["order"].reverse()
    elif field == "startup":
        data["startup"]["raw"] = ["unreviewed"]
    elif field == "board":
        m["board_fields"].pop()
    elif field == "idle":
        m["idle"][-7][1] = 16
    elif field == "age":
        post["before_request"][-1]["age_ms"] = 3000.000001
    else:
        post["before_request"][0]["sample"][3] = 85
    with pytest.raises(ValueError):
        archive.check_runtime(data, git=False)


def test_unchanged_records_do_not_excuse_an_unregistered_decision(batch):
    meta, rows, _ = batch
    changed = deepcopy(next(r for r in rows if r["arm"] == "R"))
    changed["reencode"]["entries"][0]["branch"] = "reserve"
    with pytest.raises(ValueError, match="guard"):
        ledger.check_entries(changed, meta["regions"])
    forged = [changed if r["run"] == changed["run"] else r for r in rows]
    with pytest.raises(ValueError, match="JSON"):
        archive.check_process(meta, forged)
    with pytest.raises(ValueError):
        archive.study(create=True)
    with pytest.raises(ValueError):
        strict_json('{"branch":"repeat","branch":"stock"}')


def test_viewer_embeds_only_verified_formal_data(batch):
    _, rows, stats = batch
    html = replay.page(plan.NAME, rows, stats).decode()
    assert html.count("<script>") == html.count("</script>") == 1
    assert "default-src 'none'" in html and "unsafe-eval" not in html
    raw = html.split("const data=", 1)[1].split(";\n", 1)[0]
    content = json.loads(raw)
    assert content["name"] == plan.NAME and content["trials"] == rows
    assert (
        content["events"] == stats["events"]
        and content["traces"] == stats["diagnostic"]
    )
    assert "warm-" not in raw and "<" not in raw


@pytest.mark.parametrize(
    "first,hit,expected",
    [(20, 20, 0), (19, 20, 1), (29, 30, 1), (30, 31, 0)],
)
def test_repeat_does_not_count_itself_as_an_earlier_aligned_proposal(
    first, hit, expected
):
    row = {
        "windows": [{}],
        "captures": [{"seq": i, "rgb": "same"} for i in (1, 2)],
        "reencode": {"entries": [{"branch": "repeat", "entry_seq": 1, "returned": 2}]},
    }
    window = {
        "path": "hit",
        "strict_from_repeat": True,
        "source": 2,
        "steps_ns": {"total": hit * 1_000_000},
        "first_aligned_ns": first * 1_000_000,
        "strict_after_aligned": first < hit,
        "wrong": [],
    }
    reference = [{"strict_downstream": {"consumed": None}}]
    counts = deadline.origins(row, {}, {"windows": [window]}, reference)
    assert counts["repeat_hit"] == 1
    assert counts["repeat_after_aligned_under_30"] == expected


def test_post_hoc_clock_accounting_does_not_relabel_the_experiment(batch):
    before = fingerprint(batch[-1])
    checked = deadline.analyze(*batch)
    assert checked["post_hoc"] and fingerprint(batch[-1]) == before
    assert checked["groups"].keys() == batch[-1]["groups"].keys()
    groups = checked["groups"]
    assert sum(v["next_sources"].get("in_flight", 0) for v in groups.values()) == 464
    assert (
        sum(v["strict_next_sources"].get("in_flight", 0) for v in groups.values())
        == 438
    )
    assert sum(v["origins"].get("repeat_hit", 0) for v in groups.values()) == 53
    assert (
        sum(
            v["origins"].get("repeat_after_aligned_under_30", 0)
            for v in groups.values()
        )
        == 53
    )
    assert sum(v["origins"].get("repeat_hit_under_30", 0) for v in groups.values()) == 0
    assert [
        groups[f"R-{ms}"]["origins"]["repeat_without_paired_A"] for ms in (40, 75)
    ] == [0, 4]
    r = groups["R-40"]["origins"]
    assert r["multiple_errors"] == r["repeat_then_cache"] == 21
    assert r["wrong_repeat_direct"] == 62 and r["wrong_repeat_cached"] == 39
    for key, v in checked["groups"].items():
        o = v["origins"]
        assert (
            o["wrong"]
            == o["wrong_delivered_started_early"]
            == o["wrong_delivered_opposite"]
        )
        assert set(v["next_sources"]) == {"in_flight"}
        totals = batch[-1]["groups"][key]
        counts = list(v["before_30_ms"].values())
        assert counts == sorted(counts, reverse=True)
        assert counts[-1] == totals["strict"]["consumed"]["under_30_ms"]
        assert counts[0] == v["first_capture_return"]["under_30_ms"]
        assert (
            v["retained_second_delay"]["n"]
            == sum(v["next_sources"].values())
            == sum(v["retained_outcomes"].values())
            == totals["shadow"]["one_more"]["second_retained"]
        )
        assert sum(v["strict_next_sources"].values()) == v["retained_outcomes"].get(
            "strict", 0
        )


def test_registered_result_and_failed_proposal_requirement(batch):
    _, _, result = batch
    d = result["decision"]
    assert d["preferred_comparison"] == "A" and not d["default_changed"]
    assert {k for k, v in d["criteria"].items() if not v} == {"wrong_proposals"}
    assert d["net_strict"] == [7, 17] and d["net_under_30_ms"] == [6, -3]
    assert d["net_wrong_proposals"] == [23, -5] and d["max_extra_reader"] == [8, 8]
    assert d["net_by_seed"] == {"7650": 8, "7654": 6, "7658": 10}
    assert (
        result["cpu_reader"]["predictions"]
        == result["cpu_reader"]["search_cell_exact"]
        == 1465
    )
    assert not result["per_channel"]["different_windows"]
    assert result["per_channel"]["decision"] == d
    assert result["per_channel"]["pairs"] == result["pairs"]
    g = result["groups"]
    assert sum(v["strict"]["consumed"]["n"] for v in g.values()) == 675
    assert sum(v["in_window_wrong"] for v in g.values()) == 729
    assert sum(v["wakes"] for v in g.values()) == 12190
    assert sum(v["busy"] for v in g.values()) == 768
    for ms in (40, 75):
        costs = result["pairs"][str(ms)]["R-A"]["cost"]["paired_requests"]
        assert [c["reader"] for c in costs] == [8] * 12
        assert g[f"A-{ms}"]["shadow"]["one_more"]["wrong"] == 0
        assert g[f"R-{ms}"]["strict"]["consumed"]["n"] == 96


@pytest.mark.parametrize(
    "start,end,kind",
    [
        (5, 10, "returned"),
        (5, 11, "in_flight"),
        (10, 11, "same_instant"),
        (11, 12, "started_later"),
    ],
)
def test_source_time_is_relative_to_first_proposal_not_next_read(start, end, kind):
    r = {
        "windows": [{"ack": 4}],
        "captures": [{}, {"start": start, "end": end}],
        "subscription": {
            "wakes": [
                {"seq": 1, "decision": {"at": 10}},
                {"seq": 2, "source": 2, "decision": {"at": 15}},
            ]
        },
    }
    d = {
        "policies": {
            "retain": {"seq": 1, "ns": 6_000_000},
            "one_more": {
                "second": True,
                "seq": 2,
                "source": 2,
                "ns": 11_000_000,
                "label": "strict",
            },
        }
    }
    assert deadline.second_source(r, 0, d) == {
        "status": kind,
        "start_ns": (start - 10) * 1_000_000,
        "end_ns": (end - 10) * 1_000_000,
        "delay_ns": 5_000_000,
        "label": "strict",
    }
    d["policies"]["one_more"]["source"] = 1
    with pytest.raises(ValueError, match="cached"):
        deadline.second_source(r, 0, d)
    d["policies"]["one_more"].update(seq=3, source=3)
    with pytest.raises(ValueError, match="intervening"):
        deadline.second_source(r, 0, d)


def test_deadline_requires_a_new_source_and_full_coverage():
    r = {
        "windows": [{"ack": 10, "until": 51, "state": 0}],
        "expected_centers": [[48, 48]],
        "captures": [
            {"seq": 1, "start": 9.99, "end": 21, "rgb": "a"},
            {"seq": 2, "start": 21, "end": 30, "rgb": "b"},
            {"seq": 3, "start": 30, "end": 40, "rgb": "a"},
        ],
        "readings": [
            {"seq": 1, "reason": "normal"},
            {"seq": 2, "reason": "normal"},
            {"seq": 3, "reason": "cache"},
        ],
    }
    event = {
        "index": 0,
        "strict_publish_ns": None,
        "strict_downstream": {"observed": None, "retrieved": None, "consumed": None},
    }
    sites = {"a": {"state": 0}, "b": {"state": 1}}
    d = deadline.first_delays(r, sites, 0, event)
    assert d["capture"] == deadline.LIMIT
    assert all(t is None for k, t in d.items() if k != "capture")
    event["strict_publish_ns"] = 29_000_000
    with pytest.raises(ValueError, match="reversed"):
        deadline.first_delays(r, sites, 0, event)
    r["windows"][0]["until"] = 40
    with pytest.raises(ValueError, match="30 ms"):
        deadline.first_delays(r, sites, 0, event)


def test_separate_local_bundle_refuses_stale_member_and_duplicate_creation(
    tmp_path, monkeypatch
):
    key = "a" * 64
    path = tmp_path / "images" / (key + ".png")
    path.parent.mkdir()
    path.write_bytes(b"fixture")
    checks = []

    def checked(p, h):
        assert (p, h) == (path, key)
        checks.append(h)

    monkeypatch.setattr(replay, "verify_rgb", checked)
    rows = [{"captures": [{"rgb": key}, {"rgb": key}], "command": "</script>"}]
    stats = {"events": {}, "diagnostic": {}}

    def local(create=False):
        return replay.bundle(plan.NAME, tmp_path, rows, stats, create)

    index, n = local(True)
    assert n == 1 and checks == [key]
    assert index.read_text(encoding="utf8").count("</script>") == 1
    assert local() == (index, n)
    with pytest.raises(ValueError, match="exists"):
        local(True)
    target = tmp_path / (plan.NAME + ".zip")
    with ZipFile(target, "a") as out:
        out.writestr("unexpected.txt", b"must reject")
    with pytest.raises(ValueError, match="member"):
        local()
    index.write_bytes(b"modified")
    with pytest.raises(ValueError, match="changed"):
        local()
    assert index.read_bytes() == b"modified"
