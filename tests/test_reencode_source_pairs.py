"""Independent Pulse source-pair replay, provenance checks and counterexamples."""

import gzip
import hashlib
import json
from copy import deepcopy
from dataclasses import replace
from decimal import Decimal
from itertools import pairwise

import pytest

from openskydive.reencode import source_pairs as sp


def read(seq, source=None, *, goal="A", kind="open", xy=(16, 16), gen=0):
    source = seq if source is None else source
    return sp.Read(seq, source, gen, source != seq, goal, kind, xy)


def test_matching_caches_do_not_seed_or_confirm_a_pair_and_support_slides():
    stream = [read(3, 1), read(4), read(6, 4), read(7), read(9)]
    assert list(sp.filter_reads(stream)) == [
        (3, False, None),
        (4, True, None),
        (6, False, None),
        (7, True, 4),
        (9, True, 7),
    ]
    assert list(sp.filter_reads([read(10)])) == [(10, True, None)]


@pytest.mark.parametrize(
    "change",
    [
        {"kind": "missing", "xy": None},
        {"kind": "page"},
        {"goal": "B"},
        {"gen": 1},
        {"xy": (16, 17)},
    ],
)
@pytest.mark.parametrize("cached", [False, True])
def test_any_intervening_conflict_invalidates_the_anchor(change, cached):
    mid = read(2, 1 if cached else 2, **change)
    retained = list(sp.filter_reads([read(1), mid, read(3), read(4)]))
    assert retained[-2:] == [(3, True, None), (4, True, 3)]
    assert all(anchor is None for _, _, anchor in retained[:-1])
    assert any(seq == 2 for seq, _, _ in retained) == (mid.kind != "missing")


def test_confirmation_can_be_decided_without_future_reads_or_hidden_metadata():
    def stream():
        yield read(1)
        yield read(2)
        raise AssertionError("read beyond prefix")

    decisions = sp.filter_reads(stream())
    assert next(decisions) == (1, True, None)
    assert next(decisions) == (2, True, 1)
    assert set(sp.Read.__slots__) == {
        "seq",
        "source",
        "generation",
        "cached",
        "goal",
        "kind",
        "xy",
    }


@pytest.mark.parametrize(
    "invalid",
    [
        [read(0)],
        [read(True)],
        [read(1, 2)],
        [read(2), read(2)],
        [read(3), read(2)],
        [read(1, xy=None)],
        [read(1, gen=True), read(2, gen=1)],
        [read(1, gen=0), read(2, gen=0.0)],
        [read(1, gen=-1)],
        [read(1, goal=" ")],
        [read(1, xy=(True, 1)), read(2, xy=(1, 1))],
        [replace(read(1), cached=True)],
        [replace(read(2, 1), cached=False)],
    ],
)
def test_malformed_evidence_cannot_confirm(invalid):
    with pytest.raises(ValueError):
        list(sp.filter_reads(invalid))


@pytest.mark.parametrize(
    "bad",
    [
        True,
        0.1,
        Decimal("0.0000001"),
        Decimal("Infinity"),
        Decimal("12345678.123456000000000000000000001"),
    ],
)
def test_invalid_millisecond_clock_fails_closed(bad):
    with pytest.raises(ValueError):
        sp.ns(bad)


def event(seq, start, at, state=1):
    return {
        "seq": seq,
        "source": seq,
        "start": start,
        "delivery_start": start,
        "source_state": state,
        "delivered_state": state,
        "xy": [16, 16],
        "at": at,
    }


@pytest.mark.parametrize(
    "tick,expected",
    [
        (9, "absent"),
        (10, "strict"),
        (18, "strict"),
        (19, "aligned_non_strict"),
        (20, "absent"),
    ],
)
def test_half_open_window_and_strict_one_ns_margin(tick, expected):
    old = event(1, 0, 8)
    current = event(2, min(tick, 10), tick)
    keep = list(sp.filter_reads([read(1), read(2)]))
    w = sp.score_window(
        {1: old, 2: current},
        keep,
        {1: "x", 2: "x"},
        {"ack": Decimal("0.000010"), "until": Decimal("0.000020"), "state": 1},
        [[96, 96], [32, 32]],
    )
    if expected == "absent":
        assert w["first"]["pair"] is None and not w["events"]
    else:
        assert w["first"]["pair"] == 2
        assert w["events"][0]["label"] == expected
        # The first source predates the scoring window. It was never reset.
        assert not w["events"][0]["support"]["strict_here"]


def test_position_tolerance_and_two_independent_clocks():
    e = event(3, 10, 22)
    assert sp.classify(e, 10, 30, 1, [32, 32]) == "strict"
    assert sp.classify(e, 10, 30, 1, [33, 32]) == "wrong"
    for field, bad in (
        ("start", 9),
        ("delivery_start", 9),
        ("source_state", 0),
        ("delivered_state", 0),
    ):
        result = sp.classify({**e, field: bad}, 10, 30, 1, [32, 32])
        assert result == "aligned_non_strict"


def test_identical_read_stream_can_support_a_stale_or_a_current_decision():
    events = {1: event(1, 1, 3), 2: event(2, 4, 6)}
    keep = list(sp.filter_reads([read(1), read(2)]))
    results = []
    for state in (0, 1):
        window = {"ack": 0, "until": 1, "state": state}
        w = sp.score_window(
            events, keep, {1: "same", 2: "same"}, window, [[96, 96], [16, 16]]
        )
        assert w["first"] == {"raw": 1, "single": 1, "pair": 2}
        results.append(w["events"][-1]["label"])
    assert results == ["wrong", "strict"]


def test_timely_means_strict_and_less_than_30_ms():
    stamp = 123_456_789
    on_edge = {"label": "strict", "at": stamp + 30_000_000}
    assert not sp.timely(on_edge, stamp)
    assert sp.timely(on_edge, stamp + 1)
    assert not sp.timely(on_edge, on_edge["at"] + 1)
    assert not sp.timely({**on_edge, "label": "aligned_non_strict"}, stamp + 1)


@pytest.fixture(scope="module")
def sample():
    with gzip.open(sp.RESEARCH / "transient/pulse06.jsonl.gz") as f:
        meta = json.loads(next(f))
        r = json.loads(next(f), parse_float=Decimal)
    return r, {k: v["state"] for k, v in meta["pixels"][str(r["seed"])].items()}


@pytest.mark.parametrize(
    "mutation",
    [
        "read_cursor",
        "published_count",
        "wake_generation",
        "origin_cache",
        "decision_xy",
        "clock",
        "delivery_start",
        "source_pub",
        "tail",
    ],
)
def test_audit_detects_wrong_source_route_clock_or_coverage(sample, mutation):
    r, pixels = deepcopy(sample)
    sub = r["subscription"]
    w = sub["wakes"][0]
    assert w["source"] != w["seq"]
    if mutation == "read_cursor":
        w["read"]["cursor"] -= 1
    elif mutation == "published_count":
        w["published_count"] += 1
    elif mutation == "wake_generation":
        w["generation"] += 1
    elif mutation == "origin_cache":
        r["readings"][0]["reason"] = "cache"
    elif mutation == "decision_xy":
        w["decision"]["xy"][1] += 1
    elif mutation == "clock":
        w["decision"]["at"] = w["read"]["start"] - 1
    elif mutation == "delivery_start":
        c = r["captures"][w["seq"] - 1]
        c["start"] = c["end"] + 1
    elif mutation == "source_pub":
        r["publications"][0]["fresh_generation"] = 1
    else:
        sub["tail"].append(w["seq"])
    with pytest.raises(ValueError):
        sp.timeline(r, pixels)


@pytest.mark.parametrize(
    "mutation",
    [
        "after",
        "subscription_generation",
        "boolean_generation",
        "cache_clock",
        "duplicate_capture",
        "duplicate_reading",
        "published_during_close",
        "listener",
        "notification",
        "duplicate_notice",
        "out_of_order_publications",
        "invalid_last_seq",
        "missing_listener",
        "missing_cache_reading",
        "closing_before_stop",
    ],
)
def test_causal_boundaries_include_the_delivery_and_listener(sample, mutation):
    row, pixels = deepcopy(sample)
    sub = row["subscription"]
    wake = sub["wakes"][0]
    assert wake["seq"] == 17 and wake["source"] == 1
    if mutation == "after":
        wake["read"]["after"] = row["captures"][0]["start"] + 1
    elif mutation == "subscription_generation":
        sub["generation"] = 1
    elif mutation == "boolean_generation":
        wake["generation"] = False
    elif mutation == "cache_clock":
        row["readings"][16]["end"] = wake["read"]["end"] + 1
    elif mutation == "duplicate_capture":
        row["captures"].append(row["captures"][-1])
    elif mutation == "duplicate_reading":
        row["readings"].append(row["readings"][-1])
    elif mutation == "published_during_close":
        row["publications"][16]["closing"] = True
    elif mutation == "listener":
        sub["listener_start"] = wake["observed_at"] + 1
    elif mutation == "notification":
        sub["notifications"][0]["at"] = wake["observed_at"] + 1
    elif mutation == "duplicate_notice":
        sub["notifications"].append(sub["notifications"][-1])
    elif mutation == "out_of_order_publications":
        row["publications"][1]["published_at"] = 0
    elif mutation == "invalid_last_seq":
        sub["last_seq"] -= 1
    elif mutation == "closing_before_stop":
        sub["closing_at"] = sub["stop"] - 1
    elif mutation == "missing_listener":
        sub.pop("listener_start")
    else:
        row["readings"].pop(16)
    error = "missing timeline evidence" if mutation.startswith("missing") else None
    with pytest.raises(ValueError, match=error):
        sp.timeline(row, pixels)


def test_unpublished_close_record_never_extends_a_subscription(sample):
    row, pixels = deepcopy(sample)
    expected = sp.timeline(row, pixels)
    last = row["publications"][-1]
    row["publications"].append(
        {**last, "seq": last["seq"] + 1, "status": "discarded", "closing": True}
    )
    assert sp.timeline(row, pixels) == expected


@pytest.mark.parametrize("mutation", ["duplicate", "empty", "post_stop", "boolean"])
def test_windows_cannot_double_count_or_escape_the_subscription(sample, mutation):
    row, _ = deepcopy(sample)
    windows = row["windows"]
    if mutation == "duplicate":
        windows[1] = windows[0]
    elif mutation == "empty":
        windows[0]["until"] = windows[0]["ack"]
    elif mutation == "post_stop":
        windows[-1]["until"] = row["subscription"]["stop"] + 1
    else:
        windows[0]["state"] = True
    with pytest.raises(ValueError, match="exposure"):
        sp._windows(row)


def test_unreliable_pixel_template_or_claim_is_not_an_oracle():
    good = [[0, 200_000], [3, 200_000]]
    assert sp.pixel_state({"site_l1_sums": good, "state": 0}) == 0
    with pytest.raises(ValueError):
        sp.pixel_state({"site_l1_sums": good, "state": False})
    with pytest.raises(ValueError):
        sp.pixel_state({"site_l1_sums": good, "state": 1})
    with pytest.raises(ValueError):
        sp.pixel_state({"site_l1_sums": [good[0], [2, 4]], "state": 0})


@pytest.fixture(scope="module")
def report():
    return sp.study()


def test_full_rebuild_and_archive_integrity(report, tmp_path):
    sp.verify(report)
    assert report["post_hoc"]
    assert not report["input_authorized"] and not report["default_changed"]
    bad = tmp_path / "tampered.gz"
    bad.write_bytes(gzip.compress(sp.canonical({**report, "post_hoc": 1})))
    with pytest.raises(ValueError, match="replay mismatch"):
        sp.verify(report, bad)


def test_pinned_input_has_no_fallback(tmp_path, monkeypatch):
    target = tmp_path / "transient"
    target.mkdir()
    (target / "pulse06.jsonl.gz").write_bytes(b"different")
    monkeypatch.setattr(sp, "RESEARCH", tmp_path)
    with pytest.raises(ValueError, match="unexpected public archive"):
        list(sp.load("pulse06"))


def test_all_window_hits_and_wrong_origins_match_the_two_independent_reports(report):
    # Only tests read the upstream scores, after the independent replay is built.
    cases = {r["run"]: r for r in report["runs"]}
    totals = {}
    for batch, pin in (
        ("pulse05", "cdd394cdd60537ac9dd243eb3f09c2d0eb635e2ade2a870ba89c93f204c49a38"),
        ("pulse06", "ac8a871570328258700966223dfd36c553bf5b9ea8ee4b214cdc9b00d46e9344"),
    ):
        data = (sp.RESEARCH / "transient" / f"{batch}.json").read_bytes()
        assert hashlib.sha256(data).hexdigest() == pin
        parsed = json.loads(data)
        assert parsed["archive_sha256"] == report["raw_sha256"][batch]
        windows = hits = errors = 0
        for run, upstream in parsed["events"].items():
            if "routes" not in upstream[0]:
                continue
            rebuilt = cases.pop(run)
            for w, old in zip(rebuilt["windows"], upstream, strict=True):
                windows += 1
                ack = w["ack"]
                assert w["until"] - ack == old["exposure_ns"]
                assert len(w["events"]) == old["routes"]["proposals"]
                expected = old["strict_downstream"]["consumed"]
                found = next((e for e in w["events"] if e["label"] == "strict"), None)
                if expected is None:
                    assert w["first_strict"] is None and found is None
                else:
                    hits += 1
                    assert w["first_strict"] == found["seq"] == expected["seq"]
                    assert found["source"] == expected["source"]
                    assert found["at"] - ack == expected["ns"]
                wrong = [e for e in w["events"] if e["label"] == "wrong"]
                for e, err in zip(wrong, old["routes"]["wrong"], strict=True):
                    errors += 1
                    assert e["seq"] == err["seq"] and e["source"] == err["source"]
                    assert e["xy"] == err["xy"]
                    assert e["at"] - ack == err["ns"]
                    assert e["start"] - ack == err["source_start_ns"]
                    assert e["end"] - ack == err["source_end_ns"]
        totals[batch] = windows, hits, errors
    assert not cases
    assert totals == {"pulse05": (192, 140, 170), "pulse06": (768, 675, 729)}


def test_adjacent_direct_read_join_reconstructs_first_pairs_independently(report):
    # All archived decisions are open and cached routes agree with their source.
    # A second implementation can therefore join adjacent direct reads offline.
    cases = {r["run"]: r for r in report["runs"]}
    for name in sp.PINS:
        with gzip.open(sp.RESEARCH / "transient" / f"{name}.jsonl.gz") as f:
            next(f)
            for line in f:
                row = json.loads(line, parse_float=Decimal)
                if row["role"] != "C":
                    continue
                rebuilt = cases.pop(row["run"])
                wakes = row["subscription"]["wakes"]
                assert all(q["decision"]["kind"] == "open" for q in wakes)
                direct = [q for q in wakes if q["seq"] == q["source"]]
                pairs = {
                    b["seq"]: a["seq"]
                    for a, b in pairwise(direct)
                    if a["decision"]["xy"] == b["decision"]["xy"]
                    and a["decision"]["goal"] == b["decision"]["goal"]
                    and a["generation"] == b["generation"]
                    and a["seq"] < b["seq"]
                }
                assert len(pairs) == rebuilt["stream"]["pair"]
                for w, old in zip(rebuilt["windows"], row["windows"], strict=True):
                    inside = [
                        q["seq"]
                        for q in direct
                        if old["ack"] <= q["decision"]["at"] < old["until"]
                    ]
                    first = next((k for k in inside if k in pairs), None)
                    assert w["first"]["pair"] == first
                    assert w["first"]["single"] == next(iter(inside), None)
                    for e in w["events"]:
                        prior = e["support"]
                        assert (prior and prior["seq"]) == pairs.get(e["seq"])
    assert not cases


def test_paired_negative_result_and_exhaustive_denominators(report):
    all_runs = report["total"]
    assert all_runs["stream"] == {"raw": 15196, "single": 1529, "pair": 449, "tail": 1}
    c = all_runs["context"]
    assert (c["windows"], c["proposals"], c["wrong"]) == (960, 2959, 899)
    assert c["any_strict"] == 815 and c["any_strict_under_30_ms"] == 312
    assert c["wrong_opposite_source"] == 899
    assert (c["wrong_ended_before"], c["wrong_straddling"]) == (787, 112)
    assert c["pair_same_rgb"] == 393 and c["pair_both_strict"] == 160
    assert (c["pair_wrong_ended_before"], c["pair_wrong_straddling"]) == (90, 98)
    for m, values in (
        ("raw", (31, 104, 822, 3, 23)),
        ("single", (607, 109, 227, 17, 280)),
        ("pair", (205, 0, 188, 567, 0)),
    ):
        keys = (*sp.LABELS, "strict_under_30_ms")
        assert tuple(all_runs["first"][m][k] for k in keys) == values
    assert len(report["groups"]) == 12
    for name, g in report["groups"].items():
        n = 48 if name.startswith("pulse05") else 96
        assert g["context"]["windows"] == n
        assert sum(g["single_to_pair"].values()) == n
        for mode in sp.MODES:
            assert sum(g["first"][mode][k] for k in sp.LABELS) == n
        assert g["first"]["pair"]["strict_under_30_ms"] == 0
        assert g["first"]["single"]["strict_under_30_ms"] > 0
    transition = all_runs["single_to_pair"]
    assert transition["wrong->absent"] == 39
    assert transition["wrong->wrong"] == 188
    assert transition["strict->absent"] == 447
    assert transition["aligned_non_strict->strict"] == 45


def test_two_actual_post_ack_decisions_can_both_show_the_old_state(report):
    case = next(r for r in report["runs"] if r["run"] == "r49-F")
    w = case["windows"][5]
    event = next(e for e in w["events"] if e["seq"] == w["first"]["pair"])
    prior = event["support"]
    assert event["label"] == "wrong" and prior["same_rgb"]
    assert prior["source"] == 39 and event["source"] == 40
    assert prior["end"] < w["ack"] and event["start"] < w["ack"] < event["end"]
    assert prior["at"] - w["ack"] == 1_172_000
    assert event["at"] - w["ack"] == 18_102_800
    assert prior["source_state"] == event["source_state"] == 1 - w["state"]
    assert report["total"]["context"]["pair_wrong_prior_at_in_window"] == 1


def test_first_pair_clock_and_timely_single_losses(report):
    lost = delayed = wrong_then_strict = 0
    lag = {"strict": [], "wrong": []}
    for run in report["runs"]:
        for w in run["windows"]:
            by_seq = {e["seq"]: e for e in w["events"]}
            single = by_seq.get(w["first"]["single"])
            pair = by_seq.get(w["first"]["pair"])
            if single and sp.timely(single, w["ack"]):
                if pair:
                    assert pair["label"] == "strict"
                    delayed += 1
                else:
                    lost += 1
            if pair:
                lag[pair["label"]].append(pair["at"] - w["ack"])
                if pair["label"] == "wrong":
                    assert pair["support"]["source_state"] == 1 - w["state"]
                    if w["first_strict"] is not None:
                        assert by_seq[w["first_strict"]]["at"] > pair["at"]
                        wrong_then_strict += 1
    assert (lost, delayed, wrong_then_strict) == (204, 76, 149)
    assert (min(lag["strict"]), max(lag["strict"])) == (34_010_900, 75_263_400)
    assert sum(t < 30_000_000 for t in lag["wrong"]) == 174


def test_same_read_prefix_and_same_grids_can_lead_to_opposite_outcomes(report):
    diagnostic = report["exploratory_pair_prefixes"]
    mixed = diagnostic["mixed"]
    assert diagnostic["distinct"] == 292
    assert len(mixed) == 6 and sum(len(c["members"]) for c in mixed) == 35
    for group in mixed:
        assert {m["label"] for m in group["members"]} == {"strict", "wrong"}
    names = {"r33-R", "r59-R"}
    group = next(c for c in mixed if names <= {m["run"] for m in c["members"]})
    assert group["prefix_length"] == 14
    # Cross-check more than the online rule sees. The public RGB digests and
    # full source grids agree for these two prefixes, but their clocks differ.
    signatures = {}
    with gzip.open(sp.RESEARCH / "transient/pulse06.jsonl.gz") as f:
        next(f)
        for line in f:
            r = json.loads(line, parse_float=Decimal)
            if r["run"] not in names:
                continue
            assert (r["seed"], r["arm"], r["duration_ms"]) == (7654, "R", 40)
            frames = {c["seq"]: c["rgb"] for c in r["captures"]}
            grids = {
                e["seq"]: (e["cells"], e["scores"])
                for e in r["readings"]
                if e["reason"] != "cache"
            }
            prefix = r["subscription"]["wakes"][:14]
            assert [w["seq"] for w in prefix] == list(range(17, 31))
            signatures[r["run"]] = [
                (
                    sp.project(w),
                    w["decision"]["score"],
                    frames[w["source"]],
                    frames[w["seq"]],
                    grids[w["source"]],
                )
                for w in prefix
            ]
    assert signatures["r33-R"] == signatures["r59-R"]
    cases = {r["run"]: r for r in report["runs"]}
    for name, index, label, at, lag in (
        ("r33-R", 0, "strict", 597_926_000, 38_647_500),
        ("r59-R", 1, "wrong", 549_671_500, 5_302_200),
    ):
        w = cases[name]["windows"][index]
        assert w["first"]["pair"] == 30
        e = next(x for x in w["events"] if x["seq"] == 30)
        assert e["support"]["seq"] == 29 and e["xy"] == [336, 272]
        assert e["label"] == label and e["at"] == at
        assert e["at"] - w["ack"] == lag
