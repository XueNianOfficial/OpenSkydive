"""Synthetic latency, pairing and abstention controls for the frozen pulse06 rule."""

from collections import Counter
from copy import deepcopy

import pytest

from openskydive.reencode import plan, score, shadow


def wake(seq, source, at, kind="open", xy=(16, 16)):
    return {
        "seq": seq,
        "source": source,
        "decision": {
            "at": at,
            "kind": kind,
            "xy": list(xy) if kind != "missing" else None,
        },
    }


def captures():
    return [
        {"seq": i, "start": 10 * i - 9, "end": 10 * i, "rgb": str(i)}
        for i in range(1, 5)
    ]


@pytest.mark.parametrize("clock,expected", [(19.999999, 0), (20, 1), (20.000001, 1)])
def test_newer_return_even_at_same_nanosecond_is_stale(clock, expected):
    reads = [wake(1, 1, clock), wake(2, 2, 21)]
    a = shadow.sequence(captures(), reads)
    assert a[0]["retain"] == 0
    assert a[0]["reject"] == (None if expected else 0)
    assert a[0]["one_more"] == expected


@pytest.mark.parametrize("case", ["missing", "page", "cache", "newer", "end"])
def test_only_next_actual_read_can_rescue_an_expired_first_proposal(case):
    first, second, latest = wake(2, 1, 21), wake(3, 3, 32), wake(4, 4, 41)
    if case in ("missing", "page"):
        second["decision"]["kind"] = case
    elif case == "cache":
        second["source"] = 1
    elif case == "newer":
        second["decision"]["at"] = 40
    selected = shadow.sequence(
        captures(), [first] if case == "end" else [first, second, latest]
    )
    assert selected[0] == {"retain": 0, "reject": None, "one_more": None}
    assert (1 in selected) == (case not in ("end", "missing"))


def test_fresh_page_does_not_justify_a_retry_and_missing_is_not_an_initial_proposal():
    reads = [wake(1, 1, 11, "missing"), wake(2, 2, 22, "page"), wake(3, 3, 33)]
    result = shadow.sequence(captures(), reads)
    assert 0 not in result
    assert result[1] == {"retain": 1, "reject": None, "one_more": None}
    with pytest.raises(ValueError):
        shadow.sequence(captures(), [wake(3, 3, 29.999999)])


def proposal_example(at=31, until=40, ack=12, *, wrong=True, miss=False):
    first = wake(2, 1, 23, xy=(48, 16) if wrong else (16, 16))
    second = wake(3, 3, at)
    row = {
        "captures": captures(),
        "subscription": {"wakes": [first, second]},
        "expected_centers": [[16, 16], [48, 16]],
        "windows": [{"state": 0, "ack": ack, "until": until}],
    }
    sites = {c["rgb"]: {"state": 0} for c in row["captures"]}
    event = {
        "routes": {
            "proposals": int(ack <= 23 < until) + int(ack <= at < until),
            "wrong": [{"ns": (23 - ack) * 1_000_000}]
            if wrong and ack <= 23 < until
            else [],
        },
        "strict_downstream": {
            "consumed": None if miss else {"source": 3, "ns": round((at - ack) * 1e6)}
        },
    }
    ledger = [{"returned": 3, "repeat": True}]
    return shadow.select(row, sites, [event], ledger)


@pytest.mark.parametrize(
    "until,label",
    [
        (30, "late"),
        (31, "late"),
        (31.000001, "aligned_non_strict"),
        (31.000002, "strict"),
    ],
)
def test_rescued_read_retains_the_original_window_and_one_ns_margin(until, label):
    trace = proposal_example(until=until, miss=label != "strict")
    w = trace["windows"][0]
    assert w["policies"]["retain"]["label"] == "wrong"
    assert w["policies"]["reject"]["label"] == "abstain"
    assert w["policies"]["one_more"]["label"] == label
    assert w["policies"]["one_more"]["second"]
    assert w["strict_after_wrong"] == w["strict_from_repeat"] == (label == "strict")
    assert not w["strict_after_aligned"]


def test_already_aligned_and_absent_are_separate_outcomes():
    first = proposal_example(wrong=False)
    second = proposal_example(until=21, miss=True)
    stats = shadow.summary([first, second])
    assert stats["windows"] == 2
    assert stats["repeat_after_aligned"] == stats["strict_from_repeat"] == 1
    assert stats["strict_after_wrong"] == 0
    assert stats["retain"]["aligned_non_strict"] == 1
    assert stats["one_more"]["strict"] == stats["one_more"]["strict_under_30_ms"] == 1
    assert stats["reject"]["abstain"] == 1
    for name in shadow.POLICIES:
        assert stats[name]["absent"] == 1
        assert sum(stats[name][label] for label in shadow.LABELS) == 2


def test_threshold_exclusive_even_with_a_later_valid_localization():
    trace = proposal_example(ack=2)
    outcome = trace["windows"][0]["policies"]["one_more"]
    assert shadow.summary([trace])["one_more"]["strict_under_30_ms"] == 1
    outcome["ns"] = 30_000_000
    assert shadow.summary([trace])["one_more"]["strict_under_30_ms"] == 0


def request(row, n):
    return {
        **row,
        "decoding": [
            {"start": 1, "prefixes": [[4, "p"]], "published": [[5, "A"]], "end": 70}
        ],
        "timings": {"reader": [{"cuda_ms": 0.4}] * n},
        "readings": [{"reason": "normal", "start": 10, "end": 11}] * n,
    }


def event(i, lag, gap):
    return {
        "index": i,
        "busy": True,
        "exposure_ns": 40_000_000 + gap,
        "strict_downstream": {"consumed": None if lag is None else {"ns": lag}},
    }


def paired_fixture():
    left, right, events = {}, {}, {}
    for r in plan.design():
        if r["arm"] not in ("A", "R") or r["duration_ms"] != 40:
            continue
        is_a = r["arm"] == "A"
        key = r["seed"], r["pair"]
        if is_a:
            left[key] = request(r, 10)
        else:
            right[key] = request(r, 19 if (7650, 0) == key else 17)
        lags = (
            [30_000_000, None, 15_000_000, None]
            if is_a
            else [29_999_999, 20_000_000, None, None]
        )
        events[r["run"]] = [
            event(i, lag, 0 if is_a else 1_500_000 + i % 2)
            for i, lag in enumerate(lags * 2)
        ]
    return left, right, events


def test_matched_sensitivity_and_per_request_cost_are_not_reweighted():
    result = score.paired(*paired_fixture())
    all_pairs = result["all"]
    assert all_pairs["pairs"] == 96 and all_pairs["both_measured"] == 24
    assert all_pairs["hits"] == {
        "both": 24,
        "left_only": 24,
        "right_only": 24,
        "neither": 24,
        "net": 0,
    }
    assert all_pairs["under_30_ms"] == {
        "both": 0,
        "left_only": 24,
        "right_only": 48,
        "neither": 24,
        "net": 24,
    }
    assert all_pairs["median_right_minus_left_ms"] == -0.000001
    assert result["matched"]["pairs"] == len(result["excluded"]) == 48
    assert result["matched"]["hits"]["net"] == -24
    assert {x["gap_ns"] for x in result["excluded"]} == {1_500_001}
    assert {g["pairs"] for g in result["by_seed"].values()} == {32}
    assert {g["pairs"] for g in result["by_order"].values()} == {48}
    cost = result["cost"]
    assert cost["max_extra_reader"] == 9 and cost["median"]["reader"] == 7
    assert cost["median"]["reader_cuda_ns"] == 2_800_000
    assert cost["median"]["reader_host_ns"] == 7_000_000
    assert Counter(d["reader"] for d in cost["paired_requests"]) == {7: 11, 9: 1}


@pytest.mark.parametrize("case", ["missing", "duplicate", "order", "position"])
def test_incomplete_or_reordered_blocks_fail_closed(case):
    a, r, events = paired_fixture()
    trial = r[7650, 0]
    e = events[trial["run"]]
    if case == "missing":
        del a[7650, 0]
    elif case == "duplicate":
        e[0] = e[1]
    elif case == "order":
        e.reverse()
    else:
        trial["position"] = a[7650, 0]["position"]
    with pytest.raises(ValueError):
        score.paired(a, r, events)


def decision_input():
    groups = {f"{a}-{d}": {"in_window_wrong": 4} for a in plan.ARMS for d in (40, 75)}
    primary = {
        "all": {"hits": {"net": 5}, "under_30_ms": {"net": -4}},
        "by_seed": {
            str(seed): {"hits": {"net": n}}
            for seed, n in zip(plan.SEEDS, (3, 2, 0), strict=True)
        },
        "cost": {"max_extra_reader": 8},
    }
    return groups, {
        ms: {f"{a}-A": deepcopy(primary) for a in ("R", "S", "F")}
        for ms in ("40", "75")
    }


@pytest.mark.parametrize(
    "criterion",
    (
        "no_loss",
        "combined_gain",
        "layout_gains",
        "under_30_ms",
        "wrong_proposals",
        "extra_reader",
    ),
)
def test_one_failure_is_enough_even_if_other_ablation_arms_pass(criterion):
    groups, pairs = decision_input()
    best = score.followup(groups, pairs)
    assert best["preferred_comparison"] == "R" and all(best["criteria"].values())
    assert not best["input_authorized"] and not best["default_changed"]
    a, b = (pairs[ms]["R-A"] for ms in ("40", "75"))
    if criterion == "no_loss":
        for item, n in zip((a, b), (-1, 11), strict=True):
            item["all"]["hits"]["net"] = n
            item["by_seed"]["7650"]["hits"]["net"] = n - 2
    elif criterion == "combined_gain":
        a["all"]["hits"]["net"] -= 1
        a["by_seed"]["7650"]["hits"]["net"] -= 1
    elif criterion == "layout_gains":
        b["by_seed"]["7650"]["hits"]["net"] = 7
        b["by_seed"]["7654"]["hits"]["net"] = -2
    elif criterion == "under_30_ms":
        a["all"]["under_30_ms"]["net"] = -5
    elif criterion == "wrong_proposals":
        groups["R-75"]["in_window_wrong"] += 1
    else:
        b["cost"]["max_extra_reader"] = 9
    fallback = score.followup(groups, pairs)
    assert fallback["preferred_comparison"] == "A"
    assert [k for k, met in fallback["criteria"].items() if not met] == [criterion]
