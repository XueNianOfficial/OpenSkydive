"""Causality, opportunity accounting and reproduction of one extra response."""

import gzip
from collections import Counter

import numpy as np
import pytest

from openskydive.flow import activation as act
from openskydive.flow import renew
from openskydive.flow import renew_latency as latency


def example():
    # The second drawing is newer but predates the first delivery. The
    # third drawing is simultaneous with the initial delivery.
    frames = np.zeros((1, 5, 12), np.float32)
    frames[0, 0, 11] = 1
    frames[0, :, 0] = 1
    times = np.array([[0, 18000, 24000, 34000, -1]])
    sources = np.array([[-1, 0, 16000, 18000, -1]])
    actions = np.array([[0, 0, 1, 1, 0]])
    return frames, times, sources, actions


def test_single_extra_despite_older_inflight_source_and_inclusive_limit():
    f, t, s, a = example()
    assert not renew.propose(f, t, s, a, "first")[0]
    assert renew.propose(f, t, s, a, "next16") == (
        [[0, 0, 24000, 16000, 1]],
        dict_from(1),
    )
    assert renew.propose(f, t, s, a, "post16") == (
        [[0, 0, 34000, 18000, 1]],
        dict_from(0),
    )
    t[0, 3] += 1
    assert not renew.propose(f, t, s, a, "post16")[0]
    assert renew.propose(f, t, s, a, "post32")[0]
    a[0, 2] = 0
    assert not renew.propose(f, t, s, a, "next")[0]
    assert renew.propose(f, t, s, a, "all")[0]


def dict_from(early):
    return {"initial": 1, "extra": 1, "drawn_before_initial_delivery": early}


def test_duplicate_source_does_not_spend_retry_and_revision_supersedes():
    f, t, s, a = example()
    s[0, 2] = s[0, 1]
    assert renew.propose(f, t, s, a, "next")[0] == [[0, 0, 34000, 18000, 1]]
    f[0, 3, 10] = 1
    for mode in renew.EXTRA:
        assert renew.propose(f, t, s, a, mode)[0] == []


def test_proposal_prefix_does_not_depend_on_suffix():
    f, t, s, a = example()
    a[0, 1] = 1
    for mode in renew.EXTRA:
        whole = renew.propose(f, t, s, a, mode)
        assert whole == renew.propose(f[:, :2], t[:, :2], s[:, :2], a[:, :2], mode)
        assert whole[0] == [[0, 0, 18000, 0, 1]]


def test_delivery_floor_order_and_30ms_boundary():
    x = np.zeros((1, 3, 12), np.float32)
    x[0, 0, 11] = 1
    y = np.ones((1, 3), dtype=int)
    assert renew.ceiling(x, y, [[(0, 22000)]], 0)["feasible"] == 1
    assert renew.ceiling(x, y, [[(0, 22001)]], 0)["no_delivery"] == 1
    y[0, 1] = 0
    assert renew.ceiling(x, y, [[(0, 22000)]], 0)["no_joint_visibility"] == 1
    track = [[(10000, 11000), (500, 12000)]]
    assert latency.accelerate(track, 4000) == [[(500, 8000), (10000, 10000)]]
    for d in (-1, 0.5, False):
        with pytest.raises(ValueError):
            latency.accelerate(track, d)


def test_frozen_replay_matches_independent_first_seed_controls():
    path = renew.BASE.with_name("renew.json.gz")
    data = renew.run()
    assert act.encode(data) == gzip.decompress(path.read_bytes())
    expected = {
        "first": (46, 3, 0, 2),
        "next16": (59, 7, 0, 2),
        "next32": (149, 19, 4, 3),
        "next": (156, 20, 4, 3),
        "post32": (87, 14, 0, 5),
        "all": (1055, 188, 30, 125),
    }
    for run in data["runs"]:
        totals = dict(renew.totals(run["groups"]))
        for arm, values in expected.items():
            assert (
                tuple(
                    totals[arm]["dispatch_" + k]
                    for k in ("correct", "false_actions", "cancelled", "within_30ms")
                )
                == values
            )
        assert totals["post16"] == totals["first"]
        assert (
            totals["next16"]["drawn_before_initial_delivery"]
            == totals["next16"]["extra"]
            == 869
        )
    bound = sum((Counter(v["0"]) for v in data["bounds"].values()), Counter())
    assert bound == {
        "opportunities": 1371,
        "no_delivery": 1223,
        "no_joint_visibility": 23,
        "feasible": 125,
    }


def test_reject_noncanonical_or_malformed_action_bytes():
    f, t, s, _ = example()
    for code in ("0000", "00000005", "00 000000", "0000000000"):
        with pytest.raises(ValueError):
            latency.predict((f, t, s), None, [code])


def test_same_score_cannot_substitute_a_stale_or_nonexistent_source():
    x = np.zeros((1, 4, 12), np.float32)
    x[0, 0, 11] = 1
    y = np.array([[0, 1, 1, 1]])
    stream = [[(0, 24000), (16000, 24000)]]
    for s in (0, 17000):
        with pytest.raises(ValueError, match="supporting source"):
            latency.witnessed(x, y, stream, [[0, 0, 24000, s, 1]])
    assert latency.witnessed(x, y, stream, [[0, 0, 24000, 16000, 1]]) == {(0, 0)}


def test_per_window_witnesses_saturate_these_clocks_only():
    saved = act.load(latency.BASE.with_name("renew_latency.json.gz"))
    data = latency.run(saved)
    bounds = act.load(latency.BASE)["bounds"]
    for trial in data["runs"]:
        rows = [latency.totals(trial, d) for d in renew.REDUCTIONS]
        assert [r["within_30ms"] for r in rows] == [125, 280, 488, 618, 708]
        assert [r["false_actions"] for r in rows] == [188, 188, 202, 192, 164]
        # Every success has its own witness and each window counts once.
        for key, row in trial["groups"].items():
            group, cut = key.rsplit("/", 1)
            assert row["metrics"]["within_30ms"] == bounds[group][cut].get(
                "feasible", 0
            )


def test_clock_only_sensitivity_no_policy_replay():
    schedules = latency.delivery.schedules()
    experiments = [
        (540, 0, 147),
        (-540, 0, 110),
        (16000, 1000, 708),
        (16000, 4000, 703),
        (16000, 8000, 629),
    ]
    for cut, floor, expected in experiments:
        total = sum(
            renew.ceiling(x, y, tracks, cut, floor=floor).get("feasible", 0)
            for _, x, y in latency.delivery.worlds()
            for tracks in schedules.values()
        )
        assert total == expected
