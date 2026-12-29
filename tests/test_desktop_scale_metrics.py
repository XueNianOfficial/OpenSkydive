"""Exact small contrasts with unequal group sizes, missing locations and zero-point strata."""

import numpy as np
import pytest

from openskydive.desktop_policy.model import bytes_array
from openskydive.desktop_scale.bench import describe
from openskydive.desktop_scale.metrics import (STOP, action_metrics, cluster_draws, comparisons, hits,
                                                slices, swap_indices)
from openskydive.desktop_scale.protocol import ARMS, SCENARIOS, SEEDS, SPLITS


class Toy:
    def __init__(self, groups):
        self.groups = np.array(groups)
        self.action = np.zeros(len(self), dtype=np.int64)
        self.point = np.ones(len(self), dtype=bool)
        self.xy = np.zeros((len(self), 2))
        self.prev = np.arange(-1, len(self) - 1)
        self.steps = np.arange(len(self))
        self.history = np.zeros((len(self), 8, 4), dtype=np.float32)

    def __len__(self):
        return len(self.groups)


def test_missing_point_stop_and_class_denominators():
    data = Toy(list("aaabb"))
    data.point[-1] = False
    data.action[-1] = STOP
    y = np.array([0, 0, STOP, 0, 1])
    xy = np.array([[.05, 0], [.051, 0], [.02, 0], [np.nan, np.nan], [.02, 0]])
    all_rows = np.ones(5, dtype=bool)
    result = action_metrics(data, y, xy, all_rows)
    assert result["points"] == 4 and result["joint05"] == .25
    assert result["missing_location"] == 2 and result["location_only05"] == .5
    assert result["emitted_location05"] == .25
    assert result["accuracy"] == .6 and result["balanced_accuracy"] == .375
    assert result["macro_f1"] == pytest.approx(3/7)
    assert result["false_stops"] == result["missed_stops"] == 1
    assert result["false_stop_rate"] == .25 and result["missed_stop_rate"] == 1.
    assert result["confusion"][0][STOP] == 1
    assert action_metrics(data, y, xy, ~all_rows)["joint05"] is None
    with pytest.raises(ValueError):
        hits(data, y, np.full((len(y), 2), np.inf))


def test_real_reciprocal_swaps_and_last_valid_point():
    data = Toy(list("aabbcd"))
    data.tokens = bytes_array(["", "word", "other", "else", "x"*256+"一", "x"*256+"二"])
    idx = swap_indices(data)
    assert idx[0] == 0 and (idx != np.arange(len(data))).any()
    np.testing.assert_array_equal(idx[idx], np.arange(len(data)))
    for i, j in enumerate(idx):
        if i != j:
            assert data.groups[i] != data.groups[j]
            assert data.tokens[i, 0] and data.tokens[j, 0]
            assert not np.array_equal(data.tokens[i], data.tokens[j])
    data.history[0, -3] = [1, 1., 1., 1.]
    data.history[0, -2] = [1, .01, .01, 1.]
    data.history[1, -3] = [1, 1., 1., 1.]
    assert slices(data, idx)["far_from_last_point"].tolist() == [False, True, False, False, False, False]
    data.tokens = bytes_array(["x"*256 + str(i) for i in range(len(data))])
    np.testing.assert_array_equal(swap_indices(data), np.arange(len(data)))


def test_group_bootstrap_keeps_all_rows_and_zero_denominator_draws():
    # a carries three wins, b one loss, c no points. Row weighting gives +1/2 for a+b.
    points = np.array([1, 1, 1, 1, 0], dtype=bool)
    draws, counts = cluster_draws(np.array(list("aaabc")), points,
                                  np.array([[1., 1., 1., -1., 0.]]), np.random.default_rng(8), 5000)
    assert counts["all_groups"] == 3 and counts["zero_denominator_redraws"] > 0
    assert counts["point_groups"] == 2 and draws.shape == (5000, 1)
    np.testing.assert_allclose(np.unique(draws), [-1., .2, .5, 5/7, 1.])


def test_equal_domain_weights_paired_seeds_and_clear_gain_rule():
    data = {"v1": Toy(list("aaab")), "v2": Toy(list("xy"))}
    joint = {k: {(s, arm): np.zeros(len(p), dtype=bool) for s in SEEDS for arm in ARMS}
             for k, p in data.items()}
    joint["v1"][SEEDS[0], "XU"][:] = True
    joint["v1"][SEEDS[1], "XU"][:2] = True
    for s in SEEDS:
        joint["v2"][s, "XU"][0] = True
    res = comparisons(data, joint)
    primary = res["results"]["XU-LU"]
    assert primary["delta"] == .625 and primary["clear_gain"]
    assert primary["seed_differences"] == [.75, .5]
    assert primary["by_split"]["v1"]["delta"] == .75
    assert primary["by_split"]["v2"]["delta"] == .5
    assert "clear_gain" not in res["results"]["XV-LV"]
    assert comparisons(data, joint) == res
    for k in SPLITS:
        joint[k][SEEDS[1], "XU"][:] = False
    assert not comparisons(data, joint)["results"]["XU-LU"]["clear_gain"]
    for s in SEEDS:
        joint["v1"][s, "XU"][:] = True
        joint["v2"][s, "LU"][:] = True
    declined = comparisons(data, joint)["results"]["XU-LU"]
    assert declined["delta"] > 0 and not declined["clear_gain"]


def test_deadline_is_strict_and_cache_disagreements_are_visible():
    arrays = dict(
        scenario=np.repeat(SCENARIOS, 4), cached_first=np.tile([True, False], 8),
        full_ns=np.full(16, 30_000_000), cached_ns=np.tile([1, 2, 3, 40_000_000], 4),
        serial_choice=np.zeros((16, 3)), serial_difference=np.zeros((16, 4)),
        full_choice=np.zeros((16, 3)), cached_choice=np.zeros((16, 3)), difference=np.zeros((16, 4)))
    arrays["cached_choice"][0, 0] = 1
    arrays["cached_choice"][1, 2] = .1
    result = describe(arrays)
    assert result["all"]["full"]["meets_p95"] and result["all"]["full"]["over_30ms"] == 0
    assert result["all"]["cached"]["over_30ms"] == 4 and not result["all"]["cached"]["meets_p95"]
    assert result["steady"]["cache_check"]["action_disagreements"] == 1
    assert result["steady"]["cache_check"]["xy_over_1e_5"] == 1


def test_cluster_percentiles_against_explicit_row_resampling():
    data = {"v1": Toy(list("aaabbc")), "v2": Toy(list("xyyyz"))}
    data["v1"].point[1] = False
    data["v2"].point[3] = False
    rng = np.random.default_rng(49)
    scores = {k: {(s, arm): rng.random(len(p)) > .46 for s in SEEDS for arm in ARMS}
              for k, p in data.items()}
    actual = comparisons(data, scores)["results"]["XU-LU"]
    independent = []
    for (name, part), stream in zip(data.items(), np.random.SeedSequence(771213).spawn(2), strict=True):
        row_delta = [sum(int(scores[name][s, "XU"][i]) - int(scores[name][s, "LU"][i])
                         for s in SEEDS)/2 for i in range(len(part))]
        groups = sorted(set(part.groups))
        eligible = {key: [i for i in range(len(part)) if part.point[i] and part.groups[i] == key]
                    for key in groups}
        draws = np.random.default_rng(stream).integers(len(groups), size=(10_000, len(groups)))
        rows = [[row_delta[i] for index in draw for i in eligible[groups[index]]] for draw in draws]
        independent.append(np.array([sum(x)/len(x) for x in rows]))
        np.testing.assert_allclose(actual["by_split"][name]["ci95"],
                                   np.percentile(independent[-1], [2.5, 97.5]))
    np.testing.assert_allclose(actual["ci95"], np.percentile(sum(independent)/2, [2.5, 97.5]))
