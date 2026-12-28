"""Counterfactual scoring and online-cache semantics on synthetic records."""
from collections import Counter

import numpy as np
import pytest
import torch

from openskydive.desktop_policy.bench import (
    CONDITIONS, SCENARIOS, arrange, describe, make_trial, order, samples,
)
from openskydive.desktop_policy.dev import (
    action_metrics, change_metrics, intervene, shuffle_instructions,
)
from openskydive.desktop_policy.model import Policy, bytes_array, history_array


class Toy:
    """Twelve independent tasks, each containing a reset, adjacent pair and gap."""
    def __init__(self):
        self.split = "dev"
        self.labeled = True
        self.sources = np.repeat(np.arange(12), 3)
        self.tokens = bytes_array([f"测试任务{i}" for i in self.sources])
        self.prev = np.asarray([-1 if i % 3 != 1 else i-1 for i in range(len(self.sources))])
        one = dict(action="click", xy_valid=True, xy=[.31, .59])
        self.history = history_array([[one] * (i % 3) for i in range(len(self.sources))])
        self.frames = np.random.default_rng(11).integers(
            256, size=(len(self.sources), 224, 384, 3), dtype=np.uint8)

    def __len__(self):
        return len(self.sources)

    def observe(self, indices):
        ok = self.prev[indices] >= 0
        return dict(rgb=self.frames[indices], prev_rgb=np.where(ok[:, None, None, None],
                    self.frames[np.maximum(0, self.prev[indices])], 0),
                    prev_valid=ok, tokens=self.tokens[indices], history=self.history[indices],
                    dt_ms=np.zeros(len(indices), dtype=np.float32))


def test_occupancy_and_coordinate_denominators():
    actual = np.asarray([0, 0, 0, 1, 1, 5])
    point = np.asarray([True, True, True, True, True, False])
    target = np.zeros((6, 2))
    pred = np.asarray([0, 1, 0, 1, 1, 0])
    xy = np.asarray([[0., 0.], [.03, .04], [.09, .09], [0., .1], [0., .01], [.8, .8]])
    row = action_metrics(actual, point, target, pred, xy, np.ones(6, bool))
    assert row["points"] == 5 and row["n"] == 6
    assert row["balanced_accuracy"] == pytest.approx((2/3+1+0)/3)
    assert row["hit05"] == pytest.approx(3/5)
    assert row["joint05"] == pytest.approx(2/5)
    assert row["hit10"] == pytest.approx(4/5)
    assert row["joint10"] == pytest.approx(3/5)


def test_video_ties_do_not_reward_flat_predictions():
    truth = np.zeros((3, 14, 24), dtype=np.float32)
    truth[0, :2, :20] = 1.
    truth[1] = .25
    pred = np.zeros_like(truth)
    prev_gap = np.asarray([200, 1000, 300])
    future_gap = np.asarray([1000, 300, 1000])
    scores = change_metrics(truth, pred, prev_gap, future_gap)
    assert scores["all"]["top34"] == pytest.approx(34/336)
    assert scores["nonstatic"]["n"] == 2
    assert scores["past_short"]["n"] == 2 and scores["future_for_scoring_only_short"]["n"] == 1
    pred[0, 0, 0] = 1.
    scores = change_metrics(truth, pred, prev_gap, future_gap)
    assert scores["past_short_nonstatic"]["top34"] == pytest.approx(34/40)


def test_safe_interventions_and_instruction_shuffle():
    data = Toy()
    data.tokens[:3] = 0
    alt = shuffle_instructions(data)
    assert not data.tokens[alt[:3]].any()
    assert (data.tokens[alt[3:]] != data.tokens[3:]).any(1).all()
    assert np.all(data.tokens[alt[3:6]] == data.tokens[alt[3]])
    x = {k: torch.from_numpy(v) for k, v in data.observe([4]).items()}
    history_only = intervene(x, "no_images")
    assert not history_only["rgb"].any() and not history_only["prev_rgb"].any()
    assert torch.equal(x["history"], history_only["history"])
    no_history = intervene(x, "no_history")
    assert not no_history["history"].any() and not no_history["prev_valid"].any()
    assert torch.equal(x["rgb"], intervene(x, "swap_pair")["prev_rgb"])
    assert torch.equal(x["rgb"], intervene(x, "copy_current")["prev_rgb"])
    assert x["history"].any() and x["prev_rgb"].any() and x["prev_valid"].all()


def test_crossed_cache_order_and_message_invalidation():
    data = Toy()
    blocks = arrange(data, 12)
    assert len(blocks) == 6
    assert all(len(block) == 8 for block in blocks)
    trials = sum(blocks, [])
    assert set(Counter(t.scenario for t in trials)) == set(SCENARIOS)
    assert set(Counter((t.scenario, t.run_cached_first) for t in trials).values()) == {6}
    for block in blocks:
        steady = {t.index for t in block if t.scenario == "steady"}
        assert steady == {t.index for t in block if t.scenario == "changed"}
    for k in range(2):
        rows = [order(k, b) for b in range(6)]
        for slot in range(6):
            assert {row[slot] for row in rows} == set(CONDITIONS)
        pairs = Counter((a, b) for row in rows for a, b in zip(row[:-1], row[1:]))
        assert len(pairs) == 30 and set(pairs.values()) == {1}
    for t in trials:
        _, _, prior, can_append = make_trial(data, t)
        assert (prior is None) == (t.scenario == "reset")
        assert can_append == (t.scenario in ("steady", "changed"))
    item = next(t for t in trials if t.scenario == "steady")
    data.tokens[item.index] = 0
    with pytest.raises(ValueError, match="stale"):
        make_trial(data, item)


def test_timed_paths_reconstruct_prefix_and_action():
    torch.manual_seed(17)
    net = Policy().eval()
    data = Toy()
    rows = [samples(net, torch.device("cpu"), data, item) for item in arrange(data, 12)[0]]
    arrays = {k: np.asarray([row[k] for row in rows]) for k in rows[0]}
    report = describe(arrays)
    assert report["all"]["changed_action"] == 0
    assert report["all"]["xy_delta_max"] < 1e-5
    assert max(report["all"]["max_output_abs_delta"]) < 1e-4
    for name in SCENARIOS:
        assert report[name]["cached_first_count"] == 1
        assert report[name]["cached"]["total"]["n"] == 2
        assert report[name]["full"]["total"]["n"] == 2
