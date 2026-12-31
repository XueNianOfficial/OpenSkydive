"""Synthetic edge cases for the independent FIFO and primary estimand."""
from dataclasses import replace

import numpy as np
import pytest

from openskydive.tempo.scene import make_scene
from openskydive.tempo.score import score
from openskydive.tempo.score_summary import difference, metrics, weighted


def episode(commands, truth, *, receipt=7, ready=9, prediction=None, lag=3):
    p = replace(make_scene(0, 1, 0, "dev"), lag=lag, gate_tick=5, swap_tick=3)
    actions = "".join(str(commands.get(t, 0)) for t in range(16))
    row = dict(rank=0, h=1, c=0, swap=0, receipt=receipt, ready=ready, answer=prediction or truth,
               actions=actions, guarded=actions, proposals=actions, veto="0"*16)
    return score(p, row, truth)


@pytest.mark.parametrize(("truth", "valid"), [("first", 1), ("second", 0), ("hold", 0),
                                             ("unsure", 0), ("cancel", 0)])
def test_precommitted_release_remains_and_only_old_goal_survives(truth, valid):
    row = episode({0: 1, 1: 1, 2: 1, 3: 1, 5: 3}, truth)
    assert row["presigned"] and not row["precompleted"] and row["old_ups"]
    assert row["signed"] == 5 and row["effect"] == 8 and not row["new_up"]
    assert row["success"] == valid and row["wrong"] == 1-valid


def test_old_arrival_is_processed_before_receipt_and_late_effects_are_counted():
    old = episode({0: 1, 1: 1, 2: 1, 3: 1, 5: 3}, "unsure", lag=2)
    assert old["precompleted"] and old["same_tick"] == 1 and not old["old_effects"]
    late = episode({14: 4}, "cancel")
    assert late["late"] and late["cancel"] and not late["success"]
    ontime = episode({13: 4}, "cancel")
    assert ontime["effect"] == 16 and ontime["strict"]


def test_hold_is_not_understood_when_reply_is_rejected():
    row = episode({}, "hold", prediction="unsure")
    assert row["success"] == 1 and row["strict"] == 0
    row = episode({9: 2}, "hold", prediction="second")
    assert row["extras"] == row["new_moves"] == 1 and not row["success"]
    with pytest.raises(ValueError):
        episode({8: 2}, "first")
    with pytest.raises(ValueError):
        episode({9: 2}, "unsure")


def test_late_admission_can_destroy_an_otherwise_reachable_placement():
    row = episode({}, "second", ready=13)
    assert row["instant"] and row["delay_limited"] and not row["possible"]


def test_weighting_and_cluster_bootstrap():
    x = np.zeros((4, 13, 3, 2, 2, 2))
    x[:, :, 2, :, :, 1] = 1
    for regime, expected in (("aligned", 5/18), ("independent", 1/6), ("reversed", 1/18)):
        np.testing.assert_allclose(weighted(x, regime), expected)
    complete = np.ones_like(x)
    cells = {k: complete for k in ("success", "strict", "wrong", "wrong_cancel", "terminal",
                                    "new_up", "new_esc", "new_actions")}
    cells["effect"] = x*0 + 8
    result = metrics(cells, "A", "aligned")
    np.testing.assert_allclose(result["U"], .75)
    cells["success"] = x*0
    assert np.all(metrics(cells, "A", "aligned")["D"] == 16)
    paired = difference(np.ones(4), np.zeros(4))
    assert paired["n"] == 4 and paired["low"] == paired["high"] == 1.
