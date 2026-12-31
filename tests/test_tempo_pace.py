"""Causality, paired labels and gate/feedback separation. No learned files required."""

from types import SimpleNamespace

import numpy as np
import pytest

from openskydive.revision_memory.scenario import Episode, FIRST, HOLD, HORIZON
from openskydive.tempo.pace import (
    ESC, FITTED, FORMAT, HISTORY, LAYERS, LEFT, RIGHT, SURVIVAL, TABLE_SHAPE, UP, WAIT,
    WINDOW, Pace, evaluate, history_estimate, load_pace, observation, utility,
)
from openskydive.tempo.pace_rollout import INTENTS, revision_labels
from openskydive.tempo.pace_train import tabulate
from openskydive.tempo.scene import DELAYS, RECEIPTS, make_scene


def view(issued, seen, swap=False, direction=1):
    n = len(issued)
    motor = SimpleNamespace(logits=np.zeros((n, 2, 2)), last_sensors=np.zeros((n, 13)),
                            issued=SimpleNamespace(offset=np.array(issued)))
    motor.logits[:, 0, direction] = 1
    motor.last_sensors[np.arange(n), np.array(seen)+7] = 5
    motor.last_sensors[:, 0] = np.where(swap, 1, -1)
    return motor


def bundle():
    rng = np.random.default_rng(237)
    result = dict(seed=np.array(237), format=np.array(FORMAT),
                  table=rng.random(TABLE_SHAPE, dtype=np.float32))
    for name in FITTED:
        for j, (a, b) in enumerate(zip(LAYERS[:-1], LAYERS[1:], strict=True)):
            result[f"{name}.w{j}"] = rng.uniform(-.3, .3, (WINDOW, b, a)).astype(np.float32)
            result[f"{name}.b{j}"] = rng.uniform(-.3, .3, (WINDOW, b)).astype(np.float32)
    return result


def test_only_unsigned_movement_and_receipt_latches():
    gate = Pace("p4", np.zeros((6, HISTORY), bool), n=6)
    guarded = np.array([LEFT, RIGHT, WAIT, UP, ESC, LEFT])
    expected = [WAIT, WAIT, WAIT, UP, ESC, LEFT]
    arrival = np.array([False]*5 + [True])
    sent = gate.step(0, None, guarded, arrival)
    assert sent.tolist() == expected
    assert gate.feedback.veto.tolist() == [True, True, False, False, False, False]
    sent[0] = ESC
    assert gate.feedback.sent.tolist() == expected
    assert guarded.tolist() == [LEFT, RIGHT, WAIT, UP, ESC, LEFT]
    for t in (1, 2, 3):
        assert gate.step(t, None, guarded, False).tolist() == expected
    assert np.array_equal(gate.step(4, None, guarded, False), guarded)


def test_policy_is_per_row_and_never_reopens():
    for name in (*FITTED, "table", "rule"):
        weights = bundle()
        mixed = Pace(name, np.array([[True]*6, [False]*6]), n=2, bundle=weights)
        single = Pace(name, np.array([[True]*6]), n=1, bundle=weights)
        for t in range(WINDOW):
            both = mixed.step(t, view([t, -t], [t, -t]), [RIGHT, LEFT], np.array([False, t == 0]))
            one = single.step(t, view([t], [t]), [RIGHT], False)
            assert one[0] == both[0] and both[1] == LEFT
            if name != "rule":
                np.testing.assert_array_equal(mixed.feedback.estimates[0], single.feedback.estimates[0])
        assert mixed.step(WINDOW, None, [LEFT, LEFT], False).tolist() == [LEFT, LEFT]


def test_history_blind_removes_every_count():
    obs = observation(view([2, 2], [1, 1]))
    assert obs.tolist() == [[0, 2, 1], [0, 2, 1]]
    assert observation(view([-2], [-1], swap=True, direction=0)).tolist() == [[1, 2, 1]]
    for t in range(WINDOW):
        out = evaluate(bundle(), "no_history", t, obs, np.array([0, 6]))
        np.testing.assert_array_equal(out[0], out[1])


def test_rule_uses_only_visible_history_and_current_swap():
    history = np.array([[True]*4 + [False]*2, [False]*6, [True]*6])
    gate = Pace("rule", history, n=3)
    history[:] = False
    motor = view([0]*3, [0]*3, swap=[False, False, True])
    for t in range(3):
        assert gate.step(t, motor, [RIGHT]*3, False).tolist() == [WAIT]*3
    assert gate.step(3, motor, [RIGHT]*3, False).tolist() == [WAIT, RIGHT, RIGHT]


def test_history_estimator_consumes_two_rgb_views_only():
    class Visual:
        def batch_from_logits(self, logits, goals):
            self.n = len(goals)
            self.seen = []
            return self

        def __call__(self, rgb, times, prev):
            self.seen.append(rgb)
            assert (prev == WAIT).all()
            if len(self.seen) == 2:
                diff = (rgb[:, 0, 0, 0] != self.seen[0][:, 0, 0, 0])
                self.last_sensors = np.where(diff[:, None], 1, -1)

    before = np.zeros((2, HISTORY, 3, 48, 80), np.uint8)
    after = before.copy()
    after[0, 1, 0, 0, 0] = 8
    flags = history_estimate(Visual(), before, after)
    assert flags.dtype == bool and flags.shape == (2, HISTORY)
    assert flags.sum() == 1 and flags[0, 1]
    with pytest.raises(ValueError):
        history_estimate(Visual(), before[0], after[0])


def test_register_and_table_backoff():
    assert tuple((np.array(RECEIPTS) > t).mean() for t in range(WINDOW)) == SURVIVAL
    obs = observation(view([1]*3, [0]*3))
    y = np.zeros((3, 2, 3))
    y[0, 1] = [1, .5, .75]
    table = tabulate(obs, np.array([2, 2, 4]), y, np.array([3., 1., 2.]))
    np.testing.assert_allclose(table[0, 6, 5, 2], y[0]*.75)
    np.testing.assert_allclose(table[0, 6, 5, 1], y[0]*.5)
    np.testing.assert_allclose(utility(y[0], 3), [0., .4375])
    gate = Pace("table", np.zeros((1, HISTORY), bool), n=1,
                bundle={"table": np.zeros(TABLE_SHAPE, np.float32)})
    assert gate.step(0, view([0], [0]), [LEFT], False).tolist() == [LEFT]


def test_reject_malformed_inputs_without_skipping_a_tick(tmp_path):
    gate = Pace("p1", np.zeros((1, HISTORY), bool), n=1)
    for args in [(1, None, [WAIT], False), (0, None, [9], False), (0, None, [LEFT], [1])]:
        with pytest.raises(ValueError):
            gate.step(*args)
    assert gate.step(0, None, [LEFT], False)[0] == WAIT
    path = tmp_path/"sample.npz"
    values = bundle()
    np.savez(path, **values)
    restored = load_pace(path)
    assert restored["seed"] == 237 and not restored["table"].flags.writeable
    values["learned.w1"][0, 0, 0] = np.nan
    np.savez(path, **values)
    with pytest.raises(ValueError):
        load_pace(path)


@pytest.mark.parametrize("swap", [False, True])
def test_analytic_teacher_matches_independent_fifo_ledger(swap):
    """Every delay, both late/early receipts, and signed terminal cases."""
    for i in range(4):
        p = make_scene(i, 1+i%2, i%2, "train")
        actions, ordinary = [], []
        for mask in range(2**WINDOW):
            env = Episode(p, FIRST, swap)
            for t in range(HORIZON):
                a = env.teacher_action()
                env.advance(WAIT if ((mask >> t) & 1) and a in (LEFT, RIGHT) else a)
            actions.append(env.actions)
            ordinary.append(env.finish().success)
        expected = revision_labels(p, swap, np.array(actions), np.array(ordinary))
        for j, prefix in enumerate(actions):
            for r, receipt in enumerate(RECEIPTS):
                for d, delay in enumerate(DELAYS):
                    for goal in INTENTS:
                        env = Episode(p, FIRST, swap)
                        for a in prefix[:receipt]:
                            env.advance(a)
                        env.revise(goal)
                        for _ in range(delay):
                            env.advance(WAIT)
                        while not env.done:
                            env.advance(env.teacher_action())
                        result = env.finish()
                        assert result.success == expected[j, r, d, goal]
                        if result.committed_before_revision and goal == HOLD:
                            assert not result.success
