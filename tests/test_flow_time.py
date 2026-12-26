"""Deterministic checks for causal time inputs and dwell scoring."""

import numpy as np
import pytest
import torch

from openskydive.flow import time_policy as tp


def test_first_sighting_and_revision_restart_the_clock():
    x = np.array(
        [
            [
                [0, 1, 1, 0],
                [1, 1, 0, 0],
                [1, 1, 0, 0],
                [1, 1, 0, 0],
                [1, 1, 0, 1],
                [1, 1, 0, 0],
                [1, 1, 0, 0],
                [1, 0, 0, 0],
                [1, 1, 0, 0],
            ]
        ],
        dtype=np.float32,
    )
    dt = np.array([[0, 500, 399, 1, 450, 399, 1, 1, 500]])
    expected = [[0, 0, 0, 1, 0, 0, 2, 0, 0]]
    for fn in (tp.labels, tp.rule_clock):
        np.testing.assert_array_equal(fn(x, dt), expected)


@pytest.mark.parametrize("suite", tp.PAIRED)
def test_counterfactuals_differ_only_in_interval_order(suite):
    suites, _ = tp.evaluation()
    x, dt = suites[suite]
    np.testing.assert_array_equal(x[::2], x[1::2])
    np.testing.assert_array_equal(np.sort(dt[::2]), np.sort(dt[1::2]))
    assert np.all(dt[::2].sum(1) == dt[1::2].sum(1))
    if suite == "shared_tail":
        assert np.all(dt[:, -2:] == 50)
    truth = tp.labels(x, dt)
    assert np.all(truth[::2] == 0)
    assert np.all(truth[1::2, -1] > 0)
    # Keep each observation in the same batch row when varying its clock.
    # Identical observations in different rows can differ by a few FP32 bits
    # on multithreaded CPU builds. The chosen action must still agree at every step.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(4121)
        model = tp.TimePolicy("gru").eval()
    events, gaps = torch.from_numpy(x), torch.from_numpy(dt)
    swapped = gaps.view(-1, 2, gaps.shape[1]).flip(1).reshape_as(gaps)
    assert torch.equal(swapped[::2], gaps[1::2])
    with torch.inference_mode():
        pred = model(events, gaps)
        alternative = model(events, swapped)
    torch.testing.assert_close(pred, alternative, atol=0, rtol=0)
    actions = pred.argmax(-1)
    assert torch.equal(actions[::2], actions[1::2])
    result = tp.counts(x, truth, actions.numpy(), paired=True)
    assert result["both_final"] == 0 and result["final_correct"] <= result["pairs"]


def test_original_controls_have_a_first_interval_shortcut():
    suites, _ = tp.evaluation()
    for name in ("matched", "shared_tail"):
        x, dt = suites[name]
        diagnostic = tp.single_interval(dt, tp.labels(x, dt))
        assert diagnostic["first_lt_55_correct"] == len(dt)
        assert diagnostic["best_fixed_lookup"] == len(dt)


def test_new_controls_use_independent_observation_histories():
    suites, _ = tp.evaluation()
    seen = set()
    for name in tp.CONTROLS:
        x, _ = suites[name]
        histories = {row.tobytes() for row in x}
        assert len(histories) == tp.EVAL
        assert not seen.intersection(histories)
        seen.update(histories)


@pytest.mark.parametrize("suite", tp.CONTROLS)
def test_balanced_intervals_and_exact_boundary_labels(suite):
    suites, _ = tp.evaluation()
    x, dt = suites[suite]
    truth = tp.labels(x, dt)
    diag = tp.single_interval(dt, truth)
    assert diag["first_lt_55_correct"] == tp.EVAL
    assert diag["lookup_correct_by_position"] == [tp.EVAL] * (tp.STEPS - 1)
    assert max(diag["pairs_differing_by_position"]) <= tp.EVAL // 2
    np.testing.assert_array_equal(dt[::2, :4], dt[1::2, :4])
    np.testing.assert_array_equal(dt[::2, -3:], dt[1::2, -3:])
    assert np.all(np.sum(dt[::2] != dt[1::2], axis=1) == 3)
    assert not truth[:, :-1].any()
    for i, (events, gaps) in enumerate(zip(x, dt, strict=True)):
        latest = np.flatnonzero(events[:, 2:].any(1))[-1]
        goal = events[latest, 2:].argmax()
        seen = np.flatnonzero(events[latest:, goal])[0] + latest
        assert events[seen:, goal].all()
        assert gaps[seen + 1 :].sum() == tp.CONTROLS[suite][1 + i % 2]


@pytest.mark.parametrize("arm", tp.ARMS)
def test_prefix_does_not_depend_on_future_frames_or_sequence_length(arm):
    net = tp.TimePolicy(arm).eval()
    x, dt = map(torch.from_numpy, tp.streams(np.random.default_rng(19), 4))
    with torch.inference_mode():
        logits = net(x, dt)
        prefix = net(x[:, :10], dt[:, :10])
        x[:, 10:] = 1 - x[:, 10:]
        dt[:, 10:] += 500
        changed = net(x, dt)
    torch.testing.assert_close(logits[:, :10], prefix)
    torch.testing.assert_close(logits[:, :10], changed[:, :10])
    assert logits.shape == (4, tp.STEPS, 3)


def test_rule_and_reference_agree_and_sampling_keeps_every_instruction():
    suites, kept = tp.evaluation()
    for x, dt in suites.values():
        assert not dt[:, 0].any() and np.all(dt[:, 1:] > 0)
        assert np.all(x[:, :, 2:].sum(-1) <= 1)
        assert np.all(x[:, 0, 2:].sum(-1) == 1)
        np.testing.assert_array_equal(tp.labels(x, dt), tp.rule_clock(x, dt))
    full, dt = suites["regular"]
    thin, gaps = suites["dropped"]
    assert thin.shape[1] * 2 == full.shape[1]
    np.testing.assert_array_equal(full[:, :, 2:].sum(1), thin[:, :, 2:].sum(1))
    np.testing.assert_array_equal(thin, full[np.arange(len(full))[:, None], kept])
    np.testing.assert_array_equal(gaps.sum(1), dt.sum(1))
    np.testing.assert_array_equal(suites["rate_change"][0], full)
    assert set(np.unique(suites["rate_change"][1])) == {0, 17, 125}


def test_hidden_disappearance_is_unidentifiable_after_dropping_a_frame():
    x = np.array([[[1, 0, 1, 0], [1, 0, 0, 0], [1, 0, 0, 0]]], dtype=np.float32)
    x = np.repeat(x, 2, axis=0)
    x[1, 1, 0] = 0
    full = tp.labels(x, np.array([[0, 200, 200]] * 2))
    assert full[:, -1].tolist() == [1, 0]
    sampled = x[:, ::2]
    np.testing.assert_array_equal(sampled[0], sampled[1])
    assert tp.rule_clock(sampled, np.array([[0, 400]] * 2))[:, -1].tolist() == [1, 1]


def test_training_has_no_exact_heldout_observation_histories():
    suites, _ = tp.evaluation()
    held_out = {row.tobytes() for x, _ in suites.values() for row in x}
    for seed in tp.SEEDS:
        x, dt = tp.training(seed, suites)
        assert len(x) == tp.TRAIN == len(dt)
        assert held_out.isdisjoint(row.tobytes() for row in x)


def test_first_action_scores_include_late_false_and_wrong_target_outputs():
    x = np.zeros((4, 4, 4))
    x[:, 0, 2] = 1
    x[:, 2, 3] = 1
    truth = np.array([[0, 0, 0, 2]] * 4)
    pred = np.array([[1, 0, 0, 2], [0, 0, 2, 2], [0, 0, 0, 1], [0, 0, 0, 0]])
    result = tp.counts(x, truth, pred)
    assert result["requests"] == 8 and result["action_requests"] == 4
    assert result["exact"] == 0 and result["revision_exact"] == 1
    assert result["false_actions_on_wait"] == 1
    assert result["action_errors"] == {
        "early": 1,
        "late": 0,
        "wrong_target": 1,
        "missed": 1,
    }
    result = tp.counts(x, pred, truth)
    assert result["action_errors"]["late"] == 1


def test_explicit_clock_resets_on_repeat_and_visibility_loss():
    gate = np.array([[1, 1, 1, 1, 1, 0, 1, 1, 2, 2]])
    pulse = np.zeros_like(gate, dtype=bool)
    pulse[:, [0, 2]] = True
    dt = np.array([[0, 399, 1, 399, 1, 1, 500, 400, 500, 400]])
    result = tp.integrate(gate, pulse, dt, 400)
    assert result.tolist() == [[0, 0, 0, 0, 1, 0, 0, 1, 0, 2]]
    with pytest.raises(ValueError):
        tp.integrate(gate, pulse, dt.astype(float), 400)
    with pytest.raises(ValueError):
        tp.integrate(gate, pulse, dt, 0)


@pytest.mark.parametrize("threshold", [250, 400, 650])
def test_frozen_gate_switches_threshold_on_repeated_and_alternating_commands(threshold):
    stress = tp.stress_suites()
    same, dt = stress["reissue"]
    other, gaps = stress["alternate"]
    np.testing.assert_array_equal(dt, gaps)
    np.testing.assert_array_equal(same[:, :, :2], other[:, :, :2])
    for name, (x, dt) in stress.items():
        pulses = x[:, :, 2:].any(-1)
        ids = x[:, :, 2:].argmax(-1)[pulses].reshape(len(x), 4)
        assert np.all((np.diff(ids, axis=1) == 0) == (name == "reissue"))
        gate = tp.visibility_labels(x)
        pred = tp.integrate(gate, pulses, dt, threshold)
        truth = tp.labels(x, dt, threshold)
        np.testing.assert_array_equal(pred, truth)
        np.testing.assert_array_equal(tp.rule_clock(x, dt, threshold), truth)
        assert tp.counts(x, truth, pred)["revisions"] == 3 * len(x)


def test_small_training_run_keeps_raw_decisions_and_reproducible_counts(monkeypatch):
    monkeypatch.setattr(tp, "TRAIN", 32)
    monkeypatch.setattr(tp, "BATCH", 8)
    monkeypatch.setattr(tp, "UPDATES", 2)
    monkeypatch.setattr(tp, "EVAL", 8)
    monkeypatch.setattr(tp, "SEEDS", (11,))
    threads = torch.get_num_threads()
    try:
        with torch.random.fork_rng(devices=[]):
            result = tp.run()
            assert result == tp.run()
    finally:
        torch.set_num_threads(threads)
    for arm in tp.ARMS:
        paired = result["runs"][0][arm]["shared_tail"]
        assert len(paired["outputs"]) == 16
        assert all(len(s) == tp.STEPS for s in paired["outputs"])
        assert paired["counts"]["pairs"] == 8
    assert result["drop_check"]["different_frames"] >= 0
    test = result["explicit_clock"]["runs"][0]["suites"]
    assert test["dropped"]["thresholds"]["400"]["against_full_at_kept"]["trials"] == 8
    for name in ("regular", "reissue", "alternate"):
        assert set(test[name]["thresholds"]) == {"250", "400", "650"}
        assert (
            len(test[name]["gate"])
            == test[name]["thresholds"]["400"]["counts"]["trials"]
        )
