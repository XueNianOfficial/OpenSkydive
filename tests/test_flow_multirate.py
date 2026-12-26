"""Small deterministic controls for the multi-rate CPU experiment."""

import numpy as np
import pytest
import torch

from openskydive.flow import multirate as mr


def test_counterfactuals_only_change_initial_binding():
    for n in (56, 64, 128, 96):
        x, y = mr.episodes(np.random.default_rng(n), 16, n)
        np.testing.assert_array_equal(x[::2, 1:], x[1::2, 1:])
        assert np.all(np.any(x[::2, 0, 4:8] != x[1::2, 0, 4:8], axis=1))
        for i in range(0, len(x), 2):
            at = np.flatnonzero(x[i, :, 8:].any(1))
            assert len(at) == 4 and at[0] == 0 and np.all(np.diff(at) >= mr.STRIDE)
            assert y[i, at[3]] == y[i, 0] != y[i + 1, at[3]] == y[i + 1, 0]
            np.testing.assert_array_equal(y[i, at[1] : at[3]], y[i + 1, at[1] : at[3]])
            assert len(set(y[i, at[:3]])) == 3
            np.testing.assert_array_equal(x[i, at, 8:], np.eye(4))
            assert np.all(x[i, at, :4] == 1)


def test_no_heldout_prefix_is_a_training_history():
    rng = np.random.default_rng(mr.TEST_SEED)
    held = {
        r[:56].tobytes()
        for n in (64, 128, 96)
        for r in mr.episodes(rng, mr.TEST_PAIRS, n)[0]
    }
    for seed in mr.TRAIN_SEEDS:
        x, _ = mr.episodes(np.random.default_rng(seed), mr.TRAIN_PAIRS, 56)
        assert held.isdisjoint(r.tobytes() for r in x)


def test_late_periodic_pulse_is_queued_and_keeps_original_focus():
    x = np.zeros((1, 18, 12), np.float32)
    x[0, 9, [5, 9]] = 1
    x[0, 16, 6] = 1
    delayed, idx = mr.schedule(x, "periodic")
    immediate, fast = mr.schedule(x, "wake")
    assert idx[0, 9] == idx[0, 8] and fast[0, 9] > fast[0, 8]
    torch.testing.assert_close(delayed[0, idx[0, 16]], immediate[0, fast[0, 9]])
    assert delayed[0, idx[0, 16], 1] == 1
    assert delayed[0, idx[0, 16], 2] == 0
    x[0, 11, 10] = 1
    with pytest.raises(ValueError, match="pending"):
        mr.schedule(x, "periodic")


@pytest.mark.parametrize("mode", mr.MODES)
def test_stream_matches_causal_prefix_and_never_sees_a_future_event(mode):
    net = mr.Policy().eval()
    x, _ = mr.episodes(np.random.default_rng(7), 2, 64)
    x = x[:1]
    with torch.inference_mode():

        def predict(a):
            values, index = mr.schedule(a, mode)
            return net(torch.from_numpy(a[:, :, :4]), values, index)[0]

        complete = predict(x)
        stream = mr.Stream(net, mode)
        online = torch.stack([stream.step(row) for row in torch.from_numpy(x[0])])
        torch.testing.assert_close(online, complete)
        for t in (1, 10, 15, 18, 50, 63):
            torch.testing.assert_close(predict(x[:, :t]), complete[:t])
        changed = x.copy()
        changed[0, 40:, :8] = 0
        changed[0, 40:, 8:] = 0
        torch.testing.assert_close(predict(changed)[:40], complete[:40])


def test_resume_input_contains_no_previous_goal_and_ignores_focus():
    x, _ = mr.episodes(np.random.default_rng(6), 4, 56)
    before, _ = mr.schedule(x, "wake")
    b, t = np.nonzero(x[:, :, 11])
    x[b, t, 4:8] = 0
    after, _ = mr.schedule(x, "wake")
    torch.testing.assert_close(before, after)
    assert (after[after[:, :, 7] > 0][:, :4] == 0).all()


def test_call_counts_are_actual_forwards_and_metrics_use_raw_decisions():
    x, y = mr.episodes(np.random.default_rng(3), 1, 56)
    out = mr.measure(mr.Policy().eval(), x, y)
    assert out["single"]["slow_calls"] == y.size
    assert out["periodic"]["slow_calls"] == y.size // 8
    assert out["events"]["slow_calls"] == len(y) * 4
    off = sum(np.count_nonzero(x[:, t, 8:]) for t in range(56) if t % 8)
    assert out["wake"]["slow_calls"] == y.size // 8 + off
    for m in mr.MODES:
        pred = np.array([[".ABCD".index(c) for c in row] for row in out[m]["outputs"]])
        for k, v in mr.summarize(x, y, pred).items():
            assert out[m][k] == v


def test_missed_resumption_cannot_receive_episode_credit():
    x, y = mr.episodes(np.random.default_rng(12), 2, 64)
    pred = y.copy()
    t = np.flatnonzero(x[0, :, 11])[0]
    pred[0, t] = 0
    counts = mr.summarize(x, y, pred)
    assert counts["exact"] == 3 and counts["both_resume_pairs"] == 1
    assert counts["resume"]["immediate"] == 3


def test_cli_keeps_published_archive_separate(monkeypatch, tmp_path):
    assert mr.OUT.parts[-3:] == ("artifacts", "flow", "multirate.json")
    monkeypatch.setattr(mr, "OUT", tmp_path / "default.json")
    monkeypatch.setattr(mr, "run", lambda: {"result": 1})
    mr.main([])
    other = tmp_path / "nested" / "other.json"
    mr.main(["--output", str(other)])
    assert other.read_bytes() == mr.OUT.read_bytes()
