"""Checks for balanced schedules, lexical cache isolation and replay integrity."""
from collections import Counter

import numpy as np
import pytest
import torch

from openskydive.stream_clock.evaluate import (
    development_plan, rollout, summarize, torch_predict,
)
from openskydive.stream_clock.model import Policy, VARIANTS
from openskydive.stream_policy.model import _encode
from tools.stream_clock_bench import Capture, orders, plans, prewarm, save_run
from tools.stream_clock_compare import replay
from tools.stream_clock_pairs import paired
from tools.stream_clock_report import verify_trace
from tools.stream_policy_replay import frames


def test_williams_orders_and_development_only_schedule_balance():
    for seed_position in range(3):
        rows = orders(seed_position)
        assert len(rows) == 14
        assert all(set(row) == set(VARIANTS) for row in rows)
        for slot in range(7):
            assert set(Counter(row[slot] for row in rows).values()) == {2}
        pairs = Counter((a, b) for row in rows for a, b in zip(row[:-1], row[1:]))
        assert len(pairs) == 42 and set(pairs.values()) == {2}
    config = dict(timing=dict(per_model=196, warmup_per_model=28, dev_seed=91212,
                              warmup_seed=9532, shuffle_seed=17144, blocks=14, per_block=14),
                  development=dict(ms=[0, 90, 150, 190]))
    main, warm, rows = plans(config)
    assert main.split == warm.split == "dev"
    assert rows.shape == (14, 14)
    assert np.array_equal(np.sort(rows.ravel()), np.arange(len(main)))
    assert set(Counter(zip(main.task, main.hold_ms)).values()) == {7}
    assert set(Counter(zip(warm.task, warm.hold_ms)).values()) == {1}


def test_matched_counts_keep_training_seeds_separate():
    a = [[1, 1, 0, 1], [1, 0, 0, 0]]
    b = [[1, 0, 0, 0], [1, 0, 0, 1]]
    result = paired(a, b)
    assert result["left_only"] == 2 and result["right_only"] == 1
    assert result["both"] == 2 and result["neither"] == 3
    assert result["delta_counts_by_seed"] == [2, -1]
    assert result["delta_pp"] == 12.5


def test_interleaved_capture_matches_online_and_keeps_cache_private(tmp_path):
    torch.manual_seed(201)
    net = Policy().eval()
    device = torch.device("cpu")
    plan = development_plan(1).subset([0, 0])
    prewarm(net, device, plan)
    capture = Capture(net, device, plan)
    capture.block([0], 0, 0)
    _encode.cache_clear()
    _encode("unrelated prior message")
    capture.block([1], 1, 4)
    record = dict(key="unit", variant="integral", seed=201, sha256="test")
    result, _ = save_run(tmp_path, record, capture)
    stats = result["timing_ms"]
    assert stats["new"]["loop"]["n"] == 1
    assert stats["cached"]["loop"]["n"] == 1
    assert stats["all"]["transfer"]["p95"] == 0
    expected = summarize(plan, rollout(plan, torch_predict(net, device)))
    assert result["scores"] == expected
    restored = list(frames(tmp_path / result["trace"], 1, full=True))
    assert restored[0]["instruction"]
    assert "out_request_ms" in restored[0]
    assert "out_remaining_ms" in restored[0]
    with np.load(tmp_path / result["trace"], allow_pickle=False) as archive:
        rebuilt, pairs, _ = replay(plan, archive, "cpu", [0, 4], np.asarray([[0], [1]]))
    assert rebuilt == expected
    assert len(pairs) == stats["all"]["loop"]["n"]
    with pytest.raises(ValueError, match="duplicate episode"):
        capture.block([0], 1, 4)


def test_recorded_trajectory_replay_detects_tampering(tmp_path):
    plan = development_plan(1).subset([0, 1, 2])

    def wait(rgb, text, dt, prev, state):
        return np.zeros(len(rgb), dtype=int), np.zeros(len(rgb), dtype=int), None

    hist = rollout(plan, wait)
    score = dict(split="dev", guard=False, **summarize(plan, hist))
    path = tmp_path / "record.npz"
    fields = {"raw_" + k: v for k, v in hist.items() if k != "outcome"}
    np.savez(path, **fields)
    with np.load(path, allow_pickle=False) as archive:
        verify_trace(archive, plan, False, score)
    fields["raw_cursor"][0, 2] = -1
    np.savez(path, **fields)
    with np.load(path, allow_pickle=False) as archive:
        with pytest.raises(ValueError, match="inconsistent trace"):
            verify_trace(archive, plan, False, score)
