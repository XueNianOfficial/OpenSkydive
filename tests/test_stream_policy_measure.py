"""Check the synchronized benchmark and the trace reader on synthetic data."""
import json

import numpy as np
import pytest
import torch

from openskydive.stream_policy.arena import TASKS, make_schedule
from openskydive.stream_policy.evaluate import rollout, summarize, torch_predict
from openskydive.stream_policy.model import Policy
from tools.stream_policy_bench import describe, measure, timed_stats
from tools.stream_policy_replay import frames
from tools.stream_policy_report import sha


def test_measured_policy_matches_streaming_api_and_replays(tmp_path):
    rng = np.random.default_rng(999)
    torch.manual_seed(98)
    device = torch.device("cpu")
    policy = Policy().eval()
    plan = make_schedule(8, rng, split="dev", tasks=TASKS)
    trace, dev, timed = measure(policy, device, plan)
    calls = []
    predict = torch_predict(policy, device)

    def step(*args):
        act, aim, state = predict(*args)
        calls.append((act[0], aim[0]))
        return act, aim, state

    for i in range(len(plan)):
        one = plan.subset(np.array([i]))
        hist = rollout(one, step)
        row = summarize(one, hist)
        assert row["success"] == int(trace["episode_success"][i])
    np.testing.assert_array_equal(calls, np.stack((trace["action"], trace["target"]), axis=1))
    assert dev["success"] == int(trace["episode_success"].sum())
    assert timed_stats(timed)["n"] == 1
    stats = describe(trace["group"], trace["timings_ns"])
    assert stats["all"]["transfer"]["p95"] == 0
    assert stats["start"]["loop"]["n"] == len(plan)
    assert stats["all"]["loop"]["n"] == len(calls)

    path = tmp_path / "test.npz"
    np.savez_compressed(path, **trace)
    meta = {"trace": path.name, "trace_sha256": sha(path)}
    path.with_suffix(".json").write_text(json.dumps(meta), "utf8")
    rows = list(frames(path, 0, full=True))
    assert len(rows) == int((trace["episode"] == 0).sum())
    assert len(rows[0]["out_target"]) == 96
    assert len(rows[0]["action_logits"]) == 5
    assert rows[0]["instruction"]
    assert rows[-1]["tick"] == len(rows) - 1
    with pytest.raises(ValueError, match="episode index"):
        list(frames(path, 16))
    with path.open("ab") as f:
        f.write(b"corrupted")
    with pytest.raises(ValueError, match="trace hash"):
        list(frames(path, 0))


def test_early_missing_and_delayed_releases_are_not_pooled():
    r = timed_stats([
        {"elapsed_ms": 117, "extra_frames": None},
        {"elapsed_ms": None, "extra_frames": None},
        {"elapsed_ms": 150, "extra_frames": 2},
        {"elapsed_ms": 130, "extra_frames": 0},
    ])
    assert r["n"] == 4
    assert r["no_measured_release"] == r["early"] == r["on_first_eligible"] == r["delayed"] == 1
    assert r["extra_frames"] == 2
