"""CPU-only causality, clock interventions, gradient and checkpoint checks."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from openskydive.stream_clock.arena import TASKS, demo_batch
from openskydive.stream_clock.model import (
    ActionClock, Policy, SCALE_MS, TIME, VARIANTS, decimal_features, encode_text,
    load_policy, scan,
)
from openskydive.stream_clock.train import digest, objective, sources, tensorize, train


def example():
    demo = demo_batch(7, np.random.default_rng(22), split="train", tasks=TASKS,
                      hold_ms=[80, 120, 160, 200, 0, 160, 200])
    inputs, labels = tensorize(demo, "cpu")
    return inputs, labels, demo["text"]


def test_place_features_are_unit_independent():
    text = [["", "1", "先按160毫秒", "单号160", "200", "28 和17", "6600"]]
    out = decimal_features(encode_text(text))
    assert (out[..., 0] * SCALE_MS).tolist() == [[0., 1., 160., 160., 200., 45., 6600.]]
    assert torch.equal(out[:, 2], out[:, 3])


def test_parallel_prefix_is_the_same_recurrence_across_chunks():
    g = torch.Generator().manual_seed(825)
    keep = -torch.rand(2, 80, TIME, generator=g)
    write = torch.randn(2, 80, TIME, generator=g)
    initial = torch.randn(2, TIME, generator=g)
    y = scan(keep, write, initial)
    h, rows = initial, []
    for t in range(80):
        h = keep[:, t].exp() * h + write[:, t]
        rows.append(h)
    torch.testing.assert_close(y, torch.stack(rows, 1), atol=1e-5, rtol=1e-5)
    after = scan(keep[:, 41:], write[:, 41:], y[:, 40])
    torch.testing.assert_close(y[:, 41:], after, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("variant", VARIANTS)
@torch.no_grad()
def test_policy_is_causal_and_online_matches_vectorized(variant):
    torch.manual_seed(81)
    net = Policy(variant).eval()
    (rgb, ids, dt, prev), _, words = example()
    full, _ = net(rgb, ids, dt, prev)
    state, steps = None, []
    for i in range(rgb.shape[1]):
        obs = [row[i] for row in words]
        out, state = net.step(rgb[:, i], obs, dt[:, i], prev[:, i], state)
        steps.append(out)
    mutated = [rgb.clone(), ids.clone(), dt.clone(), prev.clone()]
    mutated[0][:, 4:] = 255 - mutated[0][:, 4:]
    mutated[1][:, 4:] = 0
    mutated[2][:, 4:] += 90
    mutated[3][:, 4:] = 2
    other, _ = net(*mutated)
    for key, value in full.items():
        torch.testing.assert_close(value, torch.stack([s[key] for s in steps], 1),
                                   rtol=2e-5, atol=4e-4)
        torch.testing.assert_close(value[:, :4], other[key][:, :4], rtol=0, atol=0)
    assert state.clock.shape == state.request.shape == (len(words), TIME)


@torch.no_grad()
def test_removed_clock_has_no_dt_route_and_nonintegral_channel_does_not_carry():
    (rgb, ids, dt, prev), _, _ = example()
    frozen = Policy("no_clock").eval()
    a, sa = frozen(rgb, ids, dt, prev)
    b, sb = frozen(rgb, ids, dt + 111, prev)
    for k in a:
        torch.testing.assert_close(a[k], b[k], atol=0., rtol=0.)
    assert torch.equal(sa.clock, sb.clock)
    assert torch.equal(sa.stamp, sb.stamp)
    timer = ActionClock().eval()
    feedback = torch.randn(2, 3, 16)
    intervals = torch.tensor([[0., 14., 30.], [0., 14., 30.]])
    x = torch.zeros(2, TIME)
    y = torch.ones(2, TIME)
    for carry in (False, True):
        a = timer(feedback, intervals, x, integrate=carry)
        b = timer(feedback, intervals, y, integrate=carry)
        assert torch.equal(a, b) != carry
        late = timer(feedback, intervals+1, x, integrate=carry)
        assert not torch.equal(a, late)


def test_same_budget_and_all_modules_receive_gradients():
    inputs, labels, _ = example()
    sizes = []
    for variant in VARIANTS:
        torch.manual_seed(93)
        net = Policy(variant)
        sizes.append(sum(p.numel() for p in net.parameters()))
        pred, _ = net(*inputs)
        loss, parts = objective(pred, labels, aux=variant != "no_aux")
        if variant == "no_aux":
            assert loss == parts["behavior_loss"]
        loss.backward()
        assert torch.isfinite(torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True))
        assert all(p.grad is not None for p in net.parameters())
        for module in (net.timer, net.request_memory, net.vision, net.language, net.blocks[0]):
            assert sum(p.grad.abs().sum() for p in module.parameters()) > 0
    assert max(sizes) / min(sizes) < 1.01


def test_checkpoint_smoke_and_independent_guard_trace(tmp_path):
    out = tmp_path / "smoke"
    args = SimpleNamespace(device="cpu", variant="integral", seed=28586, batch=4,
                           warmup=1, steps=2, lr=.002, save_every=2, report=1,
                           dev_cells=1, dev_seed=452, lock=None, until=None, out=str(out))
    train(args)
    result = json.loads((out / "result.json").read_text())
    config = json.loads((out / "run.json").read_text())
    final = result["model_hashes"][-1]
    assert result["complete"] and config["hashes"] == sources()
    assert result["manifest"] == digest(out / "run.json")
    assert result["curve_sha256"] == digest(out / "curve.jsonl")
    assert result["dev_trace_sha256"] == digest(out / "dev-rollouts.npz")
    assert final["step"] == 2 and digest(out / final["file"]) == final["sha256"]
    assert not final["dev"]["guard"] and final["guard"]["guard"]
    assert final["dev"]["n"] == final["guard"]["n"] == 28
    assert sum(sum(r.values()) for r in result["per_task_duration"].values()) == 8
    assert not load_policy(out / final["file"]).training
    with np.load(out / "dev-rollouts.npz", allow_pickle=False) as trace:
        assert np.array_equal(trace["raw_action"], trace["raw_raw_action"])
        assert np.array_equal(trace["guard_blocked"],
                              trace["guard_action"] != trace["guard_raw_action"])
