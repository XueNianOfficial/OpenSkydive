"""CPU-only synthetic tests: causal reuse, gradients and batch isolation."""
import json

import numpy as np
import pytest
import torch

from openskydive.desktop_policy.data import Partition, distinct_batches, minibatch
from openskydive.desktop_policy.loss import change_target, class_weights, objective
from openskydive.desktop_policy.model import (
    CLASSES, HISTORY, HEIGHT, WIDTH, LENGTH, SIZES, Policy, encode_history, encode_text, load_policy,
)


def batch(n=3):
    g = torch.Generator().manual_seed(186)

    def rgb():
        return torch.randint(256, (n, HEIGHT, WIDTH, 3), dtype=torch.uint8, generator=g)
    return dict(rgb=rgb(), tokens=encode_text(["打开下一页。"] * n),
                history=encode_history([[{"action": "click", "xy": [.2, .7], "xy_valid": True}]]*n),
                prev_rgb=rgb(), prev_valid=torch.tensor([i % 2 == 0 for i in range(n)]),
                dt_ms=torch.arange(1, n+1, dtype=torch.float32)*180)


def labels(n=3):
    return dict(action=torch.tensor([0, 5, -100]), point=torch.tensor([True, False, False]),
                xy=torch.tensor([[.302, .63], [0., 0.], [0., 0.]]),
                next_rgb=torch.randint(256, (n, HEIGHT, WIDTH, 3), dtype=torch.uint8),
                next_valid=torch.tensor([True, False, True]))


def same_outputs(a, b):
    for k in a:
        torch.testing.assert_close(a[k], b[k], rtol=1e-5, atol=2e-5)


@pytest.mark.parametrize("size", SIZES)
def test_all_parameters_participate_and_have_finite_gradients(size):
    torch.manual_seed(127)
    net = Policy(size)
    x, y = batch(), labels()
    out = net(**x)
    assert out["action"].shape == (3, 9)
    assert out["heatmap"].shape == (3, 28, 48)
    assert out["change"].shape == (3, 14, 24)
    assert out["xy"].shape == (3, 2)
    assert torch.all((out["xy"] >= 0) & (out["xy"] <= 1))
    loss, metrics = objective(out, x["rgb"], y, class_weights(torch.arange(1, 10)))
    assert all(torch.isfinite(value) for value in metrics.values())
    loss.backward()
    for name, p in net.named_parameters():
        assert p.grad is not None, name
        assert torch.isfinite(p.grad).all(), name
        assert p.grad.abs().sum() > 0, name
    assert not any(isinstance(m, torch.nn.modules.batchnorm._BatchNorm) for m in net.modules())
    n = sum(p.numel() for p in net.parameters())
    lo, hi = {"small": (.5, 1), "medium": (4, 6), "large": (20, 35)}[size]
    assert lo*1e6 < n < hi*1e6


def test_neighbor_and_video_cannot_affect_another_prediction_or_gradient():
    # Intentionally put a temporal successor in another row in training mode.
    torch.manual_seed(150)
    net = Policy().train()
    x = batch()
    x["prev_rgb"][1] = x["rgb"][0]
    x["prev_valid"][1] = True
    out = net(**x)
    param = next(net.visual.parameters())
    grad = torch.autograd.grad(out["action"][0].sum(), param)[0]
    modified = {k: v.clone() for k, v in x.items()}
    for k in modified:
        modified[k][1:] = 0
    other = net(**modified)
    compare = torch.autograd.grad(other["action"][0].sum(), param)[0]
    same_outputs({k: v[:1] for k, v in out.items()}, {k: v[:1] for k, v in other.items()})
    torch.testing.assert_close(grad, compare)
    assert not torch.allclose(out["action"][1:], other["action"][1:])


@torch.inference_mode()
def test_masked_fields_are_inert_in_network_and_supervision():
    x = batch()
    y = labels()
    net = Policy().eval()
    x["prev_valid"][:] = False
    x["history"][:, -1, 3] = 0
    a = net(**x)
    cost, _ = objective(a, x["rgb"], y, torch.ones(9))
    x["prev_rgb"].zero_()
    x["dt_ms"] += 333
    x["history"][:, :, 1:3] = .999
    y["xy"][1:] = .8
    y["next_rgb"][1].zero_()
    b = net(**x)
    same_outputs(a, b)
    torch.testing.assert_close(cost, objective(b, x["rgb"], y, torch.ones(9))[0])


@torch.inference_mode()
def test_online_matches_rebuilt_prefix_on_updates_gaps_and_reset():
    net = Policy().eval()
    frames = batch(12)["rgb"]
    history = torch.zeros(1, HISTORY, 4)
    state = None
    for i in range(12):
        reset = i in (0, 10)
        update = i in (0, 4, 10)
        if reset:
            state = None
            history.zero_()
            previous = None
        else:
            previous = torch.tensor([[1., i/12., .4, 1.]])
            history = torch.cat((history[:, 1:], previous[:, None]), 1)
        if update:
            text = encode_text(["调整字体大小" if not i else "停止并改为下一步" + str(i)])
        current = frames[i:i+1]
        prior = frames[max(0, i-1):max(0, i-1)+1]
        valid = torch.tensor([not reset and i != 6])
        dt = torch.tensor([float(i*12)])
        expected = net(current, text, history, prior, valid, dt)
        actual, state = net.step(current, text if update else None, previous, dt, state,
                                 prev_valid=valid)
        same_outputs(actual, expected)
        assert torch.equal(state.history, history)
        assert state.history.shape == (1, 8, 4)


def test_utf8_and_history_contract():
    words = encode_text(["中文", "a"*255+"界", ""])
    assert words.shape == (3, LENGTH)
    assert bytes((words[0, :6]-1).tolist()) == "中文".encode()
    assert words[1, -1] == 0 and not words[2].any()
    h = encode_history([[dict(action="unknown", xy_valid=True, xy=[1, 1]),
                         dict(action="type", xy_valid=True, xy=[.1, .8])]])
    assert not h[:, :-1].any() and not h[:, :, 1:].any()
    assert h[0, -1, 0] == CLASSES.index("type")+1
    with pytest.raises(ValueError):
        encode_history([[dict(action="malformed", xy_valid=False)]])


def test_checkpoint(tmp_path):
    policy = Policy("small")
    pt = tmp_path / "test.pt"
    torch.save(dict(schema="desktop_policy_v1", size="small", classes=CLASSES,
                    model=policy.state_dict()), pt)
    restored = load_policy(pt)
    assert not restored.training and restored.size == "small"


def fixture(root, kind, *, cross=False):
    f = root / kind
    f.mkdir()
    arr = np.zeros((10, HEIGHT, WIDTH, 3), np.uint8)
    for i in range(10):
        arr[i].fill(i*20)
    np.save(f / "frames.npy", arr, allow_pickle=False)
    rows = []
    for idx in (1, 2, 3, 6, 7, 8):
        row = dict(index=idx, step=idx, split="train", box=[0, 0, WIDTH, HEIGHT],
                   previous_index=-1 if idx in (1, 6) else idx-1)
        source = str(idx > 5)
        if kind == "agentnet":
            row.update(trajectory=source, action="click", xy=[.1, .9], xy_valid=True,
                       instruction="下一页", instruction_valid=True, history=[])
        else:
            row.update(video=source, pts_s=idx * .125)
        rows.append(row)
    if cross:
        rows[2]["previous_index"] = 0
    path = f / "train.jsonl"
    path.write_text("".join(json.dumps(r)+"\n" for r in rows), encoding="utf8")
    return rows


def test_subset_loader_and_labels_are_separate(tmp_path):
    rows = fixture(tmp_path, "agentnet")
    fixture(tmp_path, "video")
    a, v = (Partition(tmp_path, kind, "train") for kind in ("agentnet", "video"))
    assert v.eligible.tolist() == [1, 4]
    x, y = minibatch(a, [0, 1], v, v.eligible)
    assert set(x) == {"rgb", "tokens", "history", "prev_rgb", "prev_valid", "dt_ms"}
    assert x["rgb"][:, 0, 0, 0].tolist() == [20, 40, 40, 140]
    assert x["prev_rgb"][:, 0, 0, 0].tolist() == [0, 20, 20, 120]
    assert y["next_rgb"][:, 0, 0, 0].tolist() == [40, 60, 60, 160]
    assert y["action"].tolist() == [0, 0, -100, -100]
    assert x["dt_ms"].tolist() == [0., 0., 125., 125.]
    ref = a.observe([1])
    rows[1].update(action="drag", xy=[.6, .1], description="forbidden")
    rows[2].update(action="stop", xy_valid=False)
    (tmp_path / "agentnet/train.jsonl").write_text(
        "".join(json.dumps(r)+"\n" for r in rows), encoding="utf8")
    edited = Partition(tmp_path, "agentnet", "train").observe([1])
    for key in ref:
        assert np.array_equal(ref[key], edited[key])
    for block in distinct_batches(a, 2, 11, seed=18):
        assert len(set(a.sources[block])) == 2
    with pytest.raises(ValueError):
        Partition(tmp_path, "agentnet", "test")
    with pytest.raises(IndexError):
        a.observe([-1])


def test_bad_adjacency_and_change_scaling(tmp_path):
    fixture(tmp_path, "video", cross=True)
    with pytest.raises(ValueError, match="previous_index"):
        Partition(tmp_path, "video", "train")
    rgb = torch.zeros(1, HEIGHT, WIDTH, 3, dtype=torch.uint8)
    future = rgb.clone()
    future[:, :16, :16] = 255
    truth = change_target(rgb, future)
    assert truth[0, 0, 0] == 1 and truth.sum() == 1
