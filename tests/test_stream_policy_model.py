"""Only synthetic tensors. Tests do not require CUDA, a desktop or a downloaded checkpoint."""

import pytest
import torch

from openskydive.stream_policy.model import Policy, VARIANTS, WINDOW, encode_text, load_policy


def stream(t=8):
    rng = torch.Generator().manual_seed(901)
    rgb = torch.randint(256, (2, t, 64, 96, 3), dtype=torch.uint8, generator=rng)
    words = [["拖到蓝色", "", "停下", "继续", "", "改红色", "", ""],
             ["拖到红色", "", "", "改绿色", "稍等", "", "继续", ""]]
    messages = [row + [""] * (t - 8) for row in words]
    intervals = torch.randint(1, 4, (2, t), generator=rng) * 16
    prev = torch.randint(5, (2, t), generator=rng)
    return rgb, messages, intervals, prev


@pytest.mark.parametrize("variant", VARIANTS)
@torch.no_grad()
def test_causal_policy_uses_no_future(variant):
    net = Policy(variant).eval()
    rgb, text, dt, prev = stream()
    full, _ = net(rgb, encode_text(text), dt, prev)
    state, steps = None, []
    for i in range(rgb.shape[1]):
        pred, state = net.step(rgb[:, i], [row[i] for row in text], dt[:, i], prev[:, i], state)
        steps.append(pred)
    for name in full:
        torch.testing.assert_close(full[name], torch.stack([s[name] for s in steps], 1),
                                   rtol=1e-5, atol=5e-6)
    rgb[:, 4:] = 255 - rgb[:, 4:]
    text[0][4] = "换目标再次取消"
    dt[:, 4:] += 17
    prev[:, 4:] = (prev[:, 4:] + 1) % 5
    changed, _ = net(rgb, encode_text(text), dt, prev)
    for name in full:
        torch.testing.assert_close(full[name][:, :4], changed[name][:, :4], rtol=0, atol=0)


@torch.no_grad()
def test_history_is_bounded_and_external_clock_removed_in_control():
    batch, t = 2, WINDOW + 12
    rgb, text, dt, prev = stream(t)
    net = Policy("no_clock").eval()
    a, state = net(rgb, encode_text(text), dt, prev)
    b, _ = net(rgb, encode_text(text), dt + 900, prev)
    torch.testing.assert_close(a["action"], b["action"], rtol=0, atol=0)
    assert all(k.shape[2] == v.shape[2] == stamp.shape[1] == WINDOW for k,v,stamp in state.cache)
    assert state.command.shape[0] == batch
    step, _ = net.step(rgb[:, -1], ["", ""], dt[:, -1], prev[:, -1], state)
    ref, _ = net(torch.cat((rgb, rgb[:, -1:]), 1), encode_text([row + [""] for row in text]),
                 torch.cat((dt, dt[:, -1:]), 1), torch.cat((prev, prev[:, -1:]), 1))
    torch.testing.assert_close(step["action"], ref["action"][:, -1], rtol=1e-5, atol=5e-6)


def test_same_parameter_budget_and_rollout_logits():
    counts = [sum(p.numel() for p in Policy(v).parameters()) for v in VARIANTS]
    assert max(counts) / min(counts) < 1.01
    net = Policy()
    rgb, text, dt, prev = stream()
    out, _ = net(rgb, encode_text(text), dt, prev)
    assert out["target"].shape == (2, 8, 96)
    assert out["action"].shape == (2, 8, 5)
    torch.testing.assert_close(out["target"].exp().sum(-1), torch.ones(2, 8))
    loss = out["action"].square().mean() + out["target"].mean()
    loss.backward()
    for group in (net.vision, net.language, net.fast, net.blocks[0]):
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in group.parameters())
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in group.parameters())


@torch.no_grad()
def test_state_dict_checkpoint(tmp_path):
    net = Policy("hybrid").eval()
    path = tmp_path / "stream.pt"
    torch.save(dict(model=net.state_dict(), variant="hybrid", schema=1), path)
    restored = load_policy(path)
    assert not restored.training
    rgb, text, dt, prev = stream()
    args = rgb, encode_text(text), dt, prev
    torch.testing.assert_close(net(*args)[0], restored(*args)[0], atol=0, rtol=0)
