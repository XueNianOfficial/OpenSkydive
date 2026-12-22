"""Fit the model on successful actions from rendered, independent simulator worlds."""

import json
import random

import numpy as np
import torch
from safetensors.torch import save_file
from torch.nn import functional as F

from ..pixels.agent import load_models
from ..pixels.panel import DIRECTIONS, Panel
from .model import OUT, STAY, Transition, features


def collect(count, seed):
    rng = random.Random(seed)
    for i in range(count):
        panel = Panel(seed + i, n=7)
        for _ in range(24):
            panel.cargo = rng.choice((1, 1, 2, 3))
            before = panel.screen()
            pos = panel.pos
            x, y = rng.choice(sorted(panel.adj[pos]))
            dx, dy = x - pos[0], y - pos[1]
            a = DIRECTIONS.index((dx, dy))
            panel.click((120 + 48 * dx, 120 + 48 * dy))
            yield before, panel.screen(), a
        for p, kind in panel.roles.items():
            panel.pos = p
            panel.cargo = 1 if kind != 4 else rng.choice((2, 3))
            before = panel.screen()
            panel.click((120, 120))
            yield before, panel.screen(), STAY


@torch.no_grad()
def data(vision, count, seed, device):
    pictures, targets, actions = [], [], []

    def encode(arr):
        x = torch.from_numpy(np.stack(arr)).to(device)
        x = x.reshape(-1, 5, 48, 5, 48, 3).transpose(2, 3).reshape(-1, 48, 48, 3)
        role, inventory, gates = vision.perceive(x)
        v = features(x, role.softmax(-1), gates.sigmoid()).reshape(len(arr), 25, -1)
        return v, inventory.reshape(len(arr), 25, 5)[:, 12].softmax(-1)

    chunks = []
    for t, (before, after, a) in enumerate(collect(count, seed)):
        pictures.append(before)
        targets.append(after)
        actions.append(a)
        if len(actions) == 64 or t + 1 == count * 27:
            chunks.append(
                (
                    *encode(pictures),
                    *encode(targets),
                    torch.tensor(actions, device=device),
                )
            )
            pictures, targets, actions = [], [], []
    return tuple(torch.cat(xs) for xs in zip(*chunks, strict=True))


def coverage(device):
    # Only training/evaluation sees this mask. No source index labels.
    y, x = torch.meshgrid(torch.arange(5), torch.arange(5), indexing="ij")
    return torch.stack(
        [
            ((x + dx >= 0) & (x + dx < 5) & (y + dy >= 0) & (y + dy < 5)).flatten()
            for dx, dy in (*DIRECTIONS, (0, 0))
        ]
    ).to(device)


def loss_parts(net, batch, covered):
    x, inv, y, out, a = batch
    pred, state, unknown = net(x, inv, a)
    visible = covered[a]
    # Predict the overlapping semantic and texture channels. The player
    # overlay is allowed to change, so use a robust photometric error.
    semantic = (pred[:, :, :9] - y[:, :, :9]).square().mean(-1)
    photo = (pred[:, :, 9:] - y[:, :, 9:]).abs().mean(-1)
    matching = ((semantic + 0.01 * photo) * visible).mean()
    return (
        matching * 12
        + F.cross_entropy(state, out.argmax(-1))
        + F.binary_cross_entropy_with_logits(unknown, (~visible).float()) * 0.1
    )


def main():
    torch.manual_seed(6031)
    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    vision = load_models()[0].to(device)
    train = data(vision, 112, 12000, device)
    test = data(vision, 24, 13400, device)
    net = Transition().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.009)
    covered = coverage(device)
    for i in range(600):
        inds = torch.randint(len(train[-1]), (128,), device=device)
        loss = loss_parts(net, [x[inds] for x in train], covered)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if i % 150 == 0:
            print(i, float(loss.detach()), flush=True)
    with torch.no_grad():
        x, inv, y, out, a = test
        pred, state, unknown = net(x, inv, a)
        valid = covered[a]

        def measure(z):
            # Ground truth for roles and ports is the frozen perception on the actual next frame.
            correct = (z[:, :, :5].argmax(-1) == y[:, :, :5].argmax(-1)) & (
                (z[:, :, 5:9] > 0.5) == (y[:, :, 5:9] > 0.5)
            ).all(-1)
            return {
                "patches": int(valid.sum()),
                "semantic_correct": int(correct[valid].sum()),
                "texture_mae": float((z[:, :, 9:] - y[:, :, 9:]).abs()[valid].mean()),
            }

        report = {
            "train": len(train[-1]),
            "test": len(a),
            "parameters": sum(p.numel() for p in net.parameters()),
            "device": device,
            "steps": i + 1,
            "prediction": measure(pred),
            "repeat": measure(x),
            "inventory_correct": int((state.argmax(-1) == out.argmax(-1)).sum()),
            "repeat_inventory": int((inv.argmax(-1) == out.argmax(-1)).sum()),
            "coverage_errors": int(((unknown > 0) == valid).sum()),
        }
    print(report)
    OUT.mkdir(exist_ok=True, parents=True)
    save_file(net.state_dict(), OUT / "transition.safetensors")
    (OUT / "training.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
