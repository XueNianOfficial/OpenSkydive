"""Demonstration generator is used exclusively to supervise the policy."""

import random

import torch
from torch.nn import functional as F

from . import OUT, VARIANTS
from .language import INTENTS
from .policy import KEY, OPS, Core, features


def demo(kind, n):
    return {
        "hover": ["move"],
        "click": ["move", "click"],
        "shift": ["move", "shift_down", "click", "shift_up"],
        "drag": ["move", "down", "move", "up"],
        "type": ["move", "click", "ctrl_down", "press_a", "ctrl_up"]
        + ["char_down", "char_up"] * n
        + ["enter"],
        "draw": ["move", "down", "move", "move", "up"],
        "store": ["remember"],
        "recall": ["move", "click"],
    }[kind] + ["done"]


def motor_data():
    rng = random.Random(17)
    data = []
    for kind in INTENTS:
        for n in range(1, 9):
            prev = None
            moves = held = mouse = 0
            for op in demo(kind, n):
                x = features(
                    kind,
                    prev,
                    moves,
                    n if kind == "type" else 0,
                    mouse,
                    held,
                    torch.zeros(KEY),
                    torch.zeros(2),
                )
                data.append((x, OPS.index(op)))
                moves += op == "move"
                if op == "down":
                    mouse = 1
                if op == "up":
                    mouse = 0
                if op.endswith("_down"):
                    held = 1
                if op.endswith("_up"):
                    held = 0
                if op == "char_up":
                    n -= 1
                prev = op
    # Vary order between instructions, preserve adjacency inside an instruction.
    episodes = []
    for _ in range(128):
        i = 0
        sequences = []
        while i < len(data):
            j = i
            while data[j][1] != OPS.index("done"):
                j += 1
            sequences.append(data[i : j + 1])
            i = j + 1
        rng.shuffle(sequences)
        episodes.append([v for seq in sequences for v in seq])
    x = torch.stack([torch.stack([x for x, _ in row]) for row in episodes]).cuda()
    y = torch.tensor([[y for _, y in row] for row in episodes], device="cuda")
    return x, y


def sample(data, t=80, b=64):
    xs, ys = data
    row = torch.randint(len(xs), (b, 1), device="cuda")
    index = torch.randint(xs.size(1) - t, (b, 1), device="cuda") + torch.arange(
        t, device="cuda"
    )
    x = xs[row, index]
    y = ys[row, index]
    # Two or more writes with separate keys and a late random read.
    keys = F.normalize(torch.randn(b, 4, KEY, device="cuda"), dim=-1)
    values = F.normalize(torch.randn(b, 4, 2, device="cuda"), dim=-1)
    batch = torch.arange(b, device="cuda")
    when = torch.randint(t // 8, (b, 4), device="cuda") + torch.arange(
        4, device="cuda"
    ) * (t // 6)
    probe = torch.randint(2 * t // 3, t, (b,), device="cuda")
    idx = torch.randint(4, (b,), device="cuda")
    x[batch[:, None], when] = 0
    x[batch[:, None], when, INTENTS.index("store")] = 1
    x[batch[:, None], when, len(INTENTS) + len(OPS)] = 1
    x[batch[:, None], when, -KEY - 2 : -2] = keys
    x[batch[:, None], when, -2:] = values
    y[batch[:, None], when] = OPS.index("remember")
    query = keys[batch, idx]
    target = values[batch, idx]
    x[batch, probe] = 0
    x[batch, probe, INTENTS.index("recall")] = 1
    x[batch, probe, len(INTENTS) + len(OPS)] = 1
    x[batch, probe, -KEY - 2 : -2] = query
    y[batch, probe] = OPS.index("move")
    return x, y, batch, probe, query, target, keys, values, idx


def main():
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    data = motor_data()
    for kind in VARIANTS:
        torch.manual_seed(1207)
        net = Core(kind).cuda()
        opt = torch.optim.AdamW(net.parameters(), lr=0.003, fused=True)
        for i in range(650):
            x, y, b, p, q, target, keys, values, idx = sample(data)
            ops, colors, _ = net(x)
            short = colors[b, p]
            long, scores = net.retrieve(q, keys, values, short)
            motor = F.cross_entropy(ops.transpose(1, 2), y)
            loss = (
                motor
                + F.mse_loss(short, target)
                + 2 * F.mse_loss(long, target)
                + 0.1 * F.cross_entropy(scores, idx)
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            if i in [199, 449, 649]:
                print(
                    kind,
                    i + 1,
                    "motor err",
                    float((ops.argmax(-1) != y).float().mean()),
                    "recall mse",
                    float(F.mse_loss(short.detach(), target)),
                    float(net.gate.detach().sigmoid()),
                )
        torch.save(net.cpu().state_dict(), OUT / f"{kind}.pt")


if __name__ == "__main__":
    main()
