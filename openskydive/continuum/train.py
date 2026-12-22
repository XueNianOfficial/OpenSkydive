"""Train each temporal core on the same demonstrations, including object links."""

import torch
from torch.nn import functional as F

from ..motor import ACTIONS
from . import OUT, VARIANTS
from .policy import Policy, address


def labels(actions):
    writes = []
    links = []
    last = {}
    for i, op in enumerate(actions):
        src = {
            "type.sku": 1,
            "type.document": 1,
            "type.receipt": 1,
            "lot": 1,
            "type.amount": 2,
            "type.seal": 3,
            "site": 3,
        }.get(op)
        links.append(last[src] if src else -100)
        write = (
            1
            if not i or actions[i - 1] == "mail"
            else 2
            if op == "lot"
            else 3
            if actions[i - 1] == "read"
            else 0
        )
        if write:
            last[write] = i
        writes.append(write)
    return torch.tensor(writes), torch.tensor(links)


def batch(part):
    seqs = []
    for _, x, y, _ in torch.load(OUT / f"{part}.pt", weights_only=True):
        w, link = labels([ACTIONS[i] for i in y])
        seqs.append((x, y, w, link))
    x, y, w, link = [
        torch.nn.utils.rnn.pad_sequence(col, batch_first=True, padding_value=pad).cuda()
        for col, pad in zip(zip(*seqs), (0, -100, -100, -100))
    ]
    prev = F.pad(y[:, :-1].clamp_min(0), (1, 0), value=len(ACTIONS))
    t = torch.arange(y.shape[1], device=y.device)
    age = t[:, None] - t
    mask = (age <= 0) | (w[:, None, :] <= 0)
    return x, prev, y, w, link, age, mask


def loss(net, b, train):
    x, prev, y, w, link, age, mask = b
    if train:
        x = x + torch.randn_like(x) * 0.008
    act, write, q, k, *_ = net(x, prev)
    score = address(q, k, age).masked_fill(mask, -1e4)
    pairs = [(act, y), (write, w), (score, link)]
    if train:
        return sum(
            weight * F.cross_entropy(pred.transpose(1, 2), target)
            for (pred, target), weight in zip(pairs, (1, 0.65, 0.35))
        )
    return [
        int(((pred.argmax(-1) != target) & (target >= 0)).sum())
        for pred, target in pairs
    ]


def main():
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    train, dev = batch("train"), batch("dev")
    for kind in VARIANTS:
        torch.manual_seed(311)
        net = Policy(kind).cuda()
        opt = torch.optim.AdamW(net.parameters(), lr=0.003, fused=True)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 450, eta_min=0.0001)
        for i in range(450):
            opt.zero_grad(set_to_none=True)
            error = loss(net, train, True)
            error.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            schedule.step()
            if (i + 1) % 150 == 0:
                with torch.no_grad():
                    print(
                        kind,
                        i + 1,
                        float(error.detach()),
                        "dev errors",
                        loss(net, dev, False),
                    )
        torch.save(net.cpu().state_dict(), OUT / f"{kind}.pt")


if __name__ == "__main__":
    main()
