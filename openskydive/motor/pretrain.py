"""Auxiliary pixel-to-value and value-to-character objectives."""

import numpy as np
import torch
from torch.nn import functional as F

from . import OUT
from .objects import CHANNELS, ObjectNet, regions, stack, text_labels


def targets(y):
    lots = y[:, 12:].view(-1, 4, 3)
    n, held, frozen = lots.unbind(-1)
    avail = n.masked_fill(frozen.bool(), -1)
    limit = avail.amax(-1)
    amount = torch.minimum(y[:, 6] - held.sum(1), limit)
    best = avail == limit[:, None]
    return (
        [
            y[:, :4],
            y[:, 4:5],
            y[:, 5:6],
            y[:, 6:7],
            y[:, 7:11],
            y[:, 11:12],
            n,
            held,
            frozen,
        ],
        best,
        amount,
    )


def ce(x, y):
    return F.cross_entropy(x.flatten(0, -2), y.flatten())


def rehearse(model):
    # Random independent field combinations discourage copying a correlated digit.
    rng = np.random.default_rng(73)
    symbols = np.zeros((4096, 3, 7), dtype=np.int64)
    words = []
    for slots in symbols:
        slots[0] = [
            *rng.integers(0, 10, 4),
            rng.integers(4),
            rng.integers(2, 9),
            rng.integers(6, 12),
        ]
        slots[1, :2] = [rng.integers(4), rng.integers(1, 12)]
        slots[2, :5] = [*rng.integers(0, 10, 4), rng.integers(4)]
        order = "YG-" + "".join(map(str, slots[0, :4]))
        words.extend(
            [
                ("TC-24", "OP-16", "DS-08", "PW-32")[slots[0, 4]],
                str(slots[1, 1]),
                order + "-R" + str(slots[0, 5]),
                order + "-ACK",
                "".join(map(str, slots[2, :4])),
            ]
        )
    codes = F.one_hot(torch.as_tensor(symbols, device="cuda"), CHANNELS).float()
    codes[:, 1, 2:] = 0
    codes[:, 2, 5:] = 0
    truth = text_labels(words, "cuda").view(-1, 5, 11)
    opt = torch.optim.AdamW(model.writers.parameters(), lr=0.025, fused=True)
    for _ in range(450):
        i = torch.randint(len(codes), (192,), device="cuda")
        loss = ce(model.write(codes[i]), truth[i])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()


def main():
    torch.set_num_threads(2)
    torch.manual_seed(194)
    data = np.load(OUT / "objects.npz")
    # The first viewport resize can leave one browser frame at the old offset.
    states = [
        regions(*a) for a in zip(data["mail"][1:], data["stock"][1:], data["docs"][1:])
    ]
    crops = stack(states, "cuda")
    y = torch.as_tensor(data["labels"][1:], device="cuda").long()
    labels, best, amount = targets(y)
    words = []
    for row, n in zip(y.tolist(), amount.tolist()):
        order = "YG-" + "".join(map(str, row[:4]))
        words.append(
            [
                ("TC-24", "OP-16", "DS-08", "PW-32")[row[4]],
                str(n),
                order + "-R" + str(row[5]),
                order + "-ACK",
                "".join(map(str, row[7:11])),
            ]
        )
    texts = text_labels([s for group in words for s in group], "cuda").view(-1, 5, 11)
    model = ObjectNet().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=0.004, fused=True)
    for i in range(1050):
        idx = torch.randint(360, (96,), device="cuda")
        pixels = [v[idx] for v in crops]
        logits = model.read([x + torch.randn_like(x) * 0.012 for x in pixels])
        loss = sum(ce(x, t[idx]) for x, t in zip(logits, labels))
        value, scores, a = model.values(logits, F.one_hot(y[idx, 6], CHANNELS).float())
        loss += ce(scores, best[idx].float().argmax(1)) * 0.1
        loss -= (
            scores.log_softmax(-1)
            .masked_fill(~best[idx], -torch.inf)
            .logsumexp(1)
            .mean()
        )
        loss += ce(a, amount[idx])
        loss += 4 * ce(model.write(value), texts[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if (i + 1) % 250 == 0:
            print(i + 1, round(loss.item(), 4))
    rehearse(model)
    with torch.no_grad():
        logits = model.read(crops)
        values, scores, a = model.values(logits, logits[3][:, 0].softmax(-1))
        words = model.write(values).argmax(-1)
        for ids in (slice(360), slice(360, None)):
            print(
                "field misses",
                [
                    int((p[ids].argmax(-1) != t[ids]).sum())
                    for p, t in zip(logits, labels)
                ],
            )
            print(
                "text misses",
                (words[ids] != texts[ids]).any(-1).sum(0).tolist(),
                "bad row",
                int((~best[ids].gather(1, scores[ids].argmax(1, keepdim=True))).sum()),
            )
    torch.save(model.state_dict(), OUT / "reader.pt")


if __name__ == "__main__":
    main()
