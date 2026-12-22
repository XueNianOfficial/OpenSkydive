"""Supervised pixel encoders for object values. No OCR calls or font matching."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import OUT

# Character slots cover the known desktop alphabet. Pad is also end-of-text.
ALPHABET = "_0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ-"
CHANNELS = 19
SLOTS = 7


def mail_boxes(mail):
    # Local visual crops at the application's native resolution. Registration via
    # the pale field background compensates for wrapping of the preceding letter.
    top = 43 + int(np.all(mail[:, 40] == [243, 246, 250], axis=-1).argmax())
    order = mail[top : top + 21, 45:112]
    return [
        np.stack([order[:, a : a + 10] for a in (28, 37, 47, 56)]),
        mail[None, top : top + 21, 189:245],
        mail[None, top : top + 21, 311:340],
        mail[None, top + 113 : top + 136, 94:114],
    ]


def document_boxes(doc):
    code = doc[74:113, 6:100]
    return [
        np.stack([code[:, a : a + 21] for a in (0, 22, 45, 67)]),
        doc[None, 5:36, 89:151],
    ]


def stock_boxes(stock):
    rows = np.stack([stock[y - 14 : y + 14] for y in (21, 85, 150, 214)])
    return [rows[:, :, 16:38], rows[:, :, 158:180], rows[:, :, 298:356]]


def regions(mail, stock, doc):
    boxes = mail_boxes(mail) + document_boxes(doc) + stock_boxes(stock)
    return [a[:, :, :, 0].copy() for a in boxes]


def stack(regions_list, device):
    return [
        torch.as_tensor(np.stack(xs), device=device).float() / 255
        for xs in zip(*regions_list)
    ]


def text_labels(strings, device):
    return torch.tensor(
        [[ALPHABET.index(c) for c in s.ljust(11, "_")] for s in strings], device=device
    )


def decode(chars):
    return "".join(ALPHABET[i] for i in chars).split("_", 1)[0]


def pad_slot(v):
    return F.pad(v, (0, 0, 0, SLOTS - v.size(-2)))


class ObjectNet(nn.Module):
    def __init__(self):
        super().__init__()
        shapes = [
            (21, 10),
            (21, 56),
            (21, 29),
            (23, 20),
            (39, 21),
            (31, 62),
            (28, 22),
            (28, 22),
            (28, 58),
        ]
        self.readers = nn.ModuleList(
            [
                nn.Sequential(nn.Linear(h * w, 64), nn.GELU(), nn.Linear(64, CHANNELS))
                for h, w in shapes
            ]
        )
        self.rank = nn.Sequential(
            nn.Linear(2 * CHANNELS, 48), nn.GELU(), nn.Linear(48, 1)
        )
        self.amount = nn.Sequential(
            nn.Linear(3 * CHANNELS, 96), nn.GELU(), nn.Linear(96, CHANNELS)
        )
        self.writers = nn.ModuleList(
            [nn.Linear(SLOTS * CHANNELS, 11 * len(ALPHABET)) for _ in range(5)]
        )

    def read(self, boxes, start=0):
        return [
            self.readers[i]((0.85 - x).relu().flatten(-2) * 3)
            for i, x in enumerate(boxes, start)
        ]

    def inventory(self, n, held, frozen, qty):
        scores = self.rank(torch.cat([n, frozen], -1)).squeeze(-1)
        p = scores.softmax(-1)
        selected = (n * p.unsqueeze(-1)).sum(1)
        amount = self.amount(torch.cat([qty, selected, held.sum(1)], -1))
        stock = torch.stack([F.pad(p, (0, CHANNELS - 4)), amount.softmax(-1)], 1)
        return pad_slot(stock), scores, amount

    def values(self, logits, qty):
        order, sku, rev, q, seal, station, n, held, frozen = [
            x.softmax(-1) for x in logits
        ]
        stock, scores, amount = self.inventory(n, held, frozen, qty)
        return (
            torch.stack(
                [
                    torch.cat([order, sku, rev, q], 1),
                    stock,
                    pad_slot(torch.cat([seal, station], 1)),
                ],
                1,
            ),
            scores,
            amount,
        )

    def write(self, memory):
        return torch.stack(
            [
                net(memory[..., idx, :, :].flatten(-2)).unflatten(
                    -1, (11, len(ALPHABET))
                )
                for idx, net in zip((0, 1, 0, 0, 2), self.writers)
            ],
            -3,
        )

    @classmethod
    def load(cls, device="cuda"):
        model = cls()
        model.load_state_dict(
            torch.load(OUT / "reader.pt", map_location="cpu", weights_only=True)
        )
        return model.eval().to(device)
