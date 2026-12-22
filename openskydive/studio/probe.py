"""Paired delayed retrieval with previously unseen, independently sampled bindings."""

import json

import torch
from torch.nn import functional as F

from . import ROOT, VARIANTS
from .policy import INTENTS, KEY, OPS, Core
from .train import motor_data


@torch.inference_mode()
def benchmark(n=128):
    data = motor_data()[0]
    palette = torch.arange(8, device="cuda") * torch.pi / 4
    colors = torch.stack([palette.cos(), palette.sin()], -1)
    reports = []
    for kind in VARIANTS:
        model = Core.load(kind).cuda()
        for change in (False, True):
            for delay in (32, 128, 512, 1024):
                torch.manual_seed(810 + delay + int(change))
                length = delay + 8
                keys = F.normalize(torch.randn(n, 4, KEY, device="cuda"), dim=-1)
                idx = torch.randint(8, (n, 4), device="cuda")
                values = colors[idx]
                if change:
                    keys[:, 2] = keys[:, 0]
                    idx[:, 2] = (idx[:, 0] + 4) % 8
                    values[:, 2] = colors[idx[:, 2]]
                # All write events stay near the beginning. Fill with unrelated
                # action-state inputs, not copies of the cue or target.
                rows = torch.arange(n, device="cuda")
                x = data[
                    rows[:, None] % len(data),
                    torch.arange(length, device="cuda") % data.size(1),
                ].clone()
                writes = [0, 2, 4, 6]
                x[:, writes] = 0
                x[:, writes, INTENTS.index("store")] = 1
                x[:, writes, len(INTENTS) + len(OPS)] = 1
                x[:, writes, -KEY - 2 : -2] = keys
                x[:, writes, -2:] = values
                choose = (
                    torch.full_like(rows, 2)
                    if change
                    else torch.randint(4, (n,), device="cuda")
                )
                q = keys[rows, choose]
                x[:, -1] = 0
                x[:, -1, INTENTS.index("recall")] = 1
                x[:, -1, len(INTENTS) + len(OPS)] = 1
                x[:, -1, -KEY - 2 : -2] = q
                predicted = []
                for chunk in x.split(8):
                    predicted.append(model(chunk)[1][:, -1])
                pred = torch.cat(predicted)
                # A second binding of the same visual identity replaces its old
                # value in the external index; recurrent state retains history.
                start = int(change)
                extended, _ = model.retrieve(
                    q, keys[:, start:], values[:, start:], pred
                )

                def correct(v, expected=idx[rows, choose]):
                    return int(((v @ colors.T).argmax(-1) == expected).sum())

                reports.append(
                    {
                        "core": kind,
                        "delay": delay,
                        "updated": change,
                        "n": n,
                        "native": correct(pred),
                        "indexed": correct(extended),
                    }
                )
                print(
                    kind, change, delay, reports[-1]["native"], reports[-1]["indexed"]
                )
    return reports


if __name__ == "__main__":
    torch.set_num_threads(1)
    (ROOT / "research" / "studio_memory.json").write_text(
        json.dumps(benchmark(), indent=2)
    )
