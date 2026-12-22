"""Retrain parameter-matched GRU, attention and local controls on the same demonstrations."""

import json

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from . import ACTIONS, OUT
from .policy import Motor, memory_weights


def pack(data, m):
    def pad(i, value=0):
        return pad_sequence(
            [r[i] for r in data], batch_first=True, padding_value=value
        ).cuda()

    y = pad(2, -100)
    prev = F.pad(y[:, :-1], (1, 0), value=len(ACTIONS))
    prev[prev < 0] = len(ACTIONS)
    return m.visual(pad(1)), prev, y, pad(3)


def fit(train, dev, variant):
    torch.manual_seed(109)
    bank = torch.cat([row[1][::3] for row in train])
    model = Motor(bank, variant).cuda()
    x, prev, y, writes = pack(train, model)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0025, fused=True)
    valid = y >= 0
    target = memory_weights(writes)
    for _ in range(370):
        logits, gates = model(F.dropout(x, 0.07) + torch.randn_like(x) * 0.006, prev)
        loss = F.cross_entropy(logits.transpose(1, 2), y)
        gate_loss = F.binary_cross_entropy_with_logits(
            gates, writes, reduction="none", pos_weight=gates.new_tensor([8, 10, 8])
        )
        # Recover the most recent unoccluded source even through unrelated windows.
        retain = (memory_weights(gates.sigmoid()) - target).square().sum(2)
        loss += ((gate_loss + retain) * valid[..., None]).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    torch.save(model.state_dict(), OUT / f"{variant}.pt")
    model.eval()
    report = {}
    with torch.inference_mode():
        for name, d in (("train", train), ("dev", dev)):
            x, prev, y, w = pack(d, model)
            pred, g = model(x, prev)
            bad = (pred.argmax(-1) != y) & (y >= 0)
            errors = [
                (
                    d[i][0],
                    int(t),
                    ACTIONS[int(y[i, t])],
                    ACTIONS[int(pred[i, t].argmax())],
                )
                for i, t in bad.nonzero().tolist()
            ]
            report[name] = {
                "n": int((y >= 0).sum()),
                "errors": len(errors),
                "bad_writes": int((((g > 0) != w.bool()) & (y >= 0)[..., None]).sum()),
                "examples": errors[:8],
            }
            print(variant, name, report[name], flush=True)
    return report


def main():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    train, dev = [
        torch.load(OUT / f"{k}.pt", weights_only=True) for k in ("train", "dev")
    ]
    metrics = {
        v: fit(train, dev, v) for v in ("full", "no_gru", "no_attention", "local")
    }
    (OUT / "training.json").write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
