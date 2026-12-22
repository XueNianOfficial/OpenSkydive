"""Fit the gate, ground frozen Qwen tokens, then distil to the real-time visual branch."""

import torch
from torch.nn import functional as F

from . import OUT
from .model import Pointer, Update

NULL = 8.0


def train_gate(data):
    x, y = data["train"].cuda(), data["target"].cuda().float()
    gate = Update(x.mean(0)).cuda()
    opt = torch.optim.AdamW(gate.parameters(), lr=0.075, weight_decay=0.003, fused=True)
    for _ in range(300):
        loss = F.binary_cross_entropy_with_logits(gate(x), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    torch.save(gate.cpu().state_dict(), OUT / "update.pt")


def with_null(scores):
    return F.pad(scores, (0, 1), value=NULL)


def main():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(379)
    data = torch.load(OUT / "text.pt", weights_only=True)
    train_gate(data)
    model = Pointer(data["names"]).cuda().to(memory_format=torch.channels_last)
    rgb, z, xy = [t.cuda() for t in torch.load(OUT / "train.pt", weights_only=True)]
    idx = (xy[:, :, 1] // 32) * 20 + xy[:, :, 0] // 32
    labels = idx.masked_fill(idx < 0, 240)
    for stage, steps in [("teacher", 470), ("student", 1400)]:
        visual = stage == "student"
        if visual:
            with torch.no_grad():
                vectors = torch.cat(
                    [model.frozen_tokens(b).half() for b in z.split(32)]
                )
                queries = model.queries().detach()
        params = model.student.parameters() if visual else model.parameters()
        opt = torch.optim.AdamW(params, lr=0.0025, fused=True)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, steps, eta_min=0.00015
        )
        for step in range(steps):
            ids = torch.randint(0, 600, (24,), device="cuda")
            if visual:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    keys = model.tokens(rgb[ids]).float()
            else:
                queries = model.queries()
                keys = model.frozen_tokens(z[ids])
            scores = with_null(model.scores(queries, keys))
            loss = F.cross_entropy(scores.flatten(0, 1), labels[ids].flatten())
            if visual:
                loss = loss + 0.3 * (1 - (vectors[ids] * keys).sum(-1)).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            schedule.step()
            if step % 300 == 0 or step == steps - 1:
                with torch.no_grad():
                    model.eval()
                    feats = (
                        model.tokens(rgb[600:])
                        if visual
                        else model.frozen_tokens(z[600:])
                    )
                    actual = with_null(model.scores(model.queries(), feats)).argmax(-1)
                    diff = actual != labels[600:]
                    print(
                        stage,
                        step,
                        round(loss.item(), 3),
                        "dev cell errors",
                        int(diff.sum()),
                        "visibility errors",
                        int(((actual == 240) != (labels[600:] == 240)).sum()),
                    )
                    model.train()
        torch.save(model.state_dict(), OUT / "pointer.pt")


if __name__ == "__main__":
    main()
