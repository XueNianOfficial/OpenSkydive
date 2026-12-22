"""Joint temporal fine-tuning: typed characters and selected targets supervise prior visual writes."""

import json

import torch
from torch.nn import functional as F

from ..grounding.net import Grounder
from . import OUT
from .agent import WRITERS, Agent
from .features import read_frame
from .objects import ObjectNet, stack, text_labels
from .policy import Motor, memory_weights
from .train import pack


@torch.no_grad()
def build(data):
    """Build examples with the same pixel transforms as inference. No OCR or stored values."""
    net = ObjectNet.load()
    agent = Agent(None, Motor.load(), net, Grounder.load())
    boxes = []
    text = []
    choice = []
    for batch, (name, _, _, _) in enumerate(data):
        path = OUT / "train" / name
        labels = json.loads((path / "actions.json").read_text())
        for i, (op, value) in enumerate(labels):
            frame = read_frame(path, i)
            boxes.append(agent.inputs(frame))
            if op in WRITERS:
                text.append((batch, i, WRITERS.index(op), value))
            if op in ("lot", "site"):
                # Assign demonstration x,y to the nearest visual candidate during training.
                ids = []
                for candidate in range(4):
                    agent.memory.zero_()
                    if op == "lot":
                        agent.memory[0, 1, 0, candidate] = 1.0
                    else:
                        agent.memory[0, 2, 4, candidate] = 1.0
                    xy = agent.click(frame, op)[1]
                    ids.append(sum((u - v) ** 2 for u, v in zip(value, xy)))
                choice.append((batch, i, int(op == "site"), ids.index(min(ids))))
    fields = stack(boxes, "cpu")
    torch.save((fields, text, choice), OUT / "inputs.pt")


def propagate(weights, values):
    # batch,time,slot,field,class. One soft causal read per object.
    return torch.einsum("btjs,bjsfc->btsfc", weights, values)


def main():
    torch.manual_seed(73)
    torch.set_num_threads(3)
    data = torch.load(OUT / "train.pt", weights_only=True)
    cache = OUT / "inputs.pt"
    if (
        not cache.exists()
        or cache.stat().st_mtime_ns < (OUT / "train.pt").stat().st_mtime_ns
    ):
        build(data)
    pixels, txt, choices = torch.load(OUT / "inputs.pt", weights_only=True)
    pixels = [v.cuda() for v in pixels]
    row, col, head = torch.tensor([r[:3] for r in txt], device="cuda").T
    labels = text_labels([r[3] for r in txt], "cuda")
    b, t, k, target = torch.tensor(choices, device="cuda").T
    net = ObjectNet.load().train()
    actor = Motor.load().train()
    x, prev, y, write = pack(data, actor)
    valid = y >= 0
    optimizer = torch.optim.AdamW(
        [
            {"params": actor.parameters(), "lr": 0.000025},
            {"params": net.parameters(), "lr": 0.00001},
        ],
        fused=True,
    )
    for i in range(70):
        actions, g = actor(x, prev)
        weights = memory_weights(g.sigmoid())
        fields = net.read(pixels)
        q = fields[3][:, 0].softmax(-1)
        qgrid = q.new_zeros(*y.shape, 19)
        qgrid[valid] = q
        cached = weights[:, :, :, 0] @ qgrid
        previous = F.pad(cached[:, :-1], (0, 0, 1, 0))[valid]
        values = net.values(fields, previous)[0]
        grid = values.new_zeros(*y.shape, *values.shape[1:])
        grid[valid] = values
        memory = propagate(weights, grid)
        typed = net.write(memory[row, col])[
            torch.arange(len(txt), device=x.device), head
        ]
        pointer = memory[b, t, k + 1, k * 4, :4]
        action_loss = F.cross_entropy(actions.transpose(1, 2), y)
        key_loss = F.cross_entropy(typed.transpose(1, 2), labels)
        point_loss = F.nll_loss(pointer.clamp_min(1.0e-8).log(), target)
        gate_loss = F.binary_cross_entropy_with_logits(g[valid], write[valid])
        loss = action_loss + key_loss + point_loss + gate_loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            list(actor.parameters()) + list(net.parameters()), 1.0
        )
        optimizer.step()
        if i in (0, 69):
            print(
                "step",
                i,
                "losses",
                [
                    round(v.item(), 5)
                    for v in (action_loss, key_loss, point_loss, gate_loss)
                ],
                "bad strings",
                int((typed.argmax(-1) != labels).any(1).sum()),
                flush=True,
            )
    torch.save(
        {"actor": actor.state_dict(), "objects": net.state_dict()}, OUT / "joint.pt"
    )


if __name__ == "__main__":
    main()
