"""Independent component diagnostics. No held-out navigation seeds used."""

import json
import random

import torch
from safetensors.torch import load_file
from torch.nn import functional as F

from ..routes.world import distances, graph
from .model import OUT, Memory, RecurrentTransformer, gather_index


@torch.no_grad()
def retention(name):
    mem = Memory().eval()
    mem.load_state_dict(load_file(OUT / f"{name}.safetensors"))
    obs = torch.cartesian_prod(torch.arange(1, 5), *([torch.arange(2)] * 4))
    x = torch.cat((F.one_hot(obs[:, 0], 5), obs[:, 1:], torch.ones(64, 1)), -1)
    x = torch.cat([x, torch.zeros(1, 10)])
    y, _ = mem.write(F.pad(x[None], (0, 0, 0, 0, 0, 512)))
    report = {}
    for t in [0, 4, 16, 32, 64, 128, 256, 512]:
        out = mem.read(y[t])
        report[t] = {
            "roles": int((out[:-1, :5].argmax(-1) == obs[:, 0]).sum()),
            "edges": int(((out[:-1, 5:] > 0) == obs[:, 1:]).all(-1).sum()),
            "empty": int(out[-1, :5].argmax()),
        }
    return report


@torch.no_grad()
def routing(uniform):
    net = RecurrentTransformer().eval()
    net.load_state_dict(load_file(OUT / "transformer.safetensors"))
    if uniform:
        net.q.weight.zero_()
        net.q.bias.zero_()
    rng = random.Random(4487)
    graphs = [graph(10, rng) for _ in range(32)]
    edges = torch.tensor(graphs)
    dist = torch.tensor([distances(g, 0) for g in graphs])
    h = (dist == 0).float()
    for i in range(32):
        h = net(h, gather_index(edges), edges >= 0, dist == 0)
    order = h.flatten()[gather_index(edges)].masked_fill(edges < 0, -1).argmax(-1)
    chosen = edges.gather(2, order.unsqueeze(-1)).squeeze(-1)
    return {
        "shortest_step": int((dist.gather(1, chosen) == dist - 1).sum()),
        "queries": int((dist != 0).sum()),
        "mae": (h - 0.9**dist).abs().mean().item(),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    report = {
        "memory": retention("memory"),
        "short": retention("short"),
        "learned": routing(False),
        "uniform": routing(True),
    }
    print(report)
    (OUT / "check.json").write_text(json.dumps(report, indent=2))
