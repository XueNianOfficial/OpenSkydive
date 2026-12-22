"""Train GRUs on delayed, overwritten observations and local attention on short paths."""

import argparse
import json
import random

import torch
from safetensors.torch import save_file
from torch.nn import functional as F

from ..routes.world import distances, graph
from .model import OUT, Memory, RecurrentTransformer, gather_index


def memory_loss(model, device):
    def draw(k, *shape):
        return torch.randint(k, shape, device=device)

    t, b = 24, 512
    visible = draw(5, t, b) == 0
    role = draw(4, t, b) + 1
    exits = draw(2, t, b, 4)
    obs = torch.cat((F.one_hot(role, 5), exits, torch.ones_like(role[..., None])), -1)
    time = torch.arange(1, t + 1, device=device)[:, None]
    latest = (time * visible).cummax(0).values
    true = F.pad(obs, (0, 0, 0, 0, 1, 0))[latest, torch.arange(b, device=device)]
    x = obs.float() * visible[..., None]
    state, _ = model.write(x)
    logits = model.read(state)
    r = F.cross_entropy(
        logits[..., :5].flatten(0, 1), true[..., :5].argmax(-1).flatten()
    )
    e = F.binary_cross_entropy_with_logits(logits[..., 5:], true[..., 5:9].float())
    # High-level control supervised on both changed and reaffirmed commands.
    command, place, load = draw(2, 6, b), draw(4, 6, b) + 1, draw(4, 6, b) + 1
    h, _ = model.intent(F.one_hot(command, 2).float())
    action = model.task(torch.cat((h, F.one_hot(place, 5), F.one_hot(load, 5)), -1))
    target = torch.where(load == command + 2, 2, command)
    target = torch.where(place == target + 2, 3, target)
    target = torch.where(load == 4, 4, target)
    return r + 3 * e + F.cross_entropy(action.flatten(0, 1), target.flatten())


def training_maps(device):
    rng = random.Random(4122)
    graphs = [graph(5, rng) for _ in range(2048)]
    dist = [distances(g, rng.randrange(25)) for g in graphs]
    return torch.tensor(graphs, device=device), torch.tensor(dist, device=device)


def attention_loss(net, maps, step):
    edges, dist = maps
    rows = torch.randint(len(edges), (128,), device=edges.device)
    edges, dist = edges[rows], dist[rows]
    indices, allowed = gather_index(edges), edges >= 0
    seeds = dist == 0
    target = 0.90 ** dist.float()
    # Local teacher forcing followed by backpropagation through tied updates.
    if step < 300 or step % 3:
        depth = torch.randint(12, (128, 1), device=edges.device)
        current = target * (dist <= depth)
        pred = net(current, indices, allowed, seeds)
        return F.mse_loss(pred, target * (dist <= depth + 1))
    h = seeds.float()
    loss = 0.0
    for k in range(1, 9):
        h = net(h, indices, allowed, seeds)
        loss += F.mse_loss(h, target * (dist <= k))
    return loss / 8


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--short", action="store_true", help="Train weak-retention control separately"
    )
    short = parser.parse_args().short
    torch.manual_seed(4271)
    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    OUT.mkdir(exist_ok=True, parents=True)
    memory = Memory(short=short).to(device)
    net = RecurrentTransformer().to(device)
    maps = training_maps(device)
    params = list(memory.parameters()) + list(net.parameters())
    opt = torch.optim.AdamW(params, lr=0.004, weight_decay=0.0001)
    history = []
    for step in range(1500):
        if step in (800, 1250):
            opt.param_groups[0]["lr"] *= 0.3
        m, a = memory_loss(memory, device), attention_loss(net, maps, step)
        opt.zero_grad(set_to_none=True)
        (m + 10 * a).backward()
        torch.nn.utils.clip_grad_norm_(params, 2.0)
        opt.step()
        if step % 150 == 0 or step == 1499:
            history.append([step, m.item(), a.item()])
            print(history[-1], flush=True)
    save_file(
        memory.state_dict(),
        OUT / ("short.safetensors" if short else "memory.safetensors"),
    )
    if not short:
        save_file(net.state_dict(), OUT / "transformer.safetensors")
    report = {
        "parameters": sum(p.numel() for p in params),
        "device": device,
        "history": history,
    }
    (OUT / ("short.json" if short else "training.json")).write_text(
        json.dumps(report, indent=2)
    )


if __name__ == "__main__":
    main()
