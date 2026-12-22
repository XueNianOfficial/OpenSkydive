"""Fit text events and graph message passing separately from the frozen backbone."""
import json
import random
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch.nn import functional as F

from .features import DIR, PHRASES, SPEC
from .model import Planner
from .world import distances, graph


def inputs():
    with safe_open(DIR/'inputs.safetensors', framework='pt') as f:
        assert f.metadata()['revision'] == SPEC['revision']
        assert f.metadata()['phrases'] == json.dumps(PHRASES)
        return f.get_tensor('text'), f.get_tensor('slots')


def main():
    torch.manual_seed(880)
    torch.set_num_threads(2)
    rng = random.Random(342)
    model = Planner()
    text, _ = inputs()
    commands = text[:6].flatten(0, 1)
    labels = torch.arange(5).repeat(6)
    # Only 4x4 maps and short unrolls during training.
    maps = [graph(4, rng) for _ in range(2048)]
    goal = torch.randint(16, (len(maps),))
    truth = torch.tensor([distances(m, int(g)) for m, g in zip(maps, goal)])
    maps = torch.tensor(maps)
    optimizer = torch.optim.AdamW([
        {'params': model.input_head.parameters(), 'lr': .0007},
        {'params': [model.source, *model.message.parameters(), *model.value.parameters()],
         'lr': .002}])
    losses = []
    for i in range(240):
        b = torch.randint(len(maps), (64,))
        edges, goals, d = maps[b], goal[b], truth[b]
        mask, h = model.seed(edges, goals)
        estimates = [model.value(h).squeeze(-1)]
        for _ in range(8):
            h = model.step(edges, mask, h)
            estimates.append(model.value(h).squeeze(-1))
        target = (.88 ** d) * (d <= torch.arange(9)[:, None, None])
        regression = F.mse_loss(torch.stack(estimates), target)
        language = F.cross_entropy(model.input_head(commands), labels)
        loss = regression + language
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if i % 60 == 0 or i == 239:
            losses.append([i, regression.item(), language.item()])
    with torch.no_grad():
        predictions = model.input_head(text).argmax(-1)
    report = dict(losses=losses, predictions=predictions.tolist(),
                  parameters=sum(p.numel() for p in model.parameters()))
    print(report)
    save_file(model.state_dict(), DIR/'planner.safetensors')
    (DIR/'training.json').write_text(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
