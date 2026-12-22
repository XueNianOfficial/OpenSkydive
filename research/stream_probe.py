"""CPU-only causal synthetic test. No desktop IO. Run python research/stream_probe.py."""
import json
import time
import torch
from torch import nn
from torch.nn.functional import cross_entropy

torch.set_num_threads(2)
N = 4
eye = torch.eye(N)


def episodes(ticks, batch, test=False):
    # A new permutation of the four symbols specifies next-hop reasoning.
    # An independent permutation gives current button locations.
    links, locations = torch.rand(2, ticks, batch, N).argsort(-1)
    start = torch.randint(N, (batch,))
    if test:
        flip = torch.zeros(ticks, batch, dtype=torch.long)
        flip[torch.randint(5, ticks-5, (batch,)), torch.arange(batch)] = 1
    else:
        flip = (torch.rand(ticks, batch) < .25).long()
    targets, plans = [], []
    state = start
    for t in range(ticks):
        # "Switch to the paired symbol" means A<->B or C<->D.
        key = state ^ flip[t]
        targets.append(locations[t, torch.arange(batch), key])
        state = links[t, torch.arange(batch), key]
        plans.append(state)
    return (eye[start], eye[links].flatten(2), eye[locations].flatten(2),
            flip, torch.stack(targets), torch.stack(plans))


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        # Same learned trunk, two outputs. One recurrent planning update per tick.
        self.net = nn.Sequential(nn.Linear(N+2*N*N+1, 96), nn.ReLU(),
                                 nn.Linear(96, 96), nn.ReLU(), nn.Linear(96, 2*N))

    def forward(self, state, links, locations, command):
        inputs = torch.cat((state, links, locations, command[:, None].float()), -1)
        return self.net(inputs).chunk(2, -1)


def train(seed):
    torch.manual_seed(seed)
    model = Policy()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.004)
    for _ in range(600):
        state, links, loc, flip, goal, plan = episodes(6, 128)
        loss = 0.
        for t in range(len(flip)):
            action, update = model(state, links[t], loc[t], flip[t])
            loss = loss + cross_entropy(action, goal[t]) + cross_entropy(update, plan[t])
            state = update.softmax(-1)
        optimizer.zero_grad()
        (loss / len(flip)).backward()
        optimizer.step()
    return model.eval()


@torch.no_grad()
def evaluate(model, data, mode):
    state, links, loc, flip, goal, plan = data
    good, correct_state = [], []
    history = []
    for t in range(len(flip)):
        if mode == 'replay_3' and t >= 3:
            # An optimistic delayed baseline. Late events have exact timestamps.
            # Replay only affected rows, but charge no simulated ticks for recovery.
            rows = flip[t-3].bool()
            if rows.any():
                recovered = history[t-3][rows]
                for k in range(t-3, t):
                    _, update = model(recovered, links[k, rows], loc[k, rows], flip[k, rows])
                    recovered = update.softmax(-1)
                state[rows] = recovered
        history.append(state)
        cmd = flip[t]
        if mode == 'delayed_3':
            cmd = flip[t-3] if t >= 3 else torch.zeros_like(cmd)
        if mode == 'replay_3':
            cmd = torch.zeros_like(cmd)
        action, update = model(state, links[t], loc[t], cmd)
        if mode == 'action_only':
            # Counterfactual: deliver the event to the action head but do not
            # let the recurrent branch see it. No use of the oracle state.
            _, update = model(state, links[t], loc[t], torch.zeros_like(cmd))
        state = update.softmax(-1)
        good.append(action.argmax(-1) == goal[t])
        correct_state.append(state.argmax(-1) == plan[t])
    good = torch.stack(good)
    delta = torch.arange(len(flip))[:, None] - flip.argmax(0)
    def percent(x):
        return round(100*x.float().mean().item(), 3)
    return dict(switch_tick=percent(good[delta == 0]),
                next_3_ticks=percent(good[(delta > 0) & (delta <= 3)]),
                from_tick_3=percent(good[delta >= 3]),
                errors_per_episode=round((~good).float().sum(0).mean().item(), 4),
                final_state=percent(correct_state[-1]),
                perfect_episode=percent(good.all(0)))


if __name__ == '__main__':
    torch.manual_seed(314159)
    held_out = episodes(24, 2048, test=True)
    runs = []
    for seed in (11, 22, 33):
        start = time.perf_counter()
        model = train(seed)
        scores = {mode: evaluate(model, held_out, mode)
                  for mode in ('online', 'action_only', 'delayed_3', 'replay_3')}
        runs.append(dict(seed=seed, scores=scores))
        print('Seed', seed, scores, round(time.perf_counter()-start, 2), 'seconds',
              flush=True)
    from pathlib import Path
    metrics = json.dumps(dict(torch=torch.__version__, parameters=sum(p.numel() for p in model.parameters()),
                          evaluation_seed=314159, episodes=2048, ticks=24,
                          unit='percent except errors_per_episode', runs=runs), indent=2)
    Path(__file__).with_name('results.json').write_text(metrics + '\n', encoding='utf-8')
