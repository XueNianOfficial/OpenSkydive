"""Tick-wise visual state filtering with in-order source time and immediate commands."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from . import evidence as ev

STEP = 16_000
RULES = ("last", "newest", "ttl32", "boundary", "gru", "timed")
WORLDS = ("rapid", "persistent", "variable")
WEIGHT = 4


@dataclass(frozen=True)
class Receipt:
    # Selected time per decision, not a ground-truth label for missingness.
    stamp: np.ndarray
    delivered: np.ndarray


def receive(packets, length, newest=True):
    """Select only data already available at the right edge of each decision slot."""
    stamp = np.full(length, -1, dtype=np.int64)
    delivery = stamp.copy()
    previous = -1
    for source, ready in packets:
        if (
            type(source) is not int
            or type(ready) is not int
            or not 0 <= source <= ready
            or ready < previous
        ):
            raise ValueError("noncausal video delivery")
        previous = ready
        t = ready // STEP
        if t < length and (not newest or stamp[t] < source):
            stamp[t] = source
            delivery[t] = ready
    for t in range(1, length):
        if stamp[t] < 0 or (newest and stamp[t] <= stamp[t - 1]):
            stamp[t] = stamp[t - 1]
            delivery[t] = delivery[t - 1]
    return Receipt(stamp, delivery)


def delivered(samples, schedules, newest=True):
    n, length = samples.shape[:2]
    if n % 2 or n // 2 % len(schedules):
        raise ValueError("unbalanced schedule assignment")
    traces = [receive(p, length, newest) for p in schedules]
    # One trace per pair. Preserve alignment across all interventions.
    choice = np.arange(n) // 2 % len(traces)
    stamp = np.stack([t.stamp for t in traces])[choice]
    positions = np.maximum(stamp, 0) // STEP
    pictures = samples[np.arange(n)[:, None], positions, :4]
    seen = np.where(stamp[:, :, None] >= 0, pictures, 0)
    return stamp, seen


def render(seed, events, mode):
    """Paired simulator with persistent object state and uncertain resume occlusion."""
    if mode not in ("persistent", "variable"):
        raise ValueError("unknown dynamics")
    rng = np.random.default_rng(seed)
    n, t = events.shape[:2]
    params = rng.uniform(0.03, 0.16, (n // 2, 1, 1))
    change = rng.random((n // 2, t, 4)) < params
    draws = rng.random(change.shape) < 0.72
    state = np.ones_like(draws)
    for i in range(1, t):
        state[:, i] = np.where(change[:, i], draws[:, i], state[:, i - 1])
    for i, start in zip(*np.where(events[::2, :, 11]), strict=True):
        duration = 3 if mode == "persistent" else int(rng.integers(0, 8))
        state[i, start : start + duration] = False
    x = events.copy()
    x[:, :, :4] = state.repeat(2, axis=0)
    return x


def channels(stamp, seen, obs, timed):
    """Per-object stream. An event is observable even if vision is delayed."""
    n, t = stamp.shape
    end = ((np.arange(t) + 1) * STEP - 1)[None, :]
    valid = stamp >= 0
    if np.any(stamp > end):
        raise ValueError("future pixels")
    fresh = valid & (
        stamp != np.pad(stamp[:, :-1], ((0, 0), (1, 0)), constant_values=-1)
    )
    event = obs[:, :, 11]
    last = np.maximum.accumulate(np.where(event > 0, np.arange(t) * STEP, -1), axis=1)
    age = np.where(valid, (end - stamp) / 100000, 0)
    gap = (stamp - last) / 100000
    zero = np.zeros_like(age)
    shared = [
        valid,
        fresh,
        event,
        age if timed else zero,
        np.where((last >= 0) & valid, gap, 0) if timed else zero,
    ]
    features = np.stack(
        [seen] + [np.broadcast_to(s[:, :, None], seen.shape) for s in shared], axis=-1
    )
    a = features.transpose(0, 2, 1, 3).reshape(n * 4, t, -1)
    return torch.tensor(np.clip(a, -2, 2), dtype=torch.float32)


class Filter(nn.Module):
    """Shared GRU weights, independent state for each object in each episode."""

    def __init__(self):
        super().__init__()
        self.cell = nn.GRU(6, 12, batch_first=True)
        self.head = nn.Linear(12, 1)

    def forward(self, inputs):
        return self.head(self.cell(inputs)[0]).squeeze(-1)


def training(seed):
    # Simulated packet delays only. Never fit on measured traces.
    rng = np.random.default_rng(seed + 81000)
    x, _ = ev.mr.episodes(rng, 384, 56)
    x = render(seed + 91000, x, "variable")
    stream = []
    for _ in range(384):
        step = int(rng.integers(6000, 38000))
        base = int(rng.integers(9000, 55000))
        packets = []
        for start in range(int(rng.integers(0, step)), 56 * STEP, step):
            if rng.random() < 0.1:
                continue
            delay = base + int(rng.integers(0, 14000))
            if rng.random() < 0.1:
                delay += 80000
            packets.append((start, start + delay))
        stream.append(sorted(packets, key=lambda p: p[1]))
    stamp, seen = delivered(x, stream)
    labels = x[:, :, :4].transpose(0, 2, 1).reshape(-1, 56)
    return x, stamp, seen, torch.from_numpy(labels)


def train(seed, timed):
    x, stamp, seen, y = training(seed)
    features = channels(stamp, seen, x, timed)
    torch.manual_seed(seed)
    net = Filter()
    optimizer = torch.optim.Adam(net.parameters(), lr=0.012)
    batches = np.random.default_rng(seed + 555)
    for _ in range(400):
        batch = batches.integers(len(y), size=96)
        logits = net(features[batch])
        loss = nn.functional.binary_cross_entropy_with_logits(logits, y[batch])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return net.eval()


@torch.inference_mode()
def available(obs, schedules, rule, heads):
    if rule not in RULES:
        raise ValueError("unknown filter")
    stamp, seen = delivered(obs, schedules, rule != "last")
    t = np.arange(obs.shape[1])[None, :]
    if rule == "ttl32":
        seen = seen * (((t + 1) * STEP - 1 - stamp <= 32000)[:, :, None])
    elif rule == "boundary":
        cutoff = np.maximum.accumulate(np.where(obs[:, :, 11] > 0, t * STEP, 0), axis=1)
        seen = seen * (stamp >= cutoff)[:, :, None]
    elif rule in ("gru", "timed"):
        inputs = channels(stamp, seen, obs, rule == "timed")
        probs = heads[rule](inputs).sigmoid().numpy()
        keep = probs.reshape(len(obs), 4, -1).transpose(0, 2, 1) >= WEIGHT / (
            WEIGHT + 1
        )
        seen = seen * keep
    return seen
