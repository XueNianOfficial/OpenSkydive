"""Estimate future availability from an arrival prefix and an absolute deadline."""

import numpy as np
import torch
from torch import nn

from . import delivery_model as dm
from . import multirate as mr
from .deadline_gate import inputs
from .deadline_stream import build

MAX_LAG = 48_000
PAIRS = 384
UPDATES = 320
MODES = ("learned", "reset", "untimed")


class RevisionGate(nn.Module):
    """Each object has its own history. The query never updates that history."""

    def __init__(self, mode="learned"):
        super().__init__()
        if mode not in MODES:
            raise ValueError("unknown revision gate")
        self.mode = mode
        self.memory = nn.GRU(6, 16, batch_first=True)
        self.readout = nn.Sequential(nn.Linear(17, 16), nn.Tanh(), nn.Linear(16, 1))

    def forward(self, features, lag):
        if self.mode == "untimed":
            # Remove evidence age, inter-arrival gap and the remaining wait.
            features = features.clone()
            features[..., 3:5] = 0
            lag = torch.zeros_like(lag)
        if self.mode == "reset":
            # Train and test with one independent GRU step per observation.
            hidden, _ = self.memory(features.reshape(-1, 1, features.shape[-1]))
            hidden = hidden.reshape(*lag.shape, -1)
        else:
            hidden, _ = self.memory(features)
        return self.readout(torch.cat((hidden, lag.unsqueeze(-1)), -1)).squeeze(-1)


def _features(data, times, sources, until):
    if (
        times.ndim != 2
        or data.shape != (*times.shape, 12)
        or any(
            a.shape != times.shape or a.dtype.kind not in "iu"
            for a in (times, sources, until)
        )
    ):
        raise ValueError("expected aligned integer microsecond arrays")
    times, sources, until = (
        a.astype(np.int64, copy=False) for a in (times, sources, until)
    )
    valid = times >= 0
    if (
        np.any(times < -1)
        or np.any(sources < -1)
        or np.any(sources > times)
        or np.any(valid & (until < times))
        or np.any(valid[:, 1:] & (~valid[:, :-1] | (np.diff(times) <= 0)))
    ):
        raise ValueError("noncausal queries or invalid arrival padding")
    lag = np.where(valid, until - times, 0) / MAX_LAG
    return inputs(data, times, sources), torch.tensor(
        lag.repeat(4, axis=0), dtype=torch.float32
    )


def _packets(rng, length):
    step = int(rng.integers(8_000, 37_000))
    base = int(rng.integers(8_000, 46_000))
    track = []
    for source in range(int(rng.integers(step)), length * dm.STEP, step):
        if rng.random() < 0.1:
            continue
        ready = source + base + int(rng.integers(0, 15_000))
        if rng.random() < 0.1:
            ready += 80_000
        track.append((source, ready))
    return sorted(track, key=lambda packet: packet[1])


def _targets(x, times, until):
    """Supervise both absent and present evidence. Never extend the final slot."""
    slots = until // dm.STEP
    mask = (times >= 0) & (slots < x.shape[1])
    y = x[np.arange(len(x))[:, None], np.where(mask, slots, 0), :4]
    y = np.where(mask[:, :, None], y, 0)
    return (
        torch.from_numpy(y.transpose(0, 2, 1).reshape(len(x) * 4, -1)),
        torch.from_numpy(mask.repeat(4, axis=0)),
    )


def training(seed):
    """Synthetic 56-slot worlds with separate RNG streams for transport and lag."""
    state, clocks, queries = [
        np.random.default_rng(s) for s in np.random.SeedSequence([seed, 30117]).spawn(3)
    ]
    x, _ = mr.episodes(state, PAIRS, 56)
    x = dm.render(seed + 30118, x, "variable")
    # Half in expectation redraw independently instead of persisting.
    for i in np.flatnonzero(state.random(PAIRS) < 0.5):
        scene = state.random((56, 4)) < 0.72
        scene[0] = True
        for t in np.flatnonzero(x[2 * i, :, 11]):
            scene[t : t + int(state.integers(0, 8))] = False
        x[2 * i : 2 * i + 2, :, :4] = scene
    tracks = [_packets(clocks, 56) for _ in range(PAIRS)]
    data, times, sources = build(x, tracks, "arrival")
    until = times + queries.integers(0, MAX_LAG + 1, size=times.shape)
    return (*_features(data, times, sources, until), *_targets(x, times, until))


def fit(seed, mode="learned"):
    torch.set_num_threads(1)
    features, lag, labels, mask = training(seed)
    batches = np.random.default_rng(seed + 30119)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = RevisionGate(mode)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.012)
    for _ in range(UPDATES):
        batch = batches.integers(len(labels), size=96)
        scores = model(features[batch], lag[batch])
        loss = nn.functional.binary_cross_entropy_with_logits(
            scores, labels[batch], weight=mask[batch], reduction="sum"
        )
        optimizer.zero_grad(set_to_none=True)
        (loss / mask[batch].sum().clamp_min(1)).backward()
        optimizer.step()
    return model.eval()


@torch.inference_mode()
def probabilities(model, data, times, sources, until):
    """Return P(available at until) per object, with zeros on padded rows.

    All clocks use integer microseconds. A horizon beyond 48 ms extrapolates
    outside the synthetic training range. An estimate does not authorize action.
    """
    features, lag = _features(data, times, sources, until)
    p = model(features, lag).sigmoid().numpy()
    result = p.reshape(len(data), 4, -1).transpose(0, 2, 1)
    result[times < 0] = 0
    return result
