"""An action gate trained to forecast availability at dispatch from delivered evidence."""

import numpy as np
import torch
from torch import nn

from . import delivery_model as dm
from . import evidence as ev
from .deadline_stream import build

LAG = 8000
THRESHOLD = 0.8


def inputs(data, times, sources):
    """Object and global observations, age, inter-arrival gap and resume pulse."""
    valid = sources >= 0
    age = np.where(valid, times - sources, 0)
    gap = np.diff(times, axis=1, prepend=0)
    if (age < 0).any() or (gap[times >= 0] < 0).any():
        raise ValueError("noncausal filter input")
    n, t = times.shape
    bits = data[:, :, :4]
    common = np.stack(
        [
            bits.mean(-1),
            valid,
            age / 100000,
            np.maximum(0, gap) / 100000,
            data[:, :, 11],
        ],
        axis=-1,
    )
    common = np.broadcast_to(common[:, :, None, :], (n, t, 4, 5))
    x = np.concatenate([bits[..., None], common], axis=-1)
    return torch.tensor(
        x.transpose(0, 2, 1, 3).reshape(n * 4, t, 6), dtype=torch.float32
    )


def training(seed):
    """Use only independent synthetic delivery clocks and task labels."""
    rng = np.random.default_rng(seed + 74877)
    n = 384
    x, _ = ev.mr.episodes(rng, n, 56)
    x = dm.render(seed + 21345, x, "variable")
    fast = rng.random(n) < 0.5
    new = rng.random((n, 56, 4)) < 0.72
    new[:, 0] = True
    for i in np.flatnonzero(fast):
        for t in np.flatnonzero(x[2 * i, :, 11]):
            new[i, t : t + int(rng.integers(0, 8))] = False
        x[2 * i : 2 * i + 2, :, :4] = new[i]
    tracks = []
    for _ in range(n):
        step = int(rng.integers(8000, 37000))
        base = int(rng.integers(8000, 46000))
        track = []
        for source in range(int(rng.integers(step)), 56 * dm.STEP, step):
            if rng.random() < 0.1:
                continue
            ready = source + base + int(rng.integers(0, 15000))
            if rng.random() < 0.1:
                ready += 80000
            track.append((source, ready))
        tracks.append(sorted(track, key=lambda p: p[1]))
    data, times, sources = build(x, tracks, "arrival")
    features = inputs(data, times, sources)
    issue = (times + LAG) // dm.STEP
    labels = x[np.arange(len(x))[:, None], np.minimum(issue, 55), :4]
    # A positive observation is necessary for an action. Ignore padding.
    valid = (sources >= 0) & (issue < 56)
    weight = valid[:, :, None] & (data[:, :, :4] > 0)

    def flat(a):
        return torch.tensor(
            a.transpose(0, 2, 1).reshape(n * 8, -1), dtype=torch.float32
        )

    return features, flat(labels), flat(weight)


def fit(seed):
    x, y, weights = training(seed)
    rng = np.random.default_rng(seed + 723)
    torch.manual_seed(seed)
    model = dm.Filter()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.012)
    for _ in range(320):
        idx = rng.integers(len(x), size=96)
        scores = model(x[idx])
        loss = nn.functional.binary_cross_entropy_with_logits(
            scores, y[idx], weight=weights[idx], reduction="sum"
        )
        optimizer.zero_grad(set_to_none=True)
        (loss / weights[idx].sum().clamp_min(1)).backward()
        optimizer.step()
    return model.eval()


@torch.inference_mode()
def permit(model, data, times, sources):
    p = model(inputs(data, times, sources)).sigmoid()
    return (p >= THRESHOLD).reshape(len(data), 4, -1).transpose(1, 2).numpy()
