"""Object-local contrast heads with or without a read-only first-frame memory."""

import numpy as np
import torch
from torch import nn

from . import affordance_control as control
from . import evidence as ev

TRAIN_STYLES = ("opaque", "disabled")
STYLES = (*ev.CONDITIONS, "drift", "faint")
HEADS = ("single", "paired", "change")
RULES = ("reader", "calibrated", "distance", *HEADS, "fused")


def contrast(rgb):
    """Low-tail contrast at four scales, independently per RGB channel."""
    if rgb.shape[-3:] != (3, 24, 24) or rgb.dtype != np.float32:
        raise ValueError("expected float RGB patches")
    flat = rgb.reshape(*rgb.shape[:-2], -1)
    # Fixed order statistics avoid relying on registered glyph pixels.
    ranks = [0, 3, 12, 58, 546]
    a = np.partition(flat, ranks, axis=-1)[..., ranks]
    return (a[..., -1:] - a[..., :-1]).reshape(*rgb.shape[:-3], 12)


def inputs(head, reference, now):
    # Same size and initialization. A suppressed input receives zeros.
    if head not in HEADS or reference.shape != now.shape:
        raise ValueError("invalid head inputs")
    absolute = np.zeros_like(now) if head == "change" else now
    relative = np.zeros_like(now) if head == "single" else now - reference
    return np.concatenate([absolute, relative], axis=-1)


def train(seed, features, labels):
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(24, 16), nn.SiLU(), nn.Linear(16, 1))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.02)
    x = torch.from_numpy(features.reshape(-1, 24))
    y = torch.from_numpy(labels.astype(np.float32).reshape(-1, 1))
    for _ in range(160):
        loss = nn.functional.binary_cross_entropy_with_logits(model(x), y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return model.eval()


def fit_fold(patches, seed, train_slice):
    """Construct all training tensors only from the specified layout half."""
    frames = np.concatenate([patches[k][train_slice] for k in TRAIN_STYLES])
    labels = np.broadcast_to(ev.MASKS, frames.shape[:3])
    start = np.broadcast_to(frames[:, -1:], frames.shape)
    d = control.distances(start.reshape(-1, 3, 24, 24), frames.reshape(-1, 3, 24, 24))
    cutoff = control.fit_threshold(d, labels.ravel())
    now = contrast(frames)
    ref = np.broadcast_to(now[:, -1:], now.shape)
    return cutoff, {h: train(seed, inputs(h, ref, now), labels) for h in HEADS}


@torch.inference_mode()
def decide(fitted, anchor, frames):
    """No true mask, layout id or scenario is visible to a prediction head."""
    cutoff, heads = fitted
    start = np.broadcast_to(anchor[:, None], frames.shape)
    d = control.distances(start.reshape(-1, 3, 24, 24), frames.reshape(-1, 3, 24, 24))
    result = {"distance": (d <= cutoff).reshape(frames.shape[:3])}
    now = contrast(frames)
    ref = np.broadcast_to(contrast(anchor)[:, None], now.shape)
    for h, head in heads.items():
        result[h] = head(torch.from_numpy(inputs(h, ref, now))).squeeze(-1).numpy() >= 0
    return result


def crossfit(patches, seed):
    output = {}
    cutoffs = []
    for i in range(2):
        test = slice(16 * i, 16 * (1 + i))
        train_slice = slice(16 * (1 - i), 16 * (2 - i))
        fitted = fit_fold(patches, seed, train_slice)
        cutoffs.append(float(fitted[0]))
        # All regular histories begin on the same render with every launcher on.
        # The cold-start run begins on a faintly disabled screen instead.
        for scenario in (*STYLES, "cold"):
            cold = scenario == "cold"
            style = "unseen_disabled" if cold else scenario
            current = patches[style][test]
            anchor = current[:, 0] if cold else patches["opaque"][test, -1]
            predicted = decide(fitted, anchor, current)
            for name, bits in predicted.items():
                table = output.setdefault(scenario, {}).setdefault(
                    name, np.zeros((32, 16, 4), bool)
                )
                table[test] = bits
    return output, cutoffs
