"""Pairwise visual matching on aligned 8x8 synthetic grayscale glyphs.

Each pair has an independent binary score. There is no positional prior,
candidate-set normalization, test calibration or mandatory winner.
"""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

TRAIN_STREAM = 0x474C5950
STEPS = 2000
BATCH = 192


class Matcher(nn.Module):
    """Use a shared MLP to pool local evidence for or against identity."""

    def __init__(self):
        super().__init__()
        self.compare = nn.Sequential(nn.Linear(3, 12), nn.SiLU(), nn.Linear(12, 1))

    @staticmethod
    def _encode(image):
        centered = image - image.mean((-2, -1), keepdim=True)
        values = centered / (centered.abs().mean((-2, -1), keepdim=True) + 0.02)
        # An erased stripe has little within-row contrast, whatever its shade.
        contrast = (values - values.mean(-1, keepdim=True)).abs().mean(-1, keepdim=True)
        return values, contrast

    def forward(self, query, candidates):
        """Logits for [B,8,8] against [B,N,8,8], with no other inputs."""
        a, ra = self._encode(query[:, None])
        b, rb = self._encode(candidates)
        detail = torch.minimum(ra, rb).expand_as(b)
        features = torch.stack(((a - b).abs(), (a + b).abs(), detail), dim=-1)
        return self.compare(features).sum((-3, -2, -1)) / 8


def _render(rng, icons):
    n = len(icons)
    view = icons * rng.uniform(0.6, 1.0, (n, 1, 1)) + rng.uniform(
        -0.15, 0.15, (n, 1, 1)
    )
    view += rng.normal(0, 0.08, view.shape)
    lost = np.flatnonzero(rng.random(n) < 0.2)
    rows = rng.integers(7, size=(len(lost), 1)) + np.arange(2)
    view[lost[:, None], rows] = rng.uniform(0.0, 1.0, (len(lost), 1, 1))
    return view.clip(0.0, 1.0).astype(np.float32)


def _batch(rng):
    """Balanced binary pairs, including hard four-bit edits and missing targets."""
    original = rng.integers(2, size=(BATCH, 8, 8), dtype=np.uint8)
    other = original.copy()
    hard = slice(BATCH // 2, 3 * BATCH // 4)
    flips = rng.random((BATCH // 4, 64)).argpartition(3, axis=1)[:, :4]
    other[hard].reshape(-1, 64)[np.arange(BATCH // 4)[:, None], flips] ^= 1
    other[3 * BATCH // 4 :] = rng.integers(2, size=(BATCH // 4, 8, 8), dtype=np.uint8)
    q, c = _render(rng, original), _render(rng, other)
    c[-BATCH // 16 :] = 0.0
    labels = (np.arange(BATCH) < BATCH // 2).astype(np.float32)
    return (
        torch.from_numpy(q),
        torch.from_numpy(c[:, None]),
        torch.from_numpy(labels[:, None]),
    )


def fit(seed):
    """Train on a private seed stream, leaving global CPU RNG state unchanged."""
    init, samples = np.random.SeedSequence(seed, spawn_key=(TRAIN_STREAM,)).spawn(2)
    rng = np.random.default_rng(samples)
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.random.default_generator.manual_seed(int(init.generate_state(1)[0]))
        net = Matcher()
    optimizer = torch.optim.Adam(net.parameters(), lr=0.015)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=STEPS)
    for _ in range(STEPS):
        query, candidates, labels = _batch(rng)
        loss = F.binary_cross_entropy_with_logits(net(query, candidates), labels)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        schedule.step()
    return net.eval()


@torch.inference_mode()
def scores(net, query, candidates):
    """Return float32 [B,N] match estimates for grayscale patches in units of 0..1.

    A blank (all zero) patch is a missing observation. Each pair can be
    rejected at the fixed probability cutoff 0.5, including every candidate.
    """
    if (
        query.ndim != 3
        or candidates.ndim != 4
        or query.shape[1:] != (8, 8)
        or candidates.shape[2:] != (8, 8)
        or len(query) != len(candidates)
        or any(
            v.dtype != np.float32 or not np.isfinite(v).all()
            for v in (query, candidates)
        )
    ):
        raise ValueError("expected finite float32 [B,8,8] and [B,N,8,8]")
    if not candidates.size:
        return np.empty(candidates.shape[:2], np.float32)
    # Copies also accept reversed views and read-only broadcasted inputs.
    q = torch.from_numpy(query.copy())
    c = torch.from_numpy(candidates.copy())
    # Bound the expanded pixel MLP's workspace in long, wide replays.
    output = torch.empty(c.shape[:2], dtype=q.dtype, device=q.device)
    step = max(1, 4096 // c.size(1))
    for start in range(0, len(q), step):
        rows = slice(start, start + step)
        for col in range(0, c.size(1), 4096):
            block = slice(col, col + 4096)
            output[rows, block] = net(q[rows], c[rows, block]).sigmoid()
    missing = (q == 0).all((-2, -1))[:, None] | (c == 0).all((-2, -1))
    return output.masked_fill(missing, 0.0).numpy()
