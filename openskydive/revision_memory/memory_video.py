"""V-Mem synthetic-testable implementation. No files, network, viewer, UI or data readers."""
from __future__ import annotations

import numpy as np

H, W, HEIGHT, WIDTH, BINS, RADIUS = 224, 384, 112, 96, 8, 24
GRIDS = tuple((x, y) for x in (8, 32, 56) for y in (12, 68))
POLICIES = ("recent", "count", "change", "dedup", "depart", "learned", "full")
SLOT = np.dtype([("time", "<i4"), ("score", "<f4"), ("block", "u1", (HEIGHT, WIDTH))])
SECOND = np.triu_indices(8)
assert SLOT.itemsize == 10760


def blocks(images):
    """CHW is unnecessary here. Every source is a grayscale image or stack of them."""
    if images.dtype != np.uint8 or images.shape[-2:] != (H, W):
        raise ValueError("Expected 8-bit 224 by 384 grayscale")
    prefix = images.shape[:-2]
    return images.reshape(*prefix, 2, HEIGHT, 4, WIDTH).swapaxes(-3, -2).reshape(
        *prefix, BINS, HEIGHT, WIDTH)


def patches(tiles):
    if tiles.shape[-2:] != (HEIGHT, WIDTH):
        raise ValueError("Wrong block shape")
    return np.stack([tiles[..., y:y+32, x:x+32] for x, y in GRIDS], axis=-3).astype(np.float32)


def textured(grid):
    return (grid.std(axis=(-2, -1)) >= 12) & (np.ptp(grid, axis=(-2, -1)) >= 32)


def distance(a, b):
    return np.mean((a-b)**2, axis=(-2, -1))


def mad(a, b):
    return np.abs(a.astype(np.float32)-b).mean(axis=(-2, -1))


def descriptors(phase, tile, next_tile, entry):
    a, b = patches(tile), patches(next_tile)
    good = textured(a)
    gone = distance(a, b) >= 14**2
    features = np.stack([
        np.broadcast_to(np.asarray(phase)/7, entry.shape), entry/255,
        mad(tile, next_tile)/255, tile.mean(axis=(-2, -1))/255,
        tile.std(axis=(-2, -1))/128, good.mean(-1), gone.mean(-1),
        (good & gone).mean(-1),
    ], axis=-1)
    return np.concatenate((features, features[..., SECOND[0]]*features[..., SECOND[1]],
                           np.ones((*entry.shape, 1))), axis=-1)


def weak_targets(tiles):
    """Training only. Columns 8 and 16 supply absent-evidence targets, never inference input."""
    if tiles.shape != (17, BINS, HEIGHT, WIDTH):
        raise ValueError("Need the registered 17 training samples")
    grid = patches(tiles[:8])
    later = patches(tiles[[8, 16]])
    valuable = textured(grid)[None] & (distance(grid[None], later[:, None]) >= 14**2)
    result = []
    for candidate in grid:
        matches = distance(grid, candidate) <= 6**2
        result.append((valuable & matches[None]).mean(axis=(0, 1, 3)))
    return np.stack(result)


def training_moments(frames, previous=None):
    """Unnormalized sufficient statistics for one complete training bucket."""
    tiles = blocks(frames)
    y = weak_targets(tiles)
    incoming = np.empty((8, BINS), np.float32)
    incoming[0] = 0 if previous is None else mad(tiles[0], blocks(previous))
    incoming[1:] = mad(tiles[1:8], tiles[:7])
    x = descriptors(np.arange(8)[:, None], tiles[:8], tiles[1:9], incoming).reshape(-1, 45)
    return x.T@x, x.T@y.ravel(), len(x)


def fit_component_ridge(groups):
    """Average moments over candidates, then recordings, then connected components."""
    xx = np.zeros((45, 45), np.float64)
    xy = np.zeros(45, np.float64)
    total = 0
    for members in groups:
        if not members:
            raise ValueError("Empty training component")
        for a, b, n in members:
            if n <= 0:
                raise ValueError("Recording has no training observations")
            xx += a/(n*len(members))
            xy += b/(n*len(members))
        total += 1
    if not total:
        raise ValueError("No fitted components")
    penalty = np.eye(45)*.001
    penalty[-1, -1] = 0
    return np.linalg.solve(xx/total+penalty, xy/total)


class VideoMemory:
    """An online fixed-size store. Only a frozen coefficient vector exists outside slots."""
    def __init__(self, policy, weights=None):
        if policy not in POLICIES:
            raise ValueError("Unsupported policy")
        self.policy = policy
        self.weights = None
        if policy == "learned":
            w = np.asarray(weights, np.float64)
            if w.shape != (45,) or not np.isfinite(w).all():
                raise ValueError("Expected fixed finite ridge weights")
            self.weights = w.copy()
            self.weights.flags.writeable = False
        self.slots = np.zeros((RADIUS if policy == "full" else 4, BINS), dtype=SLOT)
        self.slots["time"].fill(-1)
        self.steps = 0

    def _scores(self, next_tile, target):
        prev = self.slots[3]
        x = prev["block"]
        if self.policy == "count":
            return np.zeros(BINS, np.float32)
        if self.policy == "change":
            return prev["score"].copy()
        if self.policy == "learned":
            d = descriptors((self.steps-1) % 8, x, next_tile, prev["score"])
            return (d@self.weights).astype(np.float32)
        grids = patches(x)
        leaving = (textured(grids) & (distance(grids, patches(next_tile)) >= 14**2)).mean(-1)
        if self.policy == "dedup":
            candidate = x.astype(np.float32)
            unique = distance(candidate, next_tile) > 6**2
            for j in range(3):
                if j != target:
                    older = self.slots[j]
                    unique &= (older["time"] < 0) | (distance(candidate, older["block"]) > 6**2)
            leaving += unique.astype(np.float64)
        return leaving.astype(np.float32)

    def push(self, image):
        if image.shape != (H, W) or image.dtype != np.uint8:
            raise ValueError("One grayscale screen per step")
        t = self.steps
        now = blocks(image)
        if self.policy in ("recent", "full"):
            slot = self.slots[t % len(self.slots)]
            slot["time"] = t
            slot["block"] = now
        else:
            history = self.slots[:3]
            history["time"][history["time"] < t-RADIUS+1] = -1
            latest = self.slots[3]
            if t:
                target = ((t-1)//8) % 3
                rank = self._scores(now, target)
                record = self.slots[target]
                new_bucket = record["time"]//8 != (t-1)//8
                replace = new_bucket if self.policy == "count" else new_bucket | (rank >= record["score"])
                record["block"][replace] = latest["block"][replace]
                record["score"][replace] = rank[replace]
                record["time"][replace] = t-1
                latest["score"] = mad(now, latest["block"])
            latest["time"] = t
            latest["block"] = now
        self.steps += 1

    def selection(self):
        if self.steps < RADIUS:
            raise ValueError("Insufficient visible history")
        mask = np.zeros((RADIUS, BINS), bool)
        t = self.slots["time"]
        valid = t >= 0
        rows, cols = np.nonzero(valid)
        frame = t[rows, cols] + RADIUS-self.steps
        assert np.all(frame >= 0) and np.all(frame < RADIUS)
        mask[frame, cols] = True
        assert int(mask.sum()) == len(cols) and mask[-1].all()
        return mask


def certify_cache(memory, reference):
    """The offline evaluator alone compares stored bytes to the visible reference history."""
    if reference.shape != (RADIUS, H, W):
        raise ValueError("Unexpected reference history")
    grid = blocks(reference)
    mask = memory.selection()
    duplicates = 0
    for cell in range(BINS):
        observed = set()
        for slot in memory.slots[:, cell]:
            t = int(slot["time"])
            if t < 0:
                continue
            pos = t+RADIUS-memory.steps
            assert mask[pos, cell] and np.array_equal(slot["block"], grid[pos, cell])
            raw = slot["block"].tobytes()
            duplicates += int(raw in observed)
            observed.add(raw)
    return mask, duplicates
