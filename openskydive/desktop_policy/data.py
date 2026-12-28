"""Read only train/dev sidecars and their indexed RGB frames. Offline only."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from openskydive.desktop_data.actions import CLASSES, COORDINATE
from .model import WIDTH, HEIGHT, LENGTH, HISTORY, bytes_array, history_array


def sha256(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def schedule(eligible, count, seed):
    """Permutation cycles give identical anchors for every model."""
    pool = np.asarray(eligible, dtype=np.int64)
    if not len(pool) or count <= 0:
        raise ValueError("empty training schedule")
    rng = np.random.default_rng(seed)
    return np.concatenate([rng.permutation(pool)
                           for _ in range((count + len(pool)-1) // len(pool))])[:count]


def fingerprint(indices):
    return hashlib.sha256(np.asarray(indices, dtype="<i8").tobytes()).hexdigest()


class Partition:
    """Local metadata indices, global NPY indices, checked same-source neighbors."""
    def __init__(self, root, kind, split):
        if kind not in ("agentnet", "video") or split not in ("train", "dev"):
            raise ValueError("only training and development partitions are supported")
        self.kind, self.split = kind, split
        self.labeled = kind == "agentnet"
        folder = Path(root) / kind
        sidecar = folder / f"{split}.jsonl"
        self.sidecar_sha = sha256(sidecar)
        with sidecar.open("r", encoding="utf8") as f:
            records = [json.loads(line) for line in f]
        if not records or any(r["split"] != split for r in records):
            raise ValueError("empty or mixed partition")
        self.frames = np.load(folder / "frames.npy", allow_pickle=False, mmap_mode="r")
        if self.frames.dtype != np.uint8 or self.frames.shape[1:] != (HEIGHT, WIDTH, 3):
            raise ValueError("unexpected image geometry")
        n = len(records)
        self.indices = np.asarray([r["index"] for r in records], dtype=np.int64)
        if (np.any(self.indices < 0) or np.any(self.indices >= len(self.frames)) or
                np.any(np.diff(self.indices) <= 0)):
            raise ValueError("duplicate or invalid frame index")
        self.prev = np.full(n, -1, dtype=np.int64)
        self.nxt = np.full(n, -1, dtype=np.int64)
        self.dt = np.zeros(n, dtype=np.float32)
        self.action = np.full(n, -100, dtype=np.int64)
        self.xy = np.zeros((n, 2), dtype=np.float32)
        self.point = np.zeros(n, dtype=bool)
        self.tokens = np.zeros((n, LENGTH), dtype=np.int16)
        self.history = np.zeros((n, HISTORY, 4), dtype=np.float32)
        if self.labeled:
            self.tokens[:] = bytes_array([r["instruction"] if r["instruction_valid"] else ""
                                          for r in records])
            self.history[:] = history_array([r["history"] for r in records])
        source = "trajectory" if self.labeled else "video"
        self.sources = np.asarray([r[source] for r in records])
        # Used only for clustered development uncertainty estimates.
        self.groups = np.asarray([r.get("group", r[source]) for r in records])
        self.boxes = np.asarray([r["box"] for r in records], dtype=np.float32)
        if self.boxes.shape != (n, 4) or np.any(self.boxes[:, 2:] <= 0):
            raise ValueError("invalid content bounds")
        for i, r in enumerate(records):
            j = r["previous_index"]
            if j != -1:
                if (not i or j != self.indices[i-1] or j+1 != self.indices[i] or
                        records[i-1][source] != r[source] or
                        records[i-1]["step"]+1 != r["step"]):
                    raise ValueError("noncausal or cross-partition previous_index")
                self.prev[i], self.nxt[i-1] = i-1, i
                if not self.labeled:
                    self.dt[i] = 1000 * (r["pts_s"]-records[i-1]["pts_s"])
                    if not np.isfinite(self.dt[i]) or self.dt[i] <= 0:
                        raise ValueError("video PTS must increase")
            if self.labeled:
                self.action[i] = CLASSES.index(r["action"])
                if r["xy_valid"]:
                    x, y = r["xy"]
                    if r["action"] not in COORDINATE or not (0 <= x <= 1 and 0 <= y <= 1):
                        raise ValueError("invalid point target")
                    self.xy[i], self.point[i] = (x, y), True
        self.eligible = (np.arange(n) if self.labeled else
                         np.flatnonzero((self.prev >= 0) & (self.nxt >= 0)))

    def __len__(self):
        return len(self.indices)

    def stats(self):
        return dict(n=len(self), eligible=len(self.eligible), sources=len(set(self.sources)),
                    groups=len(set(self.groups)),
                    sidecar=self.sidecar_sha, previous=int((self.prev >= 0).sum()),
                    history=int((self.history[..., 0] > 0).any(1).sum()), points=int(self.point.sum()),
                    text=int((self.tokens[:, 0] > 0).sum()))

    def _rows(self, x):
        idx = np.asarray(x)
        if idx.ndim != 1 or not np.issubdtype(idx.dtype, np.integer) or np.any(
                (idx < 0) | (idx >= len(self))):
            raise IndexError("invalid local row selection")
        return idx

    def _optional_frames(self, local):
        valid = local >= 0
        dst = np.zeros((len(local), HEIGHT, WIDTH, 3), dtype=np.uint8)
        dst[valid] = self.frames[self.indices[local[valid]]]
        return dst, valid

    def observe(self, rows):
        """No access to current targets or future rows."""
        idx = self._rows(rows)
        prior, valid = self._optional_frames(self.prev[idx])
        return dict(rgb=self.frames[self.indices[idx]], tokens=self.tokens[idx].astype(np.int64),
                    history=self.history[idx], prev_rgb=prior, prev_valid=valid, dt_ms=self.dt[idx])

    def labels(self, rows, *, change=True):
        idx = self._rows(rows)
        result = dict(action=self.action[idx], xy=self.xy[idx], point=self.point[idx])
        if change:
            rgb, valid = self._optional_frames(self.nxt[idx])
            result.update(next_rgb=rgb, next_valid=valid)
        return result


def stack(batch):
    return {k: np.concatenate([item[k] for item in batch]) for k in batch[0]}


def transfer(items, device):
    return {k: torch.as_tensor(x, device=device) for k, x in items.items()}


def distinct_batches(part, batch, steps, seed):
    """Use deterministic swaps to avoid batching current and future frames together."""
    if batch < 1 or steps < 1:
        raise ValueError("positive batch and duration required")
    _, source = np.unique(part.sources, return_inverse=True)
    if len(np.unique(source[part.eligible])) < batch:
        raise ValueError("too few independent trajectories")
    count = steps * batch
    order = schedule(part.eligible, count + len(part.eligible), seed)
    for pos in range(0, count, batch):
        taken = set()
        for i in range(pos, pos+batch):
            if source[order[i]] in taken:
                j = i+1
                while j < len(order) and source[order[j]] in taken:
                    j += 1
                if j == len(order):
                    raise ValueError("failed to allocate independent trajectory batch")
                order[i], order[j] = order[j], order[i]
            taken.add(source[order[i]])
    return order[:count].reshape(steps, batch)


def minibatch(agent, idx, video=None, video_idx=None):
    x, y = agent.observe(idx), agent.labels(idx)
    if video is not None:
        if agent.split != video.split or agent.kind != "agentnet" or video.kind != "video":
            raise ValueError("misaligned mixed training streams")
        x, y = stack((x, video.observe(video_idx))), stack((y, video.labels(video_idx)))
    return x, y
