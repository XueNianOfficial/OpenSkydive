"""Matched uniform exposure across arms; two releases keep independent global index spaces."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from openskydive.desktop_policy.data import fingerprint
from .data import SOURCE_ID, Partition
from .protocol import ARMS, BATCH, VIDEO_BATCH, VIDEO_OFFSET, require


def cycles(population, batch, steps, seed):
    """Every epoch is a permutation. At a boundary, draw the head conditional on no row repeat."""
    pool = np.asarray(population, dtype=np.int64)
    require(pool.ndim == 1 and len(pool) >= batch > 0 and steps > 0
            and len(set(pool)) == len(pool) and np.all(pool >= 0), "invalid training pool")
    rng = np.random.Generator(np.random.PCG64(seed))
    result = np.empty(steps * batch, dtype=np.int64)
    for offset in range(0, len(result), len(pool)):
        overlap = offset % batch
        if not overlap:
            epoch = rng.permutation(pool)
        else:
            taken = result[offset-overlap:offset]
            available = pool[~np.isin(pool, taken)]
            head = rng.permutation(available)[:batch-overlap]
            epoch = np.concatenate((head, rng.permutation(pool[~np.isin(pool, head)])))
        chunk = result[offset:offset+len(pool)]
        chunk[:] = epoch[:len(chunk)]
    return result.reshape(steps, batch)


def order_digest(parts, order):
    keys = np.concatenate([np.column_stack((np.full(len(p), SOURCE_ID[p.name]), p.indices))
                           for p in parts])
    return fingerprint(keys[order])


@dataclass
class Schedule:
    agents: tuple[Partition, ...]
    order: np.ndarray
    video: Partition | None
    triples: np.ndarray | None

    def stats(self):
        prev = np.concatenate([p.prev for p in self.agents])
        nxt = np.concatenate([p.nxt for p in self.agents])
        observations, frames = {}, {k: 0 for k in SOURCE_ID}
        start = 0
        for part in self.agents:
            take = (self.order >= start) & (self.order < start + len(part))
            local = self.order[take] - start
            observations[part.name] = len(local)
            frames[part.name] = int(len(local) + (part.prev[local] >= 0).sum()
                                    + (part.nxt[local] >= 0).sum())
            start += len(part)
        if self.video:
            frames["video"] = int(self.triples.size) * 3
        return dict(action_order=order_digest(self.agents, self.order),
                    video_order=order_digest((self.video,), self.triples) if self.video else None,
                    unique_actions=len(np.unique(self.order)),
                    unique_triples=len(np.unique(self.triples)) if self.video else 0,
                    action_observations=int(self.order.size),
                    action_observations_by_release=observations, expected_frame_reads=frames,
                    video_triples=int(self.triples.size) if self.video else 0,
                    action_adjacent=int((prev[self.order] >= 0).sum()),
                    action_forecast_targets=int((nxt[self.order] >= 0).sum()))

    def batch(self, step):
        """Scatter each release's local rows back into the original random order."""
        idx = self.order[step]
        n = len(idx) + (0 if self.video is None else self.triples.shape[1])
        x, y = {}, {}

        def assign(dest, src, positions):
            for name, items in src.items():
                if name not in dest:
                    dest[name] = np.empty((n, *items.shape[1:]), dtype=items.dtype)
                dest[name][positions] = items

        start = 0
        for part in self.agents:
            take = np.flatnonzero((idx >= start) & (idx < start + len(part)))
            if len(take):
                local = idx[take] - start
                assign(x, part.observe(local), take)
                assign(y, part.labels(local), take)
            start += len(part)
        require(np.all((idx >= 0) & (idx < start)), "bad merged action index")
        if self.video is not None:
            local = self.triples[step]
            require(np.all(self.video.prev[local] >= 0) and np.all(self.video.nxt[local] >= 0),
                    "incomplete video triple")
            assign(x, self.video.observe(local), slice(len(idx), n))
            assign(y, self.video.labels(local), slice(len(idx), n))
        return x, y


def schedule(data, arm, steps, seed):
    require(arm in ARMS, "unknown arm")
    keys = ("v1",) if arm.endswith("V") else ("v1", "v2")
    parts = tuple(data[k] for k in keys)
    require(all(part.split == "train" and part.name == k
                for k, part in zip(keys, parts, strict=True)), "wrong action stream")
    actions = cycles(np.arange(sum(map(len, parts))), BATCH, steps, seed)
    if arm == "X0":
        return Schedule(parts, actions, None, None)
    video = data["video"]
    require(video.name == "video" and video.split == "train", "wrong video stream")
    triples = cycles(video.eligible, VIDEO_BATCH, steps, seed + VIDEO_OFFSET)
    return Schedule(parts, actions, video, triples)
