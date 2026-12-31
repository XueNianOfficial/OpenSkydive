"""Offline training labels. Only this side of the interface sees the physical editor."""

from __future__ import annotations

import hashlib
from pathlib import Path
from time import perf_counter

import numpy as np

from ..revision_memory.control import load_controller
from ..revision_memory.memory_robust import load_robust
from ..revision_memory.onset_memory import OnsetMemory
from ..revision_memory.scenario import (
    Episode, HORIZON, TICK_MS, FIRST, SECOND, HOLD, CANCEL, WAIT, LEFT, RIGHT, UP, ESC,
)
from .pace import HISTORY, WINDOW, history_estimate, observation
from .scene import BRANCHES, DELAYS, RATES, RECEIPTS, SIZES, STREAMS, make_scene, past_images

MOTOR = Path("artifacts/control/locked_731229/full.pt")
MEMORY = Path("artifacts/memory/robust/79501.pt")
WEIGHTS = {
    MOTOR: "4022393b7daedb4579a2acf65664bf9e6e4a8d8602b328334a25667e4ebd8568",
    MEMORY: "b13dce37816237df320b2da6601604b49ba57a4ecfb4fcada3e1d9000d3a4418",
}
MASKS = 2**WINDOW
INTENTS = (FIRST, SECOND, HOLD, CANCEL)
INTENT_MASS = np.array([2, 2, 4, 1], dtype=np.float64)/9


def load_frozen():
    for path, digest in WEIGHTS.items():
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Wrong frozen weights at {path}")
    return (OnsetMemory(load_robust(MEMORY, "full_aug", device="cpu")),
            load_controller(MOTOR, device="cpu"))


def read_scene(i, split, memory, factory):
    """Stream past RGB through frozen modules before any intervention."""
    if split not in ("train", "dev"):
        raise ValueError("Only development and training are supported")
    scenes = [make_scene(i, h, c, split) for h, c in STREAMS]
    writer = memory.new_writer(batch=len(scenes))
    for images, ticks in zip(zip(*(p.frames for p in scenes), strict=True),
                             zip(*(p.elapsed_ms for p in scenes), strict=True), strict=True):
        writer.push(np.stack(images), np.asarray(ticks))
    data, stamps, _ = writer.snapshot()
    stamps += np.array([int(p.times_ms[0]) for p in scenes])[:, None]
    logits = memory.batch_read(data, stamps, np.stack([p.current for p in scenes]))
    before, after = zip(*(past_images(i, k, split) for k in range(len(RATES))), strict=True)
    past = history_estimate(factory, np.stack(before), np.stack(after))
    return scenes, logits, past


def revision_labels(p, swapped, actions, ordinary_ok):
    """Ideal *post-adoption* motor, conditioned on the actual signed prefix.

    The teacher knows the requested goal, lag, and true current display at each
    tick. It cannot undo an earlier UP. It pursues the old layout until the swap
    is visible. It is a training surrogate, not an achievable-score certificate.
    """
    n = len(actions)
    scores = np.zeros((n, len(RECEIPTS), len(DELAYS), len(INTENTS)), bool)
    signed = np.zeros(n, np.int32)
    committed = np.zeros(n, bool)
    for tick in range(max(RECEIPTS)+1):
        if tick in RECEIPTS:
            r = RECEIPTS.index(tick)
            for j, delay in enumerate(DELAYS):
                ready = tick + delay
                scores[:, r, j, HOLD] = ~committed
                scores[:, r, j, CANCEL] = (~committed) & (ready+p.lag <= HORIZON)
                # A late confirmation of the same goal is allowed by the ledger.
                scores[:, r, j, FIRST] = committed & ordinary_ok
                for goal in (FIRST, SECOND):
                    position = signed.copy()
                    active = ~committed
                    for t in range(ready, HORIZON):
                        side = int(p.sides[goal]) ^ int(swapped and t >= p.swap_tick)
                        target = 4*(2*side-1)
                        up = active & (position == target) & (t >= p.gate_tick)
                        scores[:, r, j, goal] |= up & (t+p.lag <= HORIZON)
                        active &= ~up
                        position += np.sign(target-position) * active
        a = actions[:, tick]
        signed = np.clip(signed + (a == RIGHT) - (a == LEFT), -5, 5)
        committed |= (a == UP) | (a == ESC)
    return scores


def collect_scene(i, split, memory, factory):
    """Observe every 5-bit veto sequence under the unchanged motor and RGB loop."""
    scenes, logits, past = read_scene(i, split, memory, factory)
    n = len(BRANCHES)*MASKS
    episodes = [Episode(scenes[b//2], FIRST, swap)
                for b, (_, _, swap) in enumerate(BRANCHES) for _ in range(MASKS)]
    masks = np.tile(np.arange(MASKS), len(BRANCHES))
    motor = factory.batch_from_logits(np.repeat(logits, 2*MASKS, axis=0), np.full(n, FIRST))
    obs = np.empty((n, WINDOW, 3), np.int8)
    allowed = np.empty((n, WINDOW), bool)
    prev = np.full(n, WAIT)
    for tick in range(HORIZON):
        images = np.stack([e.rgb() for e in episodes])
        sent = motor(images, np.full(n, tick*TICK_MS), prev)
        if tick < WINDOW:
            obs[:, tick] = observation(motor)
            allowed[:, tick] = (sent == LEFT) | (sent == RIGHT)
            sent[allowed[:, tick] & (((masks >> tick) & 1) != 0)] = WAIT
        for e, a in zip(episodes, sent, strict=True):
            e.advance(a)
        prev = sent
    results = [e.finish() for e in episodes]
    actions = np.array([e.actions for e in episodes], np.int8).reshape(-1, MASKS, HORIZON)
    success = np.array([r.success for r in results]).reshape(-1, MASKS)
    elapsed = np.array([r.effect_tick if r.success else HORIZON for r in results],
                       np.float32).reshape(-1, MASKS) / HORIZON
    revised = np.stack([revision_labels(scenes[b//2], swap, actions[b], success[b])
                        for b, (_, _, swap) in enumerate(BRANCHES)])
    obs = obs.reshape(-1, MASKS, WINDOW, 3)
    allowed = allowed.reshape(-1, MASKS, WINDOW)
    # All masks sharing the prior actions must have exactly the same observation.
    for t in range(WINDOW):
        low = masks[:MASKS] % (1 << t)
        if not (np.array_equal(obs[:, :, t], obs[:, low, t])
                and np.array_equal(allowed[:, :, t], allowed[:, low, t])):
            raise AssertionError("A future veto bit affected a current observation")
    return dict(obs=obs, eligible=allowed, actions=actions, success=success, elapsed=elapsed,
                revised=revised, history=np.broadcast_to(past, (len(BRANCHES), len(RATES), HISTORY)))


def collect(count, split, memory, factory):
    if split not in ("train", "dev") or not 1 <= count <= SIZES[split]:
        raise ValueError("Invalid collection split or size")
    start = perf_counter()
    rows = []
    for i in range(count):
        rows.append(collect_scene(i, split, memory, factory))
        if (i+1) % 20 == 0 or i+1 == count or i == 0:
            print(f"{split}: {i+1}/{count} scenes, {perf_counter()-start:.2f}s", flush=True)
    return {k: np.concatenate([row[k] for row in rows]) for k in rows[0]}
