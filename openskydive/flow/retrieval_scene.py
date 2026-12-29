"""Synthetic observation-only task binding with independently indexed truth."""

from dataclasses import dataclass

import numpy as np

SCENES = ("static", "shuffle", "drops", "near", "twins")
COUNTS = (4, 16, 64)
EPISODES = 64
LENGTH = 12
TEST_STREAM = 0x52565231


@dataclass(frozen=True)
class Scene:
    cues: np.ndarray
    images: np.ndarray
    sources: np.ndarray
    objects: np.ndarray
    target: np.ndarray


def render(rng, icons):
    """Vary gain, brightness and noise. A fifth of views lose a horizontal stripe."""
    flat = icons.reshape(-1, 8, 8)
    n = len(flat)
    value = rng.uniform(-0.15, 0.15, (n, 1, 1)) + flat * rng.uniform(0.6, 1, (n, 1, 1))
    value += rng.normal(0, 0.08, value.shape)
    subset = np.flatnonzero(rng.random(n) < 0.2)
    start = rng.integers(0, 7, len(subset))
    bands = rng.random((len(subset), 1))
    for offset in (0, 1):
        value[subset, start + offset] = bands
    return np.clip(value, 0, 1).astype(np.float32).reshape(icons.shape)


def scene(count, condition):
    """Generate aligned clips. The final frame is for scoring delayed issues only."""
    if count not in COUNTS or condition not in SCENES:
        raise ValueError("unknown scene")
    seeds = np.random.SeedSequence(TEST_STREAM, spawn_key=(count,)).spawn(6)
    atlas, layout, visibility, camera, drops, edits = map(np.random.default_rng, seeds)
    batch = EPISODES
    icons = atlas.integers(0, 2, size=(batch, count + 2, 8, 8), dtype=np.uint8)
    # Identity 0 is the parent target, 2 interrupts it, 3 is a revision.
    # 1 is a distractor. The last two entries replace hidden icons.
    if condition == "near":
        icons[:, 1] = icons[:, 0]
        bits = edits.random((batch, 64)).argsort(1)[:, :4]
        icons[:, 1].reshape(batch, 64)[np.arange(batch)[:, None], bits] ^= 1
    if condition == "twins":
        icons[:, 1] = icons[:, 0]
    cues = render(camera, icons[:, [0, 2, 3]])
    permutation = layout.random((batch, LENGTH, count)).argsort(-1)
    if condition != "shuffle":
        permutation[:, 1:] = permutation[:, :1]
    hidden = visibility.random((batch, LENGTH)) < 0.2
    hidden |= np.arange(LENGTH)[None, :] < visibility.integers(0, 5, (batch, 1))
    hidden[:, 7:9] = False
    objects = permutation.copy()
    for identity in (0, 1) if condition == "twins" else (0,):
        objects[(objects == identity) & hidden[:, :, None]] = count + identity
    glyphs = icons[np.arange(batch)[:, None, None], objects]
    frames = render(camera, glyphs)
    # Acquisition happens on a 16 ms grid. The matcher sees only delivered
    # frames. Never fill holes by repeating the last observation.
    sources = np.broadcast_to(np.arange(LENGTH - 1), (batch, LENGTH - 1))
    if condition == "drops":
        sources = np.sort(drops.random(sources.shape).argsort(-1)[:, :5], axis=-1)
    images = frames[np.arange(batch)[:, None], sources]
    target = np.zeros(batch, np.int64)
    if condition == "twins":
        # Same observation prefix and suffix, opposite latent identities.
        cues, images, sources, objects = [
            np.repeat(a[::2], 2, axis=0) for a in (cues, images, sources, objects)
        ]
        target[1::2] = 1
    return Scene(cues, images, sources, objects, target)


def query(cues, memory):
    """Process bind, interrupt, revise and resume. No restore-time focus."""
    if memory not in ("stack", "flat"):
        raise ValueError("unknown memory")
    from . import resume_model as rm

    parents = [] if memory == "stack" else None
    active = None
    for i, event in enumerate((rm.BIND, rm.INTERRUPT, rm.REVISE, rm.RESUME)):
        new = cues[:, i].copy() if event != rm.RESUME else None
        active = rm._transition(event, active, new, parents)
    return active
