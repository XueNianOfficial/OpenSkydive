"""Frozen RGB and arrival factors for the post-interruption marker test."""

from dataclasses import dataclass
from hashlib import sha256
from itertools import product
from random import Random

import numpy as np

from . import source_scene as base
from .source_memory import TARGETS, Frame, Hit

SCENES = (*base.SCENES, "masked")
TRANSPORT = ("normal", "delay", "replay", "both")
PLANS = tuple(product(range(4), TRANSPORT))
MARKER_MS = 2
DURATIONS = (12, 20, 32, 40, 56)


@dataclass(frozen=True, slots=True)
class Episode:
    layout: base.Layout
    timing: base.Clock
    # Two pairs of (disablement duration, time of relocation).
    effects: tuple[tuple[int, int], ...]


@dataclass(frozen=True, slots=True)
class Reading:
    digest: str
    fast: tuple[Hit, ...]
    marked: tuple[Hit, ...]
    slow: tuple[Hit, ...]


def design():
    old = base.layouts()
    known = {layout.centers for layout in old}
    result = []
    for layout in old[:32]:
        index = layout.index
        seed = 140000000 + index
        rng = Random(seed)
        pts = [
            (x + rng.randint(-4, 4), y + rng.randint(-4, 4))
            for x in (150, 180, 210)
            for y in (30, 72, 114)
        ]
        new = base.Layout("new", index, seed, tuple(rng.sample(pts, 4)))
        if new.centers in known:
            raise ValueError("repeated layout")
        known.add(new.centers)
        t = base.clock(25000 + index)
        effects = Random(811000 + index)
        params = tuple(
            (effects.choice(DURATIONS), effects.randint(8, 36)) for _ in range(2)
        )
        result.extend(Episode(a, t, params) for a in (layout, new))
    return result


def world(case, name, at):
    """Only rendering and post-hoc scoring can see the intervention."""
    if name not in SCENES:
        raise ValueError("unexpected scene")
    t = case.timing
    if at < t.commands[4].at:
        return base.state(case.layout, t, "steady", at)
    if name not in ("late", "disabled", "masked", "twin"):
        return base.state(case.layout, t, name, at)
    slot = int(at >= t.commands[5].at)
    age = at - t.commands[slot + 4].at
    duration, change = case.effects[slot]
    moved = name == "late" and age >= change
    tiles, active = base.state(case.layout, t, "moved" if moved else "steady", at)
    if name == "late" or age >= duration:
        return tiles, active
    target = t.restored[slot]
    del active[target]
    if name != "twin":
        visible = list(tiles)
        i = TARGETS.index(target)
        visible[i] = (target, tiles[i][1], False)
        tiles = tuple(visible)
    return tiles, active


def raster(tiles, mask):
    rgb = base.render(tiles)
    if mask:
        for _, (x, y), enabled in tiles:
            if not enabled:
                rgb[y + 7 : y + 9, x - 5 : x + 6] = (100, 100, 100)
    return rgb


def enabled(rgb, hits):
    """A same-source check. No command, status label or oracle coordinate."""
    result = []
    for hit in hits:
        x, y = hit.x, hit.y
        if x < 5 or y < 0 or x + 6 > rgb.shape[1] or y + 9 > rgb.shape[0]:
            continue
        patch = rgb[y + 7 : y + 9, x - 5 : x + 6, :2].astype(np.int16)
        green = patch[:, :, 1]
        if np.all((green > 128) & (green - patch[:, :, 0] >= 32)):
            result.append(hit)
    return tuple(result)


def frames(case, name):
    """Rendering is shared between the arms. No label goes to a reader."""
    unique = {}
    observations = []
    for start, _, _ in case.timing.captures:
        tiles, _ = world(case, name, start)
        if tiles not in unique:
            rgb = raster(tiles, name == "masked")
            quick = base.read(rgb, "fast")
            unique[tiles] = Reading(
                sha256(rgb).hexdigest(),
                quick,
                enabled(rgb, quick),
                base.read(rgb, "slow"),
            )
        observations.append(unique[tiles])
    return tuple(observations)


def schedule(timing, lost, delivery):
    """Arrival plan only. Capture zero is the first source, before any losses."""
    if (lost, delivery) not in PLANS or type(lost) is not int:
        raise ValueError("unknown transport")
    dropped = set()
    for cmd in timing.commands[4:]:
        post = [i for i, (s, _, _) in enumerate(timing.captures) if s >= cmd.at]
        dropped.update(post[:lost])
    plan = []
    for i, (start, fast, slow) in enumerate(timing.captures):
        if i in dropped:
            continue
        now = start + fast + MARKER_MS
        if delivery in ("delay", "both") and (i + 1) % 5 == 0:
            now += 31
        plan.append((now, i, "fast", False))
        if delivery in ("replay", "both") and (i + 1) % 7 == 0:
            plan.append((now + 41, i, "fast", True))
        if slow is not None:
            plan.append((start + slow, i, "slow", False))
    return tuple(event for event in sorted(plan) if event[0] < timing.end)


def deliver(timing, observations, plan, use_marker):
    events = []
    for at, i, channel, replay in plan:
        record = observations[i]
        if channel == "fast":
            hits = record.marked if use_marker else record.fast
        else:
            hits = record.slow
        frame = Frame(i, timing.captures[i][0], channel, hits)
        events.append(base.Callback(at, frame, replay))
    return events
