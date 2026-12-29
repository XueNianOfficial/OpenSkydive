"""Generate and gate the public synthetic inputs for the band reuse study."""

from dataclasses import dataclass
from hashlib import sha256
from random import Random

import numpy as np

from . import source_scene as original
from . import source_status_scene as scenes
from .source_memory import MAX_AGE

BACKGROUNDS = ("quiet", "ticker", "wide")
LINKS = {"ordinary": (0, "normal"), "impaired": (1, "both")}
MODES = ("dense", "frame", "halo", "core")


@dataclass(frozen=True)
class Sample:
    at: int
    source: int
    start: int
    rgb: np.ndarray


def design():
    known = {x.centers for x in original.layouts()}
    known.update(c.layout.centers for c in scenes.design())
    result = []
    for old in original.layouts()[:32]:
        i = old.index
        seed = 172000000 + i
        rng = Random(seed)
        grid = [
            (x + rng.randint(-4, 4), y + rng.randint(-4, 4))
            for x in (150, 180, 210)
            for y in (25, 69, 116)
        ]
        new = original.Layout("new", i, seed, tuple(rng.sample(grid, 4)))
        if new.centers in known:
            raise ValueError("previously used layout")
        known.add(new.centers)
        timing = original.clock(52000 + i)
        rng = Random(831000 + i)
        effects = tuple(
            (rng.choice(scenes.DURATIONS), rng.randint(8, 36)) for _ in range(2)
        )
        result.extend(scenes.Episode(a, timing, effects) for a in (old, new))
    return tuple(result)


def describe(case):
    t = case.timing
    return {
        "index": case.layout.index,
        "split": case.layout.split,
        "seed": case.layout.seed,
        "centers": case.layout.centers,
        "effects": case.effects,
        "captures": t.captures,
        "commands": [[c.at, c.op, c.target] for c in t.commands],
        "restored": t.restored,
        "end": t.end,
    }


def paint(case, name, background):
    if background not in BACKGROUNDS:
        raise ValueError("unknown background")
    images = []
    for source, (start, _, _) in enumerate(case.timing.captures):
        tiles, _ = scenes.world(case, name, start)
        rgb = scenes.raster(tiles, name == "masked")
        if background != "quiet":
            tint = (source % 251, 92, 108)
            for y in range(2, 144 if background == "wide" else 3, 24):
                rgb[y : y + 4, 2:8] = tint
        rgb.setflags(write=False)
        images.append(rgb)
    return images


def select(timing, plan):
    """Simulate admission from the fast channel, using no pixel or replay label."""
    high = -1
    for at, i, channel, _ in plan:
        if channel != "fast":
            continue
        start = timing.captures[i][0]
        if at < start:
            raise ValueError("delivery precedes capture")
        if i <= high:
            reason = "old"
        else:
            high = i
            reason = "expired" if at - start > MAX_AGE else "read"
        yield at, i, reason


def prepare(timing, link, images):
    plan = scenes.schedule(timing, *LINKS[link])
    gate = list(select(timing, plan))
    stream = [
        Sample(at, i, timing.captures[i][0], images[i])
        for at, i, reason in gate
        if reason == "read"
    ]
    return gate, stream


def rgb_digest(stream):
    digest = sha256()
    for sample in stream:
        digest.update(sample.source.to_bytes(4, "big"))
        digest.update(sample.rgb)
    return digest.hexdigest()
