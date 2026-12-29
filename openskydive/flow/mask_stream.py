"""Held-out shape-cache schedules and deliberate non-task disturbances."""

from random import Random

from . import band_stream as base
from . import source_scene as scene
from . import source_status_scene as markers

BACKGROUNDS = ("quiet", "wash", "edge", "mixed")
MEASURED = ("bytes", "halo", "shape", "stripe")
MODES = ("dense", *MEASURED, "approved")


def design():
    known = {a.centers for a in scene.layouts()}
    for cases in (markers.design(), base.design()):
        known.update(e.layout.centers for e in cases)
    result = []
    for old in scene.layouts()[:32]:
        i = old.index
        seed = 190000000 + i
        rng = Random(seed)
        points = [
            (x + rng.randint(-4, 4), y + rng.randint(-4, 4))
            for x in (151, 181, 211)
            for y in (27, 70, 115)
        ]
        new = scene.Layout("new", i, seed, tuple(rng.sample(points, 4)))
        if new.centers in known:
            raise ValueError("reused layout")
        known.add(new.centers)
        clock = scene.clock(77000 + i)
        rng = Random(921000 + i)
        effects = tuple(
            (rng.choice(markers.DURATIONS), rng.randint(8, 36)) for _ in (0, 1)
        )
        result.extend(markers.Episode(a, clock, effects) for a in (old, new))
    return tuple(result)


def disturb(original, source, condition):
    if condition not in BACKGROUNDS:
        raise ValueError("unknown disturbance")
    if condition == "mixed":
        condition = ("quiet", "wash", "edge", "blue")[(source // 7) % 4]
    if condition == "quiet":
        return original
    rgb = original.copy()
    if condition == "blue":
        rgb[:, :, 2] ^= 1 + source % 254
    else:
        background = (rgb[:, :, 0] == 53) & (rgb[:, :, 1] == 69) & (rgb[:, :, 2] == 89)
        rgb[background] = (
            32 + 37 * source % 165,
            70 + 11 * source % 40,
            100 + source % 80,
        )
        if condition == "edge":
            rgb[2::24, 2] = (220 + source % 2, 95, 112)
    rgb.setflags(write=False)
    return rgb


def paint(case, name, condition):
    return [
        disturb(rgb, i, condition)
        for i, rgb in enumerate(base.paint(case, name, "quiet"))
    ]


def schedule(cases, timed=False):
    for case in cases:
        if timed and case.layout.index not in range(8, 16):
            continue
        for name in markers.SCENES:
            if timed and name == scene.CONTROL:
                continue
            for link in base.LINKS:
                for condition in BACKGROUNDS:
                    yield case, name, link, condition
