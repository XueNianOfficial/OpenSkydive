"""A short visible or invisible request renewal with a missed excursion."""

from itertools import product

from ..flow import band_stream, source_scene
from ..flow.source_status_scene import enabled
from .change_filter import MODES, selected
from .source_pairs import Read, check

MS = 1_000_000
SINCE = 20 * MS
UNTIL = 52 * MS
SCENES = ("steady", "move", "excursion")
DIRECT_MS = (0, 12, 24, 36, 48, 60)


def positions(layout, scene, start_ms):
    a, b = layout.centers[:2]
    changed = start_ms >= 8 and (
        scene == "move" or (scene == "excursion" and start_ms < 20)
    )
    return (b, a) if changed else (a, b)


def locate(rgb):
    hits = enabled(rgb, source_scene.read(rgb, "fast"))
    check(
        len(hits) == 2 and {h.target for h in hits} == {"A", "B"},
        "unexpected detection",
    )
    target = next(h for h in hits if h.target == "A")
    return target.x, target.y


def stream(layout, scene, loss, visible):
    """A cache only redelivers its original reading. The new command can reuse old pixels."""
    check(scene in SCENES, "unknown synthetic scene")
    for j, at in enumerate(DIRECT_MS):
        source = 1 + 2 * j
        if loss and source == 5:
            continue
        a, b = positions(layout, scene, at - 5)
        rgb = source_scene.render((("A", a, True), ("B", b, True)))
        xy = locate(rgb)
        for cached in (False, True):
            t = (at + 4 * int(cached)) * MS
            generation = int(visible and t >= SINCE)
            yield (
                t,
                Read(source + int(cached), source, generation, cached, "A", "open", xy),
            )


def score(observations, ids, goal):
    for at, read in observations:
        if read.seq not in ids or not SINCE <= at < UNTIL:
            continue
        check(not read.cached, "cache as new observation")
        if read.xy != goal:
            label = "wrong"
        elif at - 5 * MS < SINCE:
            label = "aligned_non_strict"
        else:
            label = "strict"
        return [read.seq, label, at - SINCE]
    return [None, "absent", None]


def run(layout, scene, loss, visible):
    observations = list(stream(layout, scene, loss, visible))
    kept = {m: list(selected(iter(observations), m)) for m in MODES}
    goal = positions(layout, scene, 20)[0]
    return {
        "split": layout.split,
        "index": layout.index,
        "scene": scene,
        "loss": loss,
        "visible": visible,
        "stream": [[t, r.seq, r.source, r.generation, *r.xy] for t, r in observations],
        "kept": kept,
        "first": {m: score(observations, ids, goal) for m, ids in kept.items()},
    }


def panel():
    layouts = [case.layout for case in band_stream.design()]
    check(
        len(layouts) == len({layout.centers for layout in layouts}) == 64,
        "unpaired layouts",
    )
    return [
        run(*spec) for spec in product(layouts, SCENES, (False, True), (False, True))
    ]
