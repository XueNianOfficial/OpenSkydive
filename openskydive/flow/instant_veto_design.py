"""Frozen design for a synthetic instant-reader veto holdout."""

from dataclasses import dataclass
from random import Random

from .source_scene import Clock, Command, Layout, Point

CADENCES = {"dense": (4, 6, 8), "sparse": (8, 12, 16)}
VISIBLE = ("steady", "absent", "move", "bounce", "disable", "blink", "hide", "return")
SCENES = (*VISIBLE, "twin")
SIZE = 64


@dataclass(frozen=True)
class Case:
    layout: Layout
    spare: Point
    timing: Clock
    effects: tuple[tuple[int, int], ...]


def design():
    """No geometry, timing or effect is selected by an outcome."""
    seen = set()
    for group, (cadence, intervals) in enumerate(CADENCES.items()):
        for i in range(SIZE):
            seed = 2712202600 + 1000 * group + i
            geometry = Random(seed)
            first = (geometry.randint(16, 19), geometry.randint(15, 128))
            points = [
                (x + geometry.randint(-5, 5), y + geometry.randint(-5, 5))
                for x in (54, 90, 126, 162, 198)
                for y in (18, 54, 90, 126)
            ]
            b, c, d, spare = geometry.sample(points, 4)
            layout = Layout(cadence, i, seed, (first, b, c, d))
            if layout.centers in seen:
                raise ValueError("duplicate held-out coordinates")
            seen.add(layout.centers)

            order = Random(seed + 10_000).sample("ABCD", 4)
            rng = Random(seed + 20_000)
            end = 0
            commands = []
            for op, target in zip(
                ("bind", "push", "revise", "push", "pop", "pop"),
                [*order, None, None],
                strict=True,
            ):
                commands.append(Command(end, op, target))
                end += rng.randint(64, 96)
            t = rng.randrange(intervals[0])
            phase = rng.randrange(3)
            captures = []
            while t < end:
                fast = rng.randint(5, 9)
                slow = rng.randint(15, 27) if len(captures) % 3 == phase else None
                captures.append((t, fast, slow))
                t += rng.choice(intervals)
            timing = Clock(tuple(commands), end, (order[2], order[0]), tuple(captures))
            changes = Random(seed + 30_000)
            effects = tuple(
                (changes.randint(4, 22), changes.randint(3, 11)) for _ in range(2)
            )
            yield Case(layout, spare, timing, effects)
