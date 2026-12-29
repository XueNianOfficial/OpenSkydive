"""Held-out clocks for the pending-action test. No outcome-based sampling."""

from random import Random

from .instant_veto_design import CADENCES, SIZE, Case
from .source_scene import Clock, Command, Layout

SEED = 2712530000
ARMS = ("lock8", "lock4", "lock2", "lock0", "refresh8", "refresh2")
PRIMARY = ("lock2", "refresh8")


def holdout():
    """Keep all layouts, including returns preempted by the next command."""
    seen = set()
    for group, (name, intervals) in enumerate(CADENCES.items()):
        for index in range(SIZE):
            seed = SEED + 1000 * group + index
            geometry = Random(seed)
            first = (geometry.randint(24, 28), geometry.randint(12, 131))
            sites = [
                (x + geometry.randint(-4, 4), y + geometry.randint(-4, 4))
                for x in (64, 100, 136, 172, 208)
                for y in (18, 54, 90, 126)
            ]
            b, c, d, spare = geometry.sample(sites, 4)
            layout = Layout(name, index, seed, (first, b, c, d))
            if layout.centers in seen:
                raise ValueError("repeated coordinates")
            seen.add(layout.centers)

            order = Random(seed + 10_000).sample("ABCD", 4)
            clock = Random(seed + 20_000)
            end = 0
            commands = []
            for op, target in zip(
                ("bind", "push", "revise", "push", "pop", "pop"),
                [*order, None, None],
                strict=True,
            ):
                commands.append(Command(end, op, target))
                end += clock.randint(18, 62) if op == "pop" else clock.randint(64, 96)
            t = clock.randrange(intervals[0])
            phase = clock.randrange(3)
            captures = []
            while t < end:
                fast = clock.randint(3, 12)
                slow = clock.randint(15, 27) if len(captures) % 3 == phase else None
                captures.append((t, fast, slow))
                t += clock.choice(intervals)
            timing = Clock(tuple(commands), end, (order[2], order[0]), tuple(captures))
            changes = Random(seed + 30_000)
            effects = tuple(
                (changes.randint(4, 22), changes.randint(3, 11)) for _ in range(2)
            )
            yield Case(layout, spare, timing, effects)
