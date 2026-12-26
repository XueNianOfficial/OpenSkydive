"""Pixel-only relative pointing with an optional local target search."""

from dataclasses import dataclass

import numpy as np

from .servo_pixels import HEIGHT, RADIUS, WIDTH, Point, read_pointer, read_target

PERIOD = 16
TRANSPORT = 12
DISPATCH = 8
DECISIONS = (0, 2, 4, 6)
CLICK_FRAME = DECISIONS[-1] + (TRANSPORT + DISPATCH) // PERIOD


@dataclass(frozen=True)
class Policy:
    mode: str
    forecast: bool = False
    guard: bool = False
    local: bool = False


POLICIES = {
    "hidden": Policy("hidden"),
    "overlay": Policy("overlay"),
    "hotspot": Policy("hotspot"),
    "hidden_lead": Policy("hidden", forecast=True),
    "overlay_lead": Policy("overlay", forecast=True),
    "lead": Policy("hotspot", forecast=True),
    "guard": Policy("hotspot", forecast=True, guard=True),
    "local": Policy("hotspot", forecast=True, guard=True, local=True),
}


def clip(x: int, y: int) -> Point:
    return min(WIDTH - 1, max(0, x)), min(HEIGHT - 1, max(0, y))


def on_target(pointer: Point, target: Point | None) -> bool:
    return (
        target is not None
        and max(abs(p - t) for p, t in zip(pointer, target)) <= RADIUS
    )


class Controller:
    """No access to the motion law, gain, unobserved frames or outcomes."""

    def __init__(self, start: Point, policy: Policy):
        self.policy = policy
        self.start = start
        self.source = -1
        self.target: Point | None = None
        self.pointer: Point | None = None
        self.history: list[tuple[int, Point]] = []
        self.commands: list[tuple[int, Point]] = []
        self.full = self.crops = 0

    def observe(self, source: int, image: np.ndarray):
        if source <= self.source:
            raise ValueError("frames must arrive in order")
        self.source = source
        self.pointer = read_pointer(image, self.policy.mode)
        target = None
        if self.policy.local and self.history:
            self.crops += 1
            target = read_target(image, self.history[-1][1])
        if target is None:
            self.full += 1
            target = read_target(image)
        self.target = target
        if target is not None:
            self.history = self.history[-1:] + [(source, target)]

    def estimate(self) -> Point | None:
        # Replay only movements absent from this observation. The hidden
        # control knows its starting position and all requested deltas.
        if self.policy.mode == "hidden":
            pos, stamp = self.start, -1
        else:
            pos, stamp = self.pointer, self.source * PERIOD
        if pos is None:
            return None
        for when, (dx, dy) in self.commands:
            if when > stamp:
                pos = clip(pos[0] + dx, pos[1] + dy)
        return pos

    def aim(self, frame: int) -> Point | None:
        if not self.policy.forecast or self.target is None or len(self.history) < 2:
            return self.target
        (a, old), (b, now) = self.history
        return tuple(
            q + round((q - p) * (frame - b) / (b - a)) for p, q in zip(old, now)
        )

    def decide(self, tick: int) -> Point | bool:
        if tick not in DECISIONS or self.source < 0 or self.source > tick:
            raise ValueError("invalid observation or decision time")
        due = tick * PERIOD + TRANSPORT + DISPATCH
        pos = self.estimate()
        # The last relative movement has to last until the click.
        if tick == DECISIONS[-1]:
            if self.policy.guard and self.source != tick:
                return False
            return pos is not None and on_target(pos, self.aim(CLICK_FRAME))
        goal = self.aim(CLICK_FRAME if tick == DECISIONS[-2] else due // PERIOD)
        delta = (
            (0, 0)
            if pos is None or goal is None
            else (goal[0] - pos[0], goal[1] - pos[1])
        )
        self.commands.append((due, delta))
        return delta
