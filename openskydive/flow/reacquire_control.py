"""One optional correction from delivered images and past commands only."""

from dataclasses import dataclass

from .reacquire_expert import Expert, History
from .servo_control import POLICIES, Controller, on_target
from .servo_pixels import Point

CLICK_TICK = 10
POLICY_NAMES = ("unit", "analytic", "dense", "routed", "masked")


def least_squares(history: History) -> float:
    # The first displacement contains an exogenous disturbance.
    energy = projection = 0
    for x, y, dx, dy in history[1:]:
        energy += x * x + y * y
        projection += x * dx + y * dy
    return max(0.8, min(4 / 3, energy / projection)) if projection > 0 else 1.0


@dataclass(frozen=True)
class Router:
    expert: Expert

    def __call__(
        self, name: str, history: History, residual: Point
    ) -> tuple[Point, bool]:
        if name == "unit":
            return residual, False
        if name == "analytic":
            scale = least_squares(history)
            invoke = False
        elif name == "dense":
            scale = self.expert.scale(history)
            invoke = True
        elif name in ("routed", "masked"):
            # Under the known +/-25% gain envelope a unit command of
            # magnitude <=8 misses a fixed in-bounds aim by at most two
            # pixels/axis. A forecast can leave the screen. Always recheck.
            skip = max(abs(r) for r in residual) <= 8
            if name == "routed" and skip:
                return residual, False
            scale = self.expert.scale(history)
            if skip:
                return residual, True
            invoke = True
        else:
            raise ValueError("unknown routing policy")
        return (round(residual[0] * scale), round(residual[1] * scale)), invoke


def displacement(a: Point, b: Point) -> Point:
    return b[0] - a[0], b[1] - a[1]


class Recovery:
    """Extract three movement pairs from hotspot observations, never actuator state."""

    def __init__(self, start: Point):
        self.control = Controller(start, POLICIES["guard"])
        self.observed: dict[int, Point] = {}

    def observe(self, tick, image):
        self.control.observe(tick, image)
        if self.control.pointer is not None:
            # Frame 1 precedes move 1, frame 3 precedes move 2, and
            # frame 5 precedes move 3. Their capture times determine the index.
            self.observed[tick // 2] = self.control.pointer

    def request(self) -> tuple[History, Point] | None:
        ctrl = self.control
        if ctrl.source != 7 or ctrl.pointer is None or ctrl.target is None:
            return None
        aim = ctrl.aim(CLICK_TICK)
        if len(ctrl.commands) != 3 or len(self.observed) != 4 or aim is None:
            return None
        history = tuple(
            (*delta, *displacement(self.observed[i], self.observed[i + 1]))
            for i, (_, delta) in enumerate(ctrl.commands)
        )
        return history, displacement(ctrl.pointer, aim)


def confirm(frame8, frame9) -> bool:
    """Confirm against a fresh observation pair after the fourth move."""
    control = Controller((0, 0), POLICIES["guard"])
    control.observe(8, frame8)
    control.observe(9, frame9)
    return (
        len(control.history) == 2
        and control.pointer is not None
        and on_target(control.pointer, control.aim(CLICK_TICK))
    )
