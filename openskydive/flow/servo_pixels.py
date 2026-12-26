"""Synthetic pointer feedback with a known palette and a fixed arrow template.

These readers isolate feedback and occlusion. They do not recognize real UI
controls. Channel four carries a binary hotspot in one arm only, never alpha.
"""

import numpy as np

Point = tuple[int, int]
WIDTH, HEIGHT, RADIUS = 96, 64, 2
_LOCAL = 8
_TARGET = (38, 210, 169)
_INK = (255, 255, 255)
_ARROW = np.array(
    [
        [c == "#" for c in row]
        for row in (
            "#......",
            "##.....",
            "###....",
            "####...",
            "#####..",
            "######.",
            "#######",
            "##..##.",
            "#....##",
        )
    ]
)


def _arrow_at(x: int, y: int) -> np.ndarray:
    return _ARROW[: HEIGHT - y, : WIDTH - x]


def render(target: Point | None, pointer: Point, mode: str) -> np.ndarray:
    """Return a fresh H×W×4 uint8 observation. All points are (x, y)."""
    x, y = pointer
    if not (0 <= x < WIDTH and 0 <= y < HEIGHT):
        raise ValueError("hotspot outside frame")
    frame = np.zeros((HEIGHT, WIDTH, 4), dtype=np.uint8)
    rgb = frame[:, :, :3]
    rgb[:] = (22, 30, 48)
    rgb[11:16, 12:17] = (38, 153, 210)
    rgb[42:47, 78:83] = (238, 182, 70)
    if target is not None:
        tx, ty = target
        if 0 <= tx < WIDTH and 0 <= ty < HEIGHT:
            rgb[
                max(0, ty - RADIUS) : ty + RADIUS + 1,
                max(0, tx - RADIUS) : tx + RADIUS + 1,
            ] = _TARGET
    if mode == "hotspot":
        frame[y, x, 3] = 255
    elif mode == "overlay":
        mask = _arrow_at(x, y)
        rgb[y : y + mask.shape[0], x : x + mask.shape[1]][mask] = _INK
    elif mode != "hidden":
        raise ValueError(f"unknown pointer mode: {mode}")
    return frame


def _match(rgb: np.ndarray, color: tuple[int, int, int]) -> np.ndarray:
    r, g, b = color
    return (rgb[..., 0] == r) & (rgb[..., 1] == g) & (rgb[..., 2] == b)


def read_pointer(frame: np.ndarray, mode: str) -> Point | None:
    """Localize one hotspot or one arrow, allowing bottom and right clipping."""
    if mode == "hidden":
        return None
    if mode == "hotspot":
        ys, xs = np.nonzero(frame[..., 3] == 255)
        return (int(xs[0]), int(ys[0])) if xs.size == 1 else None
    if mode != "overlay":
        raise ValueError(f"unknown pointer mode: {mode}")
    ink = _match(frame, _INK)
    ys, xs = np.nonzero(ink)
    if not xs.size:
        return None
    x, y = int(xs[0]), int(ys[0])
    expected = _arrow_at(x, y)
    if xs.size == expected.sum() and np.array_equal(
        ink[y : y + expected.shape[0], x : x + expected.shape[1]], expected
    ):
        return x, y
    return None


def read_target(frame: np.ndarray, center: Point | None = None) -> Point | None:
    """Scan the screen or a 17×17 crop. Require both full color extents.

    A partially obscured square remains identifiable if each of its four
    edges has at least one visible pixel. A missing edge forces abstention.
    """
    x0, y0 = 0, 0
    if center is not None:
        x, y = center
        if not (0 <= x < WIDTH and 0 <= y < HEIGHT):
            return None
        x0, y0 = max(0, x - _LOCAL), max(0, y - _LOCAL)
        frame = frame[y0 : y + _LOCAL + 1, x0 : x + _LOCAL + 1]
    ys, xs = np.nonzero(_match(frame, _TARGET))
    if not xs.size:
        return None
    if xs.max() - xs.min() != 2 * RADIUS or ys.max() - ys.min() != 2 * RADIUS:
        return None
    return x0 + int(xs.min()) + RADIUS, y0 + int(ys.min()) + RADIUS
