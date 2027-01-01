"""Small RGB editor for delayed annotated references. Only Frame is actor-visible."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

SIZE = (384, 224)
SIDE = 32
MISSING = None
CIRCLE, SQUARE = 0, 1
CASES = ("stay", "move", "swap", "remove", "replace", "alias")
SIZES = {"train": 192, "calibration": 48, "dev": 32, "formal": 96}
_NONCES = {"train": 3104421, "calibration": 3104427, "dev": 3104437}
START = (19, 194)
Point = tuple[int, int]
Box = tuple[int, int, int, int]


@dataclass(frozen=True, slots=True)
class Frame:
    before: np.ndarray    # H,W,3 uint8 clean
    overlay: np.ndarray   # H,W,4 uint8 straight alpha
    proposals: np.ndarray # 2,4 int16 [x0,y0,x1,y1) in past order
    now: np.ndarray       # H,W,3 uint8 clean


@dataclass(frozen=True, slots=True)
class Scene:
    """Evaluator only. A visually non-unique goal has no authorized hit region."""
    frame: Frame
    current_boxes: tuple[Box, ...]
    _goals: tuple[Point | None, Point | None]
    _flip: bool
    start: Point = START

    def target(self, shape, by_order=False):
        if shape not in (0, 1):
            raise ValueError("Only circle or square is defined")
        return self._goals[int(shape) ^ int(self._flip and not by_order)]

    def hit(self, x, y, by_order=False):
        for shape in (0, 1):
            goal = self.target(shape, by_order)
            if goal is not None and _inside(_box(goal), x, y):
                return shape
        return None

    def hit_any(self, x, y):
        return any(_inside(box, x, y) for box in self.current_boxes)


def _inside(box, x, y):
    x0, y0, x1, y1 = box
    return x0 <= x < x1 and y0 <= y < y1


def _box(point):
    x, y = point
    return (x-16, y-16, x+16, y+16)


def composite(before, overlay):
    """Straight-alpha composition in byte space for display or flat-layer tests."""
    rgb = np.asarray(before, np.uint16)
    ink = np.asarray(overlay, np.uint16)
    alpha = ink[..., 3:]
    return ((rgb*(255-alpha) + ink[..., :3]*alpha + 127)//255).astype(np.uint8)


@lru_cache(maxsize=6)
def _font(size):
    return ImageFont.load_default(size=size)


@lru_cache(maxsize=4)
def _background(theme):
    image = Image.new("RGB", SIZE, ((240, 243, 248), (245, 242, 237), (234, 243, 240))[theme])
    d = ImageDraw.Draw(image)
    d.rectangle((0, 0, 383, 32), "#202a3b")
    d.rounded_rectangle((10, 9, 25, 23), radius=4, fill="#a6f3d0")
    d.polygon([(13, 20), (18, 12), (23, 20)], "#294643")
    d.text((36, 9), "Studio", font=_font(13), fill="#ffffff")
    d.text((87, 10), "/    Abstract studies", font=_font(11), fill="#b7c2d1")
    d.rounded_rectangle((314, 7, 372, 25), radius=8, fill="#374356")
    d.ellipse((322, 14, 326, 18), fill="#a6f3d0")
    d.text((332, 10), "Draft", font=_font(10), fill="white")
    d.rectangle((0, 33, 37, 223), "#ffffff")
    d.rounded_rectangle((6, 43, 31, 68), radius=7, fill="#dcebe7")
    for x in (13, 20):
        for y in (50, 57):
            d.rounded_rectangle((x, y, x+4, y+4), 1, fill="#385e57")
    d.ellipse((12, 82, 22, 92), outline="#747e91", width=2)
    d.line((21, 91, 25, 95), "#747e91", 2)
    for y in (111, 116, 121):
        d.line((12, y, 24, y), "#747e91", 2)
    d.rounded_rectangle((5, 180, 32, 207), radius=8, fill="#214841")
    d.line((13, 194, 25, 194), fill="#d9fff1", width=2)
    d.line((19, 188, 19, 200), fill="#d9fff1", width=2)
    d.text((49, 205), "Collection", font=_font(10), fill="#606e7c")
    d.text((315, 205), "Grid view", font=_font(10), fill="#606e7c")
    return image


def _render(theme, centers, content):
    image = _background(theme).copy()
    d = ImageDraw.Draw(image)
    for (x, y), patch in zip(centers, content, strict=True):
        if patch is None:
            continue
        d.rounded_rectangle((x-38, y-23, x+38, y+36), 9, "#d7dee4")
        d.rounded_rectangle((x-38, y-25, x+38, y+34), 9, "#ffffff")
        image.paste(Image.fromarray(patch), (x-16, y-16))
        d.text((x, y+24), "Study", fill="#4a5362", font=_font(10), anchor="mm")
    return np.asarray(image)


def _overlay(proposals, flip, color):
    # Supersample both marker types. Color is shared, so only geometry binds roles.
    k = 3
    image = Image.new("RGBA", tuple(s*k for s in SIZE), (0, 0, 0, 0))
    d = ImageDraw.Draw(image)
    for j, (x0, y0, x1, y1) in enumerate(proposals.tolist()):
        center = ((x0+x1)//2, (y0+y1)//2)
        x, y = center
        shape = d.rectangle if j ^ flip else d.ellipse
        shape(((x-21)*k, (y-21)*k, (x+21)*k, (y+21)*k),
              fill=(*color, 42), outline=(*color, 216), width=3*k)
    return np.asarray(image.resize(SIZE, Image.Resampling.LANCZOS))


def _rng(key, index, purpose):
    return np.random.default_rng(np.random.SeedSequence([key, int(index), purpose]))


def _illustrations(key, index):
    """Independent abstract thumbnails with deliberately shared palette and name."""
    rng = _rng(key, index, 11)
    palette = int(rng.integers(4))
    colors = (
        ("#ecd8c3", "#224e51", "#5c9991", "#f07556", "#fff1b7"),
        ("#e5deed", "#39325b", "#8174b1", "#ff8b75", "#ffe4c1"),
        ("#f8e2c3", "#6b4545", "#d07858", "#345043", "#f8f0da"),
        ("#d4e2e5", "#1b3f69", "#5e98b3", "#f6b05a", "#fff4d9"),
    )[palette]
    output = []
    for _ in range(7):
        image = Image.new("RGB", (96, 96), colors[0])
        d = ImageDraw.Draw(image)
        for j in range(4):
            x, y = map(int, rng.integers(10, 87, 2))
            r = int(rng.integers(13, 39))
            color = colors[1+j]
            if rng.integers(3) == 0:
                d.polygon([(x-r, y+r), (x, y-r), (x+r, y+r)], color)
            else:
                d.ellipse((x-r, y-r, x+r, y+r), color)
        for _ in range(2):
            x, y = map(int, rng.integers(10, 87, 2))
            direction = int(rng.choice([-1, 1]))
            d.line((x-19, y+direction*19, x+19, y-direction*19),
                   fill=colors[int(rng.integers(1, 5))], width=4)
        output.append(np.asarray(image.resize((SIDE, SIDE), Image.Resampling.LANCZOS)))
    return np.stack(output)


def _redraw(patches, key, index):
    """Small changes to thumbnail scale, framing, exposure and color rendering."""
    rng = _rng(key, index, 12)
    result = []
    for patch in patches:
        crop = rng.integers(0, 4, 4)
        image = ImageOps.crop(Image.fromarray(patch), tuple(int(v) for v in crop))
        image = image.resize((SIDE, SIDE), Image.Resampling.BICUBIC)
        gain = rng.uniform(.82, 1.16, size=3)
        bias = rng.uniform(-13, 13, size=3)
        result.append(np.clip(np.asarray(image)*gain + bias, 0, 255).astype(np.uint8))
    return np.stack(result)


def _key(i, split, nonce):
    if (split not in SIZES or not isinstance(i, (int, np.integer)) or not 0 <= i < SIZES[split]):
        raise ValueError("Invalid editor split or index")
    if split == "formal":
        if not isinstance(nonce, (int, np.integer)) or int(nonce) <= 0 or nonce in _NONCES.values():
            raise ValueError("A fresh positive judge nonce is required")
        return int(nonce)
    if nonce is not None:
        raise ValueError("A nonce is only defined for the sealed deck")
    return _NONCES[split]


def make_scene(i, split="train", case="move", flip=False, *, nonce=None, patches=None):
    """Produce a counterfactual. Case changes only the post-question display.

    Flip changes only the marker assignment. If supplied, patches are independent
    uint8 RGB thumbnails [7,32,32,3]. Never expose a Scene instance to a policy.
    """
    key = _key(i, split, nonce)
    if case not in CASES or flip not in (False, True):
        raise ValueError("Unknown intervention")
    if patches is None:
        patches = _illustrations(key, i)
    if not isinstance(patches, np.ndarray) or patches.dtype != np.uint8 or patches.shape != (7, 32, 32, 3):
        raise ValueError("Expected RGB uint8 patches [7,32,32,3]")
    current = _redraw(patches, key, i)
    rng = _rng(key, i, 13)
    theme = int(rng.integers(3))
    n = int(rng.integers(4, 7))
    centers = [(x+int(rng.integers(-11, 12)), y+int(rng.integers(-5, 6)))
               for y in (68, 157) for x in (97, 210, 325)]
    rng.shuffle(centers)
    centers = centers[:n]
    affected = int(rng.integers(2))
    color = ((249, 98, 61), (52, 96, 228), (154, 53, 209))[int(rng.integers(3))]
    proposals = np.array([_box(c) for c in centers[:2]], np.int16)
    before = _render(theme, centers, patches[:n])
    overlay = _overlay(proposals, int(flip), color)
    slots = list(range(n))
    if case == "swap":
        slots[0], slots[1] = slots[1], slots[0]
    elif case == "move":
        slots[:4] = [2, 3, 0, 1]
    elif case == "remove":
        slots[affected] = None
    elif case == "replace":
        slots[affected] = 6
    elif case == "alias":
        slots[2] = affected
    content = [None if j is None else current[j] for j in slots]
    now = _render(theme, centers, content)
    goals = []
    for j in (0, 1):
        occurrences = sum(np.array_equal(v, current[j]) for v in content if v is not None)
        ambiguous_before = sum(np.array_equal(p, patches[j]) for p in patches[:n]) > 1
        goals.append(centers[slots.index(j)] if j in slots and occurrences == 1 and not ambiguous_before else None)
    # Sorting prevents proposal order from leaking through the evaluator's box list.
    boxes = tuple(sorted(_box(p) for p, j in zip(centers, slots, strict=True) if j is not None))
    for value in (before, overlay, proposals, now):
        value.flags.writeable = False
    return Scene(Frame(before, overlay, proposals, now), boxes, tuple(goals), bool(flip))
