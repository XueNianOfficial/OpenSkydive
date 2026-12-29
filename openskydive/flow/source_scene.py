"""Font-free, paired RGB scenes for the source-memory study.

The renderer and scorer know the intervention. The two readers see only pixels.
One synthetic capture can produce two callbacks and a replay of the fast read.
"""

import json
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from random import Random

import numpy as np
from PIL import Image

from ..atlas.screens import glyph
from .source_memory import TARGETS, Frame, Hit

BANK = Path(__file__).resolve().parents[2] / "research/flow/reader_bank.json"
BANK_SHA = "bbc77810bb7bdc40585eb78352ee8f0e09895606add2b5adb8068d559a563e58"
WIDTH, HEIGHT = 240, 144
CONTROL = "twin"
SCENES = (
    "steady",
    "moved",
    "covered",
    "disabled",
    "duplicate",
    "late",
    "absent",
    CONTROL,
)
LINKS = ("normal", "stress")
SPARE = (120, 76)
Point = tuple[int, int]
Tile = tuple[str, Point, bool]


@dataclass(frozen=True)
class Layout:
    split: str
    index: int
    seed: int
    centers: tuple[Point, ...]


@dataclass(frozen=True)
class Command:
    at: int
    op: str
    target: str | None


@dataclass(frozen=True)
class Clock:
    commands: tuple[Command, ...]
    end: int
    # Targets restored at the two pops, independently of the policy stack.
    restored: tuple[str, str]
    # Capture start, fast delay, optional slow delay.
    captures: tuple[tuple[int, int, int | None], ...]


@dataclass(frozen=True)
class Callback:
    at: int
    frame: Frame
    replay: bool = False


def layouts(bank: Path = BANK) -> list[Layout]:
    """Project the historical all-on cells. Sample disjoint new coordinates."""
    raw = bank.read_bytes()
    if sha256(raw).hexdigest() != BANK_SHA:
        raise ValueError("Reader bank changed")
    data = json.loads(raw)
    old = []
    new = []
    for i, (seed, cells) in enumerate(
        zip(data["seeds"], data["banks"]["opaque"]["cells"], strict=True)
    ):
        xy = tuple((8 * (k % 30) + 4, 8 * (k // 30) + 4) for k in cells[15])
        old.append(Layout("old", i, seed, xy))
        fresh = 130000000 + i
        rng = Random(fresh)
        points = [
            (x + rng.randint(-4, 4), y + rng.randint(-4, 4))
            for x in (152, 184, 216)
            for y in (32, 72, 112)
        ]
        new.append(Layout("new", i, fresh, tuple(rng.sample(points, 4))))
    if len(old) != 32 or len({a.centers for a in old + new}) != 64:
        raise ValueError("expected two distinct sets of 32 layouts")
    return old + new


def clock(index: int) -> Clock:
    """Draw the command and capture clocks once per old/new layout pair."""
    rng = Random(731900 + index)
    a, b, c, d = rng.sample(TARGETS, 4)
    now = 0
    commands = []
    for op, target in (
        ("bind", a),
        ("push", b),
        ("revise", c),
        ("push", d),
        ("pop", None),
        ("pop", None),
    ):
        commands.append(Command(now, op, target))
        now += rng.randint(80, 144)
    start = rng.randrange(8)
    offset = rng.randrange(3)
    captures = []
    while start < now:
        fast = rng.randint(3, 7)
        slow = rng.randint(15, 27) if len(captures) % 3 == offset else None
        captures.append((start, fast, slow))
        start += rng.choice((8, 12, 16))
    return Clock(tuple(commands), now, (c, a), tuple(captures))


def state(
    layout: Layout, timing: Clock, scene: str, at: int
) -> tuple[tuple[Tile, ...], dict]:
    """Return visible tiles and, separately, the set of actionable positions."""
    if scene not in SCENES or not 0 <= at < timing.end:
        raise ValueError("invalid scene or time")
    centers = dict(zip(TARGETS, layout.centers, strict=True))
    tiles = [(key, xy, True) for key, xy in centers.items()]
    if at < timing.commands[4].at:
        return tuple(tiles), centers

    slot = int(at >= timing.commands[5].at)
    key = timing.restored[slot]
    elapsed = at - timing.commands[4 + slot].at
    pos = TARGETS.index(key)
    if scene == "moved" or (scene == "late" and elapsed >= 16):
        centers[key] = SPARE
        tiles[pos] = (key, SPARE, True)
    elif scene == "absent" or (scene == "covered" and elapsed < 32):
        del centers[key]
        tiles.pop(pos)
    elif scene in ("disabled", CONTROL) and elapsed < 40:
        if scene == "disabled":
            tiles[pos] = (key, centers[key], False)
        del centers[key]
    elif scene == "duplicate" and elapsed < 40:
        tiles.append((key, SPARE, True))
    return tuple(tiles), centers


@lru_cache(maxsize=4)
def _template(target: str) -> np.ndarray:
    shape = glyph(target, False).resize((13, 13), Image.Resampling.NEAREST)
    return np.asarray(shape) >= 128


def render(tiles: tuple[Tile, ...]) -> np.ndarray:
    rgb = np.empty((HEIGHT, WIDTH, 3), dtype=np.uint8)
    rgb[:] = (53, 69, 89)
    for key, (x, y), enabled in tiles:
        tile = rgb[y - 9 : y + 10, x - 9 : x + 10]
        if tile.shape != (19, 19, 3) or np.any(tile[:, :, 0] != 53):
            raise ValueError("invalid or overlapping tile")
        tile[:] = (240, 244, 248)
        tile[3:16, 3:16][_template(key)] = (17, 31, 53)
        tile[16:18, 4:15] = (29, 174, 88) if enabled else (184, 38, 43)
    return rgb


def read(rgb: np.ndarray, channel: str) -> tuple[Hit, ...]:
    """Closed vocabulary detector. No tile coordinates or goal are supplied."""
    if (
        channel not in ("fast", "slow")
        or rgb.shape != (HEIGHT, WIDTH, 3)
        or rgb.dtype != np.uint8
    ):
        raise ValueError("expected fast/slow RGB input")
    bright = rgb[:, :, 0] > 220
    # Detect the top left corner of each bright tile. A complete top and
    # left edge distinguish it from internal glyph and status boundaries.
    starts = bright.copy()
    starts[1:] &= ~bright[:-1]
    starts[:, 1:] &= ~bright[:, :-1]
    found = []
    for row, col in zip(*np.nonzero(starts), strict=True):
        x, y = int(col), int(row)
        box = bright[y : y + 19, x : x + 19]
        if box.shape != (19, 19) or not (box[0].all() and box[:, 0].all()):
            continue
        if channel == "slow" and not np.all(
            rgb[y + 16 : y + 18, x + 4 : x + 15, 1] > 128
        ):
            continue
        patch = ~box[3:16, 3:16]
        for key in TARGETS:
            if np.array_equal(patch, _template(key)):
                found.append(Hit(key, x + 9, y + 9))
    return tuple(found)


def stream(layout: Layout, timing: Clock, scene: str, link: str):
    """Construct a read-only callback stream. Cache only identical rendered tiles."""
    if link not in LINKS:
        raise ValueError("invalid transport")
    lost = set()
    if link == "stress":
        for cmd in timing.commands[4:]:
            sources = [i for i, (t, _, _) in enumerate(timing.captures) if t >= cmd.at]
            lost.update(sources[:3])
    cache = {}
    rows = []
    digest = sha256()
    for i, (start, fast, slow) in enumerate(timing.captures):
        if i in lost:
            continue
        tiles, _ = state(layout, timing, scene, start)
        if tiles not in cache:
            rgb = render(tiles)
            cache[tiles] = (sha256(rgb).digest(), read(rgb, "fast"), read(rgb, "slow"))
        fingerprint, quick, full = cache[tiles]
        digest.update(i.to_bytes(4, "big") + fingerprint)
        frame = Frame(i, start, "fast", quick)
        now = start + fast
        if link == "stress" and (i + 1) % 5 == 0:
            now += 31
        rows.append(Callback(now, frame))
        if slow is not None:
            rows.append(Callback(start + slow, Frame(i, start, "slow", full)))
        if link == "stress" and (i + 1) % 7 == 0:
            rows.append(Callback(now + 41, frame, True))
    rows.sort(key=lambda e: (e.at, e.frame.source, e.frame.channel, e.replay))
    return tuple(e for e in rows if e.at < timing.end), digest.hexdigest(), sorted(lost)
