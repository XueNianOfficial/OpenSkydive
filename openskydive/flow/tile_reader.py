"""Exact incremental reads for Flow's 240 × 144 synthetic RGB tile detector.

One reader per stream. Pass the current RGB frame on every observation.
These routines only locate visible, enabled glyphs. The caller owns frame
age, request versions, target ambiguity and all dispatch decisions.
"""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from PIL import Image

from ..atlas.screens import glyph

HEIGHT, WIDTH = 144, 240
SHAPE = (HEIGHT, WIDTH, 3)
SIZE = 19
ROWS = 24
BANDS = tuple(range(HEIGHT // ROWS))
# A start at y tests its predecessor and its 19-row tile, including the
# status strip. Band ownership belongs to the start, not the center.
HALOS = tuple(
    slice(max(0, i * ROWS - 1), min(HEIGHT, (i + 1) * ROWS + SIZE - 1)) for i in BANDS
)


@dataclass(frozen=True, slots=True)
class Hit:
    target: str
    x: int
    y: int


@lru_cache(maxsize=1)
def _templates():
    return tuple(
        (
            name,
            np.asarray(glyph(name, False).resize((13, 13), Image.Resampling.NEAREST))
            >= 128,
        )
        for name in "ABCD"
    )


def _validate(rgb):
    if not isinstance(rgb, np.ndarray) or rgb.shape != SHAPE or rgb.dtype != np.uint8:
        raise ValueError("expected 240 × 144 RGB bytes")


def _locate(bright, *, offset=0, first=0, rows=HEIGHT):
    """Find all occurrences in row order, including temporarily disabled tiles."""
    corners = bright.copy()
    corners[1:] &= ~bright[:-1]
    corners[:, 1:] &= ~bright[:, :-1]
    owners = corners[first : first + rows]
    found = []
    for row, col in zip(*np.nonzero(owners), strict=True):
        x, y = int(col), first + int(row)
        box = bright[y : y + SIZE, x : x + SIZE]
        if box.shape != (SIZE, SIZE) or not (box[0].all() and box[:, 0].all()):
            continue
        ink = ~box[3:16, 3:16]
        for name, shape in _templates():
            if np.array_equal(ink, shape):
                found.append(Hit(name, x + 9, offset + y + 9))
    return tuple(found)


def _strips(image, hits):
    return tuple(image[h.y + 7 : h.y + 9, h.x - 5 : h.x + 6] for h in hits)


def _enabled(hits, strips):
    result = []
    for hit, strip in zip(hits, strips, strict=True):
        # Widen before subtraction so red status strips cannot wrap to green.
        green = strip[..., 1].astype(np.int16)
        if np.all((green > 128) & (green - strip[..., 0] >= 32)):
            result.append(hit)
    return tuple(result)


def read_full(rgb: np.ndarray) -> tuple[Hit, ...]:
    """Stateless reference for this closed detector."""
    _validate(rgb)
    candidates = _locate(rgb[:, :, 0] > 220)
    return _enabled(candidates, _strips(rgb, candidates))


class BandReader:
    """Rescan only row groups whose complete pixel dependencies changed."""

    def __init__(self):
        self._previous = None
        self._groups = ((),) * len(BANDS)
        self.updated = ()

    def read(self, rgb: np.ndarray) -> tuple[Hit, ...]:
        _validate(rgb)
        image = np.array(rgb, copy=True, order="C", subok=False)
        dirty = (
            BANDS
            if self._previous is None
            else tuple(
                i
                for i, rows in enumerate(HALOS)
                if not np.array_equal(image[rows], self._previous[rows])
            )
        )
        groups = list(self._groups)
        if dirty == BANDS:
            groups = [[] for _ in BANDS]
            for hit in read_full(image):
                groups[(hit.y - 9) // ROWS].append(hit)
            groups = [tuple(group) for group in groups]
        elif dirty:
            for i in dirty:
                halo = HALOS[i]
                hits = _locate(
                    image[halo, :, 0] > 220,
                    offset=halo.start,
                    first=i * ROWS - halo.start,
                    rows=ROWS,
                )
                groups[i] = _enabled(hits, _strips(image, hits))
        result = tuple(hit for group in groups for hit in group)
        # A failed patch read must leave the preceding complete snapshot intact.
        self._previous, self._groups, self.updated = image, tuple(groups), dirty
        return result


class StripeReader:
    """Reuse geometry only when its exact predicate is unchanged.

    Keep every candidate and compare the ordered RGB marker bytes.
    A disabled candidate may become eligible with no change in shape.
    """

    def __init__(self):
        self._raw = self._mask = self._markers = None
        self._candidates = self._hits = ()
        self.action = None

    def read(self, rgb: np.ndarray) -> tuple[Hit, ...]:
        _validate(rgb)
        raw = rgb.tobytes()
        if raw == self._raw:
            self.action = "same"
            return self._hits
        image = np.frombuffer(raw, dtype=np.uint8).reshape(SHAPE)
        bright = image[:, :, 0] > 220
        mask = bright.tobytes()
        changed = mask != self._mask
        candidates = _locate(bright) if changed else self._candidates
        strips = _strips(image, candidates)
        markers = tuple(s.tobytes() for s in strips)
        if not changed and markers == self._markers:
            hits, action = self._hits, "reuse"
        else:
            hits = _enabled(candidates, strips)
            action = "full" if changed else "markers"
        self._raw, self._mask, self._markers = raw, mask, markers
        self._candidates, self._hits, self.action = candidates, hits, action
        return hits
