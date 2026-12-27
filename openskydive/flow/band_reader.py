"""Incremental reading of synthetic RGB tiles and their enable markers.

The top row of a potential tile determines which band owns its result.
Only pixels from the preceding accepted image can justify reusing that band.
"""

import numpy as np

from . import source_scene as scene
from . import source_status_scene as status
from .source_memory import Hit

ROWS = 24
RADIUS = 9
SIZE = 2 * RADIUS + 1
ALL = tuple(range(scene.HEIGHT // ROWS))
CORE = tuple(slice(i * ROWS, (i + 1) * ROWS) for i in ALL)
# The corner test needs the preceding row. A 19-row tile starting in
# the last owned row extends 18 rows beyond it, including the marker.
HALO = tuple(
    slice(max(0, s.start - 1), min(scene.HEIGHT, s.stop + SIZE - 1)) for s in CORE
)


def _dense(rgb: np.ndarray) -> tuple[Hit, ...]:
    return status.enabled(rgb, scene.read(rgb, "fast"))


def _band(rgb: np.ndarray, index: int) -> tuple[Hit, ...]:
    """Run the fast detector for this band's starts, with full halo context."""
    core, halo = CORE[index], HALO[index]
    bright = rgb[halo, :, 0] > 220
    starts = bright.copy()
    starts[1:] &= ~bright[:-1]
    starts[:, 1:] &= ~bright[:, :-1]
    first = core.start - halo.start
    candidates = starts[first : first + ROWS]
    hits = []
    for row, col in zip(*np.nonzero(candidates), strict=True):
        x, y = int(col), first + int(row)
        box = bright[y : y + SIZE, x : x + SIZE]
        if box.shape != (SIZE, SIZE) or not (box[0].all() and box[:, 0].all()):
            continue
        patch = ~box[3:16, 3:16]
        for key in scene.TARGETS:
            if np.array_equal(patch, scene._template(key)):
                hits.append(Hit(key, x + RADIUS, halo.start + y + RADIUS))
    return status.enabled(rgb, hits)


class BandReader:
    """Read one image at a time without commands, timestamps or scene labels.

    dense runs the reference every time. frame reuses a byte-identical image.
    halo validates every row on which each band depends. core deliberately
    underchecks the same cache as a negative control and can return stale hits.
    """

    def __init__(self, mode: str) -> None:
        if type(mode) is not str or mode not in ("dense", "frame", "halo", "core"):
            raise ValueError("unknown reader mode")
        self._mode = mode
        self._previous: np.ndarray | None = None
        self._hits: tuple[Hit, ...] = ()
        self._bands: tuple[tuple[Hit, ...], ...] = ()
        self.updated: tuple[int, ...] = ()

    def _dirty(self, rgb: np.ndarray) -> tuple[int, ...]:
        if self._previous is None:
            return ALL
        if self._mode == "frame":
            return () if np.array_equal(rgb, self._previous) else ALL
        sections = HALO if self._mode == "halo" else CORE
        return tuple(
            i
            for i, rows in enumerate(sections)
            if not np.array_equal(rgb[rows], self._previous[rows])
        )

    def read(self, rgb: np.ndarray) -> tuple[Hit, ...]:
        """Return enabled hits in raster order, retaining duplicates."""
        if (
            not isinstance(rgb, np.ndarray)
            or rgb.shape != (scene.HEIGHT, scene.WIDTH, 3)
            or rgb.dtype != np.uint8
        ):
            raise ValueError("expected 240 × 144 RGB bytes")
        if self._mode == "dense":
            hits = _dense(rgb)
            self.updated = ALL
            return hits

        # Snapshot the logical pixel order even for a strided or reused buffer.
        image = np.array(rgb, copy=True, order="C", subok=False)
        dirty = self._dirty(image)
        if dirty == ALL:
            hits = _dense(image)
            if self._mode in ("halo", "core"):
                groups: list[list[Hit]] = [[] for _ in ALL]
                for hit in hits:
                    groups[(hit.y - RADIUS) // ROWS].append(hit)
                self._bands = tuple(tuple(group) for group in groups)
            self._hits = hits
        elif dirty:
            # Stage updates locally so a failed scan cannot mix two images.
            refreshed = list(self._bands)
            for i in dirty:
                refreshed[i] = _band(image, i)
            hits = tuple(hit for group in refreshed for hit in group)
            self._bands = tuple(refreshed)
            self._hits = hits
        self._previous = image
        self.updated = dirty
        return self._hits
