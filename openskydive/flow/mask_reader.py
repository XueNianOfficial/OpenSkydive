"""Incremental fast tile recognition using exact image and marker comparisons."""

import numpy as np

from . import source_scene as scene
from . import source_status_scene as status
from .source_memory import Hit

_SHAPE = (scene.HEIGHT, scene.WIDTH, 3)
_MODES = ("bytes", "shape", "stripe", "approved")


def _stripes(image: np.ndarray, candidates: tuple[Hit, ...]) -> tuple[bytes, ...]:
    """Store all 22 RGB pixels for each candidate, in detector order."""
    return tuple(
        image[h.y + 7 : h.y + 9, h.x - 5 : h.x + 6].tobytes() for h in candidates
    )


class MaskReader:
    """Use only the current image and a single preceding accepted snapshot.

    bytes runs the reference on every changed image. shape caches all fast
    detections while the red-channel threshold map stays identical. stripe
    also reuses the filtered output if every candidate's marker is unchanged.
    approved is an unsafe control that forgets disabled candidates.
    """

    def __init__(self, mode: str) -> None:
        if type(mode) is not str or mode not in _MODES:
            raise ValueError("unknown reader mode")
        self._mode = mode
        self._raw: bytes | None = None
        self._mask: bytes | None = None
        self._candidates: tuple[Hit, ...] = ()
        self._markers: tuple[bytes, ...] | None = None
        self._hits: tuple[Hit, ...] = ()
        self.action: str | None = None

    def read(self, rgb: np.ndarray) -> tuple[Hit, ...]:
        """Read enabled hits, preserving raster order and duplicates."""
        if (
            not isinstance(rgb, np.ndarray)
            or rgb.shape != _SHAPE
            or rgb.dtype != np.uint8
        ):
            raise ValueError("expected 240 × 144 RGB bytes")

        # The immutable C-order snapshot also isolates strided and reused buffers.
        raw = rgb.tobytes()
        if raw == self._raw:
            self.action = "same"
            return self._hits
        image = np.frombuffer(raw, dtype=np.uint8).reshape(_SHAPE)

        # Every test in the fast detector depends only on this exact bit map.
        mask = None if self._mode == "bytes" else (image[:, :, 0] > 220).tobytes()
        full = self._mode == "bytes" or mask != self._mask
        candidates = scene.read(image, "fast") if full else self._candidates
        markers = None
        if self._mode in ("stripe", "approved"):
            markers = _stripes(image, candidates)
        if not full and markers is not None and markers == self._markers:
            hits = self._hits
            action = "reuse"
        else:
            hits = status.enabled(image, candidates)
            action = "full" if full else "markers"
            if self._mode == "approved" and hits != candidates:
                # Intentionally lose the ability to detect a re-enabled tile.
                candidates = hits
                markers = _stripes(image, candidates)

        # Publish state together only after all reads of this image succeeded.
        self._raw, self._mask = raw, mask
        self._candidates, self._markers = candidates, markers
        self._hits, self.action = hits, action
        return hits
