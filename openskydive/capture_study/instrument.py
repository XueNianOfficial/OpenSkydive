"""Split one serial Relay screenshot without moving either Frame timestamp.

The acquirer has only a CDP session. It knows nothing about stimulus, page
state, decisions, or the experiment clock. Keep the bytes until capture ends
so that hashing and the independent stock decoder never run in the hot path.
"""

import asyncio
import base64
from dataclasses import dataclass
from hashlib import sha256
from time import perf_counter as now

import cv2
import numpy as np

from ..paired.evidence import require
from ..relay import HEIGHT, WIDTH
from ..studio.capture import decode

METHOD = "Page.captureScreenshot"
OPTIONS = {"format": "jpeg", "quality": 92, "optimizeForSpeed": True}
CLOCKS = ("send", "received", "worker", "unpacked", "decoded", "converted", "resumed")


@dataclass(frozen=True, slots=True)
class Span:
    times: tuple
    jpeg: bytes


def unpack(encoded):
    worker = now()
    jpeg = base64.b64decode(encoded)
    raw = np.frombuffer(jpeg, dtype=np.uint8)
    unpacked = now()
    bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    decoded = now()
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return rgb, jpeg, worker, unpacked, decoded, now()


class TimedGrab:
    """Same request, thread handoff, JPEG decode and RGB conversion as browser_feed."""

    def __init__(self, cdp, capacity):
        require(type(capacity) is int and capacity > 0, "invalid capture bound")
        self.cdp = cdp
        self.capacity = capacity
        self.spans = []

    async def __call__(self):
        require(len(self.spans) < self.capacity, "capture bound reached")
        send = now()
        data = await self.cdp.send(METHOD, OPTIONS.copy())
        received = now()
        rgb, jpeg, *times = await asyncio.to_thread(unpack, data["data"])
        resumed = now()
        self.spans.append(Span((send, received, *times, resumed), jpeg))
        return rgb

    def evidence(self, journal, folder):
        """Bind each request to its immutable RGB and verify distinct payloads."""
        require(len(self.spans) == len(journal.frames), "missing capture timing")
        images = folder / "jpeg"
        images.mkdir(exist_ok=True)
        seen = {}
        rows = []
        for f, span in zip(journal.frames, self.spans, strict=True):
            require(
                f.seq == len(rows) + 1
                and not f.rgb.flags.writeable
                and f.rgb.dtype == np.uint8
                and f.rgb.shape == (HEIGHT, WIDTH, 3)
                and f.start <= span.times[0] <= span.times[-1] <= f.end
                and span.times == tuple(sorted(span.times)),
                "capture clock or RGB mismatch",
            )
            jpeg = sha256(span.jpeg).hexdigest()
            if jpeg not in seen:
                path = images / (jpeg + ".jpg")
                if not path.exists():
                    with path.open("xb") as stream:
                        stream.write(span.jpeg)
                require(path.read_bytes() == span.jpeg, "different JPEG evidence")
                seen[jpeg] = sha256(decode(base64.b64encode(span.jpeg))).hexdigest()
            require(sha256(f.rgb).hexdigest() == seen[jpeg], "stock decoder mismatch")
            rows.append(
                {
                    "seq": f.seq,
                    "jpeg": jpeg,
                    "bytes": len(span.jpeg),
                    **dict(zip(CLOCKS, map(journal.at, span.times), strict=True)),
                }
            )
        return rows
