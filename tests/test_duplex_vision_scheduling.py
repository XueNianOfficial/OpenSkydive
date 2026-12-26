"""CPU-only Stage 15 producer tests; no desktop/capture or trained weights needed."""

import asyncio
import threading
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from openskydive.duplex.streams import DuplexEyes
from openskydive.studio.capture import Frame
from tools.duplex_vision_ablation import probe_freshness, schedule


def test_roi_stale_when_target_moves_without_old_crop_change():
    roi = schedule("tracked_roi")
    guarded = schedule("tracked_roi_watchdog")
    assert roi["unseen_marker_changes"] > 0
    assert guarded["unseen_marker_changes"] == 0
    assert guarded["fake_encoder_calls"] < schedule("naive")["fake_encoder_calls"]


def test_latest_only_coalesces_frames_arriving_while_encoder_busy():
    class Feed:
        def __init__(self):
            self.latest = None
            self.new, self.closed = asyncio.Event(), False

        def push(self, seq):
            image = np.full((8, 8, 3), seq, dtype=np.uint8)
            self.latest = Frame(seq, perf_counter(), perf_counter(), image)
            self.new.set()

        async def get(self, seq):
            while not self.closed:
                if self.latest is not None and self.latest.seq > seq:
                    return self.latest
                self.new.clear()
                await self.new.wait()
            raise EOFError

    async def trial():
        feed = Feed()
        entered, release = threading.Event(), threading.Event()
        seen = []

        def see(image):
            seq = int(image[0, 0, 0])
            seen.append(seq)
            if seq == 1:
                entered.set()
                if not release.wait(2):
                    raise TimeoutError("fake encoder not released")
            return seq

        eyes = DuplexEyes(feed, SimpleNamespace(see=see))
        async with asyncio.timeout(3):
            async with eyes:
                try:
                    feed.push(1)
                    while not entered.is_set():
                        await asyncio.sleep(0)
                    for i in range(2, 65):
                        feed.push(i)
                    release.set()
                    while eyes.latest is None or eyes.latest.frame.seq < 64:
                        await asyncio.sleep(0)
                finally:
                    release.set()
                    feed.closed = True
                    feed.new.set()
        assert seen == [1, 64]
        assert eyes.latest.view == 64

    asyncio.run(trial())


def test_freshness_survives_dispatch_during_pace_and_inference():
    async def trial():
        for style in ("during_pace", "during_encode"):
            got = await probe_freshness(style)
            assert got["frame_start_passed"]
            assert got["source_read"] == got["visible"] == 255
            assert not got["cached"]

    asyncio.run(trial())


def test_static_frames_still_cache_after_single_boundary_refresh():
    async def trial():
        img = np.zeros((16, 16, 3), np.uint8)
        eyes = DuplexEyes(
            SimpleNamespace(latest=None), SimpleNamespace(see=lambda im: 99)
        )

        def snap(i):
            t = perf_counter()
            return Frame(i, t, t, img.copy())

        await eyes.encode(snap(1))
        for i in range(2, 52):
            assert (await eyes.encode(snap(i))).cached
        eyes.notify_action_dispatched()
        obs = await eyes.encode(snap(52))
        assert not obs.cached
        for i in range(53, 103):
            got = await eyes.encode(snap(i))
            assert got.cached and got.source_seq == 52
        assert eyes.gpu_calls == 2 and eyes.cache_hits == 100

    asyncio.run(trial())
