"""Independent capture producer. Only newest completed frame is kept."""

import asyncio
import base64
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from time import perf_counter as now

import cv2
import numpy as np


@dataclass
class Frame:
    seq: int
    start: float
    end: float
    rgb: np.ndarray

    @property
    def ms(self):
        return (self.end - self.start) * 1000


async def drain_worker(worker):
    """Wait for a physical worker even if the owner is cancelled during close.

    Cancelling a to_thread await does not end its native work. Keep ownership
    until completion, then propagate cancellation (with any worker fault).
    """
    cancelled = None
    while not worker.done():
        try:
            await asyncio.shield(worker)
        except asyncio.CancelledError as exc:
            if worker.cancelled():
                break
            cancelled = exc
        except Exception:
            break  # Retrieve the worker's original error below.
    try:
        result = worker.result()
    except BaseException as exc:
        if cancelled is not None:
            raise cancelled from exc
        raise
    if cancelled is not None:
        raise cancelled
    return result


class Latest:
    def __init__(self, acquire, interval=0):
        self.acquire = acquire
        self.interval = interval
        self.latest = None
        self.event = asyncio.Event()
        self.count = 0
        self.wake = asyncio.Event()
        self.worker = None
        self.stopped = False
        self._terminal_signals = set()

    def check_live(self):
        """Raise the original capture fault before a matching cache is consumed."""
        if self.worker is not None and self.worker.done():
            self.worker.result()
            raise EOFError("capture stopped")
        if self.stopped:
            raise EOFError("capture stopped")

    def watch_terminal(self, signal):
        """Wake a downstream event on terminal state, never on ordinary frames."""
        self._terminal_signals.add(signal)
        if self.stopped or (self.worker is not None and self.worker.done()):
            signal.set()

    def unwatch_terminal(self, signal):
        self._terminal_signals.discard(signal)

    def _wake_terminal(self):
        self.event.set()
        for signal in self._terminal_signals:
            signal.set()

    async def __aenter__(self):
        self.worker = asyncio.create_task(self._loop())
        return self

    async def __aexit__(self, *_):
        self.stopped = True
        self._wake_terminal()
        self.wake.set()
        # Owner cancellation must not abandon the capture coroutine during
        # the graceful-wait interval. Shield cleanup, not an unbounded grab.
        if self.worker.done():
            self.worker.result()
        else:
            await drain_worker(asyncio.create_task(self._finish_close()))

    async def _finish_close(self):
        # A capture wait may be cancelled after the existing grace period.
        # Unlike an inference worker, cancelling this coroutine does not
        # assert that all underlying native capture work has physically stopped.
        await asyncio.wait([self.worker], timeout=0.5)
        if self.worker.done():
            self.worker.result()
            return
        self.worker.cancel()
        await asyncio.gather(self.worker, return_exceptions=True)
        if not self.worker.cancelled():
            self.worker.result()  # Preserve any genuine fault during cleanup.

    async def _loop(self):
        try:
            while not self.stopped:
                start = now()
                rgb = await self.acquire()
                self.count += 1
                rgb.setflags(write=False)
                self.latest = Frame(self.count, start, now(), rgb)
                self.event.set()
                delay = self.interval - (now() - start)
                if delay > 0:
                    try:
                        await asyncio.wait_for(self.wake.wait(), delay)
                    except TimeoutError:
                        pass
                else:
                    await asyncio.sleep(0)
        finally:
            self._wake_terminal()

    async def get(self, after=0, seq=0, timeout=4):
        # Reject a frame whose acquisition *began* before the action completed.
        async with asyncio.timeout(timeout):
            while True:
                self.check_live()
                f = self.latest
                if f and f.seq > seq and f.start >= after:
                    return f
                self.event.clear()
                await self.event.wait()


def decode(data):
    a = np.frombuffer(base64.b64decode(data), dtype=np.uint8)
    return cv2.cvtColor(cv2.imdecode(a, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def browser_feed(session, quality=92):
    async def grab():
        data = await session.send(
            "Page.captureScreenshot",
            {"format": "jpeg", "quality": quality, "optimizeForSpeed": True},
        )
        return await asyncio.to_thread(decode, data["data"])

    return Latest(grab)


@asynccontextmanager
async def screencast_feed(session, quality=92):
    """Push-based CDP screencast feed with latest-frame retention."""
    from playwright.async_api import Error as PlaywrightError

    feed = Latest(None)
    pending = set()
    received = 0

    def on_frame(params):
        nonlocal received
        received += 1
        seq = received
        sid = params["sessionId"]
        raw = params["data"]
        t0 = now()

        async def handle():
            try:
                rgb = await asyncio.to_thread(decode, raw)
                if feed.stopped or (feed.latest and feed.latest.seq >= seq):
                    return
                rgb.setflags(write=False)
                feed.count += 1
                feed.latest = Frame(seq, t0, now(), rgb)
                feed.event.set()
            except (ValueError, cv2.error):
                # Skip a malformed JPEG but always acknowledge its delivery.
                return
            finally:
                with suppress(PlaywrightError):
                    await session.send("Page.screencastFrameAck", {"sessionId": sid})

        task = asyncio.create_task(handle())
        pending.add(task)
        task.add_done_callback(pending.discard)

    session.on("Page.screencastFrame", on_frame)
    try:
        await session.send(
            "Page.startScreencast",
            {"format": "jpeg", "quality": quality, "everyNthFrame": 1},
        )
        yield feed
    finally:
        session.remove_listener("Page.screencastFrame", on_frame)
        feed.stopped = True
        feed._wake_terminal()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        with suppress(PlaywrightError):
            await session.send("Page.stopScreencast")


@asynccontextmanager
async def desktop_feed(bbox=None, fps=60):
    """Read-only primary display, or a (left,top,right,bottom) region."""
    from mss import MSS

    loop = asyncio.get_running_loop()
    with ThreadPoolExecutor(max_workers=1) as worker:
        screen = await loop.run_in_executor(worker, MSS)
        try:

            def read():
                image = screen.grab(bbox or screen.monitors[1])
                return cv2.cvtColor(np.asarray(image), cv2.COLOR_BGRA2RGB)

            async def grab():
                return await loop.run_in_executor(worker, read)

            async with Latest(grab, 1 / fps) as feed:
                yield feed
        finally:
            await loop.run_in_executor(worker, screen.close)


async def benchmark(n=40):
    # No screenshot or pixel content is stored or printed.
    times = []
    async with desktop_feed() as feed:
        seq = 0
        for i in range(n):
            frame = await feed.get(seq=seq)
            seq = frame.seq
            if i == 0:
                first = frame.end
            times.append(frame.ms)
    return {
        "frames": len(times),
        "shape": frame.rgb.shape,
        "capture_p50_p95_ms": np.percentile(times, [50, 95]).tolist(),
        "fps": (n - 1) / (frame.end - first),
    }


if __name__ == "__main__":
    print(asyncio.run(benchmark()))
