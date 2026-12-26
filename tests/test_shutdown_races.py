"""CPU reproductions for the peer-reviewed pacing and capture-close races."""

import asyncio
from dataclasses import replace

import numpy as np
import pytest

from openskydive.duplex.streams import MODES, DuplexEyes
from openskydive.studio.capture import Latest
from tools.duplex_stream_priority_probe import LatestFeed, PixelReader


async def until(predicate):
    async with asyncio.timeout(2):
        while not predicate():
            await asyncio.sleep(0)


class NonPassiveLatestFeed(LatestFeed):
    # Forces the existing non-passive fallback in _pace_priority.
    continuous = False


@pytest.mark.parametrize(
    "priority,feed_type",
    [
        (False, LatestFeed),  # Exact peer counterexample, default priority disabled.
        (True, NonPassiveLatestFeed),
        (True, LatestFeed),  # Already closes correctly in the passive race.
    ],
)
def test_closing_a_paced_producer_never_starts_another_reader(priority, feed_type):
    async def scenario():
        feed = feed_type()
        mode = replace(
            MODES["duplex_full"], priority_vision=priority, paced_interval=2.0
        )
        calls = []

        class Reader(PixelReader):
            def see(self, rgb):
                calls.append((int(rgb[0, 0, 0]), eyes.closing))
                return super().see(rgb)

        eyes = DuplexEyes(feed, Reader(0), mode)
        async with eyes:
            feed.push(1, np.zeros((64, 64, 3), np.uint8))
            first = await eyes.get(0)
            eyes.set_llm_active(True)
            feed.push(2, np.full((64, 64, 3), 255, np.uint8))
            await until(lambda: eyes.paced_waits > 0)
            assert calls == [(0, False)]
        assert calls == [(0, False)]
        assert eyes.latest is first and eyes.worker.done()
        assert eyes.gpu_calls == 1
        assert eyes._feed_wait is None and feed.waiters == 0
        feed.close()

    asyncio.run(asyncio.wait_for(scenario(), 5))


@pytest.mark.parametrize("priority,feed_type", [(False, LatestFeed), (True, NonPassiveLatestFeed)])
def test_ordinary_pacing_wake_still_launches_the_reader(priority, feed_type):
    async def scenario():
        feed = feed_type()
        mode = replace(
            MODES["duplex_full"], priority_vision=priority, paced_interval=2.0
        )
        calls = []

        class Reader(PixelReader):
            def see(self, rgb):
                calls.append((int(rgb[0, 0, 0]), eyes.closing))
                return super().see(rgb)

        eyes = DuplexEyes(feed, Reader(0), mode)
        async with eyes:
            feed.push(1, np.zeros((64, 64, 3), np.uint8))
            await eyes.get(0)
            eyes.set_llm_active(True)
            feed.push(2, np.full((64, 64, 3), 255, np.uint8))
            await until(lambda: eyes.paced_waits > 0)
            assert calls == [(0, False)]
            eyes.set_llm_active(False)
            second = await eyes.get(0, seq=1)
            assert not second.cached and second.source_seq == 2
            assert calls == [(0, False), (255, False)]
        assert feed.waiters == 0
        feed.close()

    asyncio.run(asyncio.wait_for(scenario(), 5))


@pytest.mark.parametrize("cancels", [1, 3])
def test_latest_cancelling_close_does_not_leave_blocked_acquire_worker(cancels):
    async def scenario():
        source = await Latest(asyncio.Event().wait).__aenter__()
        waiting = []
        closer = None
        try:
            await asyncio.sleep(0)  # Let the capture coroutine enter Event.wait.
            assert not source.worker.done()
            waiting = [asyncio.create_task(source.get()) for _ in range(3)]
            await asyncio.sleep(0)
            closer = asyncio.create_task(source.__aexit__(None, None, None))
            await asyncio.sleep(0)
            assert source.stopped
            for _ in range(cancels):
                closer.cancel()
                await asyncio.sleep(0)
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(asyncio.shield(closer), 2)
            assert source.worker.done() and source.worker.cancelled()
            for waiter in waiting:
                with pytest.raises(EOFError, match="capture stopped"):
                    await waiter
        finally:
            for waiter in waiting:
                waiter.cancel()
            await asyncio.gather(*waiting, return_exceptions=True)
            if closer:
                await asyncio.gather(closer, return_exceptions=True)
            if not source.worker.done():
                source.worker.cancel()
            await asyncio.gather(source.worker, return_exceptions=True)

    asyncio.run(asyncio.wait_for(scenario(), 4))


def test_latest_cancelled_close_propagates_the_original_acquire_fault():
    async def scenario():
        entered, release = asyncio.Event(), asyncio.Event()
        fault = OSError("capture failed in graceful shutdown")

        async def acquire():
            entered.set()
            await release.wait()
            raise fault

        source = await Latest(acquire).__aenter__()
        closer = None
        try:
            await entered.wait()
            closer = asyncio.create_task(source.__aexit__(None, None, None))
            await asyncio.sleep(0)
            closer.cancel()
            await asyncio.sleep(0)
            closer.cancel()
            release.set()
            with pytest.raises(asyncio.CancelledError) as raised:
                await closer  # shield cancellation would replace the original cause.
            assert source.worker.done() and source.worker.exception() is fault
            assert raised.value.__cause__ is fault
        finally:
            release.set()
            if closer:
                await asyncio.gather(closer, return_exceptions=True)
            await asyncio.gather(source.worker, return_exceptions=True)

    asyncio.run(asyncio.wait_for(scenario(), 4))


def test_latest_normal_close_still_allows_a_graceful_capture_return():
    async def scenario():
        entered, release = asyncio.Event(), asyncio.Event()

        async def acquire():
            entered.set()
            await release.wait()
            return np.zeros((2, 2, 3), np.uint8)

        source = await Latest(acquire).__aenter__()
        await entered.wait()
        closer = asyncio.create_task(source.__aexit__(None, None, None))
        try:
            await asyncio.sleep(0)
            assert not closer.done() and not source.worker.done()
            release.set()
            await asyncio.wait_for(closer, 1)
            assert source.worker.done() and not source.worker.cancelled()
            assert source.worker.exception() is None and source.stopped
        finally:
            release.set()
            await asyncio.gather(closer, source.worker, return_exceptions=True)

    asyncio.run(asyncio.wait_for(scenario(), 4))

def test_latest_forced_capture_wait_cancellation_keeps_cleanup_fault():
    async def scenario():
        entered = asyncio.Event()
        fault = OSError("capture cancellation cleanup failed")

        async def acquire():
            entered.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                raise fault

        source = await Latest(acquire).__aenter__()
        await entered.wait()
        with pytest.raises(OSError) as raised:
            await source.__aexit__(None, None, None)
        assert raised.value is fault
        assert source.worker.done() and source.worker.exception() is fault

    asyncio.run(asyncio.wait_for(scenario(), 3))