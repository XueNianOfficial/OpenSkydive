"""Shutdown and multi-consumer fault tests using the real Relay capture/eyes boundary."""
import asyncio
import threading
from contextlib import suppress

import numpy as np
import pytest

from openskydive.relay.streams import Eyes
from openskydive.studio.capture import Latest


def rgb(value):
    return np.full((2, 2, 3), value, np.uint8)


class TracedSource(Latest):
    def __init__(self, queue):
        self.queue = queue
        self.requested_next = asyncio.Event()
        super().__init__(self.acquire_frame)

    async def acquire_frame(self):
        item = await self.queue.get()
        if isinstance(item, Exception):
            raise item
        return item

    async def get(self, after=0, seq=0, timeout=4):
        if seq >= 1:
            self.requested_next.set()
        return await super().get(after, seq, timeout)


class Reader:
    def see(self, data):
        return int(data[0, 0, 0])


def test_idle_healthy_source_does_not_block_eyes_close_or_stop_source():
    async def scenario():
        queue = asyncio.Queue()
        source = await TracedSource(queue).__aenter__()
        eyes = await Eyes(source, Reader(), True).__aenter__()
        closer = None
        waiting = []
        try:
            queue.put_nowait(rgb(1))
            first = await eyes.get(0)
            assert first.frame.seq == 1
            await source.requested_next.wait()  # No second frame is available.
            waiting = [asyncio.create_task(eyes.get(0, seq=1)) for _ in range(3)]
            await asyncio.sleep(0)
            closer = asyncio.create_task(eyes.__aexit__(None, None, None))
            for waiter in waiting:
                with pytest.raises(EOFError, match="vision stopped"):
                    await waiter
            await asyncio.wait_for(asyncio.shield(closer), 0.25)
            assert eyes.worker.done() and not eyes.worker.cancelled()
            assert not source.worker.done() and not source.stopped
            assert eyes.signal not in source._terminal_signals
            queue.put_nowait(rgb(2))
            assert (await source.get(seq=1)).seq == 2
            assert eyes.latest is first
        finally:
            # Also release the baseline's blocking close when the assertion fails.
            if closer and not closer.done():
                queue.put_nowait(rgb(3))
            if closer:
                await asyncio.gather(closer, return_exceptions=True)
            else:
                queue.put_nowait(rgb(3))
                await eyes.__aexit__(None, None, None)
            for waiter in waiting:
                waiter.cancel()
            await asyncio.gather(*waiting, return_exceptions=True)
            queue.put_nowait(rgb(4))
            await source.__aexit__(None, None, None)

    asyncio.run(asyncio.wait_for(scenario(), 5))


def test_cancelling_owner_during_close_drains_physical_reader_before_reuse():
    async def scenario():
        queue = asyncio.Queue()
        source = await TracedSource(queue).__aenter__()
        started, release, physical_end = (threading.Event() for _ in range(3))

        class GatedReader:
            def see(self, _data):
                started.set()
                assert release.wait(3), "fixture failed to release Reader"
                physical_end.set()
                return 1

        eyes = await Eyes(source, GatedReader(), True).__aenter__()
        closer = None
        try:
            queue.put_nowait(rgb(1))
            assert await asyncio.to_thread(started.wait, 1)
            closer = asyncio.create_task(eyes.__aexit__(None, None, None))
            await asyncio.sleep(0)
            assert eyes.closing
            closer.cancel()
            await asyncio.sleep(0)
            closer.cancel()  # A second cancellation must not escape the drain.
            with pytest.raises(TimeoutError):
                await asyncio.wait_for(asyncio.shield(closer), 0.05)
            assert not physical_end.is_set() and not eyes.worker.done()
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(closer, 1)
            assert physical_end.is_set()
            assert eyes.worker.done() and not eyes.worker.cancelled()
            assert eyes.latest is None and eyes.signal not in source._terminal_signals
        finally:
            release.set()
            if closer:
                await asyncio.gather(closer, return_exceptions=True)
            else:
                await eyes.__aexit__(None, None, None)
            assert await asyncio.to_thread(physical_end.wait, 1)
            queue.put_nowait(rgb(2))
            await source.__aexit__(None, None, None)

    asyncio.run(asyncio.wait_for(scenario(), 5))


def test_dual_fault_wakes_independent_waiters_and_next_episode_starts_healthy():
    async def scenario():
        queue = asyncio.Queue()
        source = await TracedSource(queue).__aenter__()
        started, release = threading.Event(), threading.Event()
        source_fault, reader_fault = OSError("capture lost"), RuntimeError("encode lost")

        class BadSecondReader(Reader):
            def see(self, data):
                if int(data[0, 0, 0]) == 2:
                    started.set()
                    assert release.wait(3)
                    raise reader_fault
                return super().see(data)

        eyes = await Eyes(source, BadSecondReader(), True).__aenter__()
        waiting = []
        try:
            queue.put_nowait(rgb(1))
            first = await eyes.get(0)
            queue.put_nowait(rgb(2))
            assert await asyncio.to_thread(started.wait, 1)
            waiting = [asyncio.create_task(eyes.get(0, seq=1)) for _ in range(4)]
            waiting += [asyncio.create_task(source.get(seq=2)) for _ in range(3)]
            await asyncio.sleep(0)
            waiting[0].cancel()
            with pytest.raises(asyncio.CancelledError):
                await waiting[0]
            queue.put_nowait(source_fault)
            with pytest.raises(OSError) as raised:
                await source.worker
            assert raised.value is source_fault
            for waiter in waiting[1:]:
                with pytest.raises(OSError) as raised:
                    await asyncio.wait_for(asyncio.shield(waiter), 0.5)
                assert raised.value is source_fault
            assert not eyes.worker.done()
            release.set()
            with pytest.raises(RuntimeError) as raised:
                await eyes.worker
            assert raised.value is reader_fault
            # After both components die, neither cache can be consumed.
            with pytest.raises((OSError, RuntimeError)):
                await eyes.get(0)
            assert eyes.latest is first
            with pytest.raises(OSError):
                await source.get()
        finally:
            release.set()
            for waiter in waiting:
                waiter.cancel()
            await asyncio.gather(*waiting, return_exceptions=True)
            with suppress(RuntimeError):
                await eyes.__aexit__(None, None, None)
            with suppress(OSError):
                await source.__aexit__(None, None, None)

        fresh_queue = asyncio.Queue()
        async with TracedSource(fresh_queue) as fresh:
            async with Eyes(fresh, Reader(), True) as restarted:
                fresh_queue.put_nowait(rgb(3))
                first_after_restart = await restarted.get(0)
                assert (first_after_restart.frame.seq, first_after_restart.view) == (1, 3)
                await fresh.requested_next.wait()
                # Keep baseline cleanup bounded; the independent idle-close test
                # exercises the no-next-frame condition.
                fresh_queue.put_nowait(rgb(4))
            fresh_queue.put_nowait(rgb(5))

    asyncio.run(asyncio.wait_for(scenario(), 5))

def test_owner_cancel_wins_but_encoder_fault_remains_available():
    async def scenario():
        queue = asyncio.Queue()
        source = await TracedSource(queue).__aenter__()
        started, release = threading.Event(), threading.Event()
        fault = RuntimeError("reader failed during drain")

        class GatedReader:
            def see(self, _data):
                started.set()
                assert release.wait(3)
                raise fault

        eyes = await Eyes(source, GatedReader(), True).__aenter__()
        closer = None
        try:
            queue.put_nowait(rgb(1))
            assert await asyncio.to_thread(started.wait, 1)
            closer = asyncio.create_task(eyes.__aexit__(None, None, None))
            await asyncio.sleep(0)
            closer.cancel()
            with pytest.raises(TimeoutError):
                await asyncio.wait_for(asyncio.shield(closer), 0.05)
            release.set()
            with pytest.raises(asyncio.CancelledError) as raised:
                await closer
            assert raised.value.__cause__ is fault
            assert eyes.worker.exception() is fault
            assert eyes.signal not in source._terminal_signals
        finally:
            release.set()
            if closer:
                await asyncio.gather(closer, return_exceptions=True)
            else:
                with suppress(RuntimeError):
                    await eyes.__aexit__(None, None, None)
            queue.put_nowait(rgb(2))
            await source.__aexit__(None, None, None)

    asyncio.run(asyncio.wait_for(scenario(), 5))