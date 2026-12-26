"""A capture producer can fail while the vision reader is still encoding.

Exercise the real Latest -> Eyes boundary with only arrays and a gated CPU reader.
"""
import asyncio
import threading
from contextlib import suppress

import numpy as np
import pytest

from openskydive.relay.runtime import MODES, Pipeline, Request
from openskydive.relay.streams import Eyes
from openskydive.studio.capture import Latest


def test_capture_failure_precedes_matching_cached_frame():
    async def scenario():
        queue = asyncio.Queue()
        fault = RuntimeError("camera fixture failed")

        async def acquire():
            item = await queue.get()
            if isinstance(item, Exception):
                raise item
            return item

        source = await Latest(acquire).__aenter__()
        try:
            queue.put_nowait(np.zeros((2, 2, 3), np.uint8))
            assert (await source.get()).seq == 1
            queue.put_nowait(fault)
            with pytest.raises(RuntimeError) as raised:
                await source.worker
            assert raised.value is fault
            with pytest.raises(RuntimeError) as raised:
                await source.get()  # An eligible frame remains cached.
            assert raised.value is fault
        finally:
            with suppress(RuntimeError):
                await source.__aexit__(None, None, None)

    asyncio.run(asyncio.wait_for(scenario(), 5))


def test_terminal_capture_wakes_eyes_without_waiting_for_reader():
    async def scenario():
        queue = asyncio.Queue()
        started, release = threading.Event(), threading.Event()
        fault = RuntimeError("camera fixture failed")

        async def acquire():
            item = await queue.get()
            if isinstance(item, Exception):
                raise item
            return item

        class Reader:
            def see(self, rgb):
                value = int(rgb[0, 0, 0])
                if value == 2:
                    started.set()
                    if not release.wait(3):
                        raise AssertionError("fixture did not release the reader")
                return value

        source = await Latest(acquire).__aenter__()
        eyes = await Eyes(source, Reader(), True).__aenter__()
        waiter = None
        dispatched = []

        async def dispatch(*args):
            dispatched.append(args)
            raise AssertionError("source fault reached the input dispatcher")

        pipe = Pipeline(None, eyes, dispatch, MODES["parallel"])
        try:
            queue.put_nowait(np.ones((2, 2, 3), np.uint8))
            first = await eyes.get(0)
            assert (first.frame.seq, first.view) == (1, 1)
            queue.put_nowait(np.full((2, 2, 3), 2, np.uint8))
            assert await asyncio.to_thread(started.wait, 1)
            waiter = asyncio.create_task(eyes.get(0, seq=1))
            await asyncio.sleep(0)
            queue.put_nowait(fault)
            with pytest.raises(RuntimeError) as raised:
                await source.worker
            assert raised.value is fault
            assert not eyes.worker.done() and not release.is_set()
            # An unrestricted reader must not receive cached frame 1 now.
            with pytest.raises(RuntimeError) as raised:
                await eyes.get(0)
            assert raised.value is fault
            with pytest.raises(RuntimeError) as raised:
                await pipe.operate(Request(1, "test"), "A")
            assert raised.value is fault
            assert not pipe.actions and not dispatched
            # An already-waiting reader must observe the fault before frame 2
            # finishes its non-cancellable CPU decode.
            with pytest.raises(RuntimeError) as raised:
                await asyncio.wait_for(asyncio.shield(waiter), 1)
            assert raised.value is fault
            release.set()
            with pytest.raises(RuntimeError) as raised:
                await eyes.worker
            assert raised.value is fault
            assert eyes.latest is first  # The in-flight result was not published.
        finally:
            release.set()
            if waiter:
                waiter.cancel()
                await asyncio.gather(waiter, return_exceptions=True)
            with suppress(RuntimeError):
                await eyes.__aexit__(None, None, None)
            with suppress(RuntimeError):
                await source.__aexit__(None, None, None)

    asyncio.run(asyncio.wait_for(scenario(), 5))


def test_normal_push_source_close_invalidates_cache_and_preserves_healthy_seq_gate():
    from openskydive.studio.capture import Frame, screencast_feed

    class Session:
        def on(self, *_):
            pass

        def remove_listener(self, *_):
            pass

        async def send(self, *_):
            return {}

    async def scenario():
        terminal = asyncio.Event()
        async with screencast_feed(Session()) as source:
            source.watch_terminal(terminal)
            source.latest = Frame(1, 10.0, 11.0, np.ones((1, 1, 3), np.uint8))
            assert (await source.get(after=10.0)).seq == 1
            waiting = asyncio.create_task(source.get(after=11.0, seq=1))
            await asyncio.sleep(0)
            assert not waiting.done()
            assert not terminal.is_set()
        assert terminal.is_set()
        with pytest.raises(EOFError, match="capture stopped"):
            await waiting
        with pytest.raises(EOFError, match="capture stopped"):
            await source.get()
        source.unwatch_terminal(terminal)
        late = asyncio.Event()
        source.watch_terminal(late)
        assert late.is_set()
        source.unwatch_terminal(late)

    asyncio.run(asyncio.wait_for(scenario(), 5))
