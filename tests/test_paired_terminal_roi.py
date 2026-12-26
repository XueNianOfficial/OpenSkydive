"""CPU regressions through the published paired bridge, not a test adapter."""

import asyncio
import threading
from contextlib import suppress

import numpy as np
import pytest
import torch

from openskydive.paired.bridge import MeasuredPipeline, components
from openskydive.paired.record import BrowserLatest, Journal, Prediction
from openskydive.relay import APPS, BUTTONS, WIDTH
from openskydive.relay.model import View
from openskydive.relay.runtime import Request
from openskydive.duplex.streams import frame_delta_fast


TARGET = APPS[0]
PAGE_XY = (48, 48)


def frame(page=90, tag=0):
    rgb = np.zeros((64, 64, 3), np.uint8)
    rgb[PAGE_XY[1], PAGE_XY[0], 0] = page
    rgb[0, 0, 0] = tag
    rgb[4:12, 4:12, :] = (tag * 80) % 256  # Ensure the gate actually launches the second encode.
    return rgb


class Reader:
    def __init__(self, target_score):
        self.score = target_score
        self.calls = 0

    def see(self, rgb):
        self.calls += 1
        scores, cells = torch.zeros(29), torch.zeros(29, dtype=torch.long)
        scores[BUTTONS.index(TARGET)] = self.score
        scores[BUTTONS.index(">")] = int(rgb[PAGE_XY[1], PAGE_XY[0], 0]) / 100
        cells[BUTTONS.index(">")] = WIDTH // 32 + 1
        return View(scores, cells)


async def wait_until(pred):
    async with asyncio.timeout(2):
        while not pred():
            await asyncio.sleep(0)


@pytest.mark.parametrize("score,expected_route", [(0.47, "page"), (0.49, "page"), (0.50, "open")])
def test_published_prediction_routes_priority_to_actual_launcher(score, expected_route):
    async def scenario():
        queue, journal = asyncio.Queue(), Journal()
        reader = Reader(score)
        first, second = frame(90), frame(91)
        assert not frame_delta_fast(first, second)[0]
        async with BrowserLatest(queue.get, journal) as source:
            _, eyes = components("priority", source, reader, journal)
            async with eyes:
                queue.put_nowait(first)
                one = await eyes.get(0)
                assert isinstance(one.view, Prediction)
                assert one.view.locate(TARGET)[0] == expected_route
                eyes.demand(1, TARGET)
                queue.put_nowait(second)
                await wait_until(lambda: eyes.latest.frame.seq == 2)
                two = eyes.latest
                if expected_route == "page":
                    assert not two.cached and two.source_seq == 2
                    assert two.view.score_of("page_flip") == pytest.approx(0.91)
                    assert eyes.priority_roi_encodes == 1 and reader.calls == 2
                else:
                    assert two.cached and two.source_seq == 1
                    assert reader.calls == 1 and eyes.priority_roi_encodes == 0
            queue.put_nowait(second)

    asyncio.run(asyncio.wait_for(scenario(), 5))


@pytest.mark.parametrize("reader_fails", [False, True])
def test_published_paired_terminal_wakes_waiters_while_second_reader_is_in_flight(reader_fails):
    async def scenario():
        queue, journal = asyncio.Queue(), Journal()
        source_fault, reader_fault = OSError("injected capture failure"), RuntimeError("injected reader failure")
        entered, release = threading.Event(), threading.Event()

        async def acquire():
            item = await queue.get()
            if isinstance(item, Exception):
                raise item
            return item

        class GatedReader(Reader):
            def see(self, rgb):
                if rgb[0, 0, 0] == 2:
                    entered.set()
                    assert release.wait(3)
                    if reader_fails:
                        raise reader_fault
                return super().see(rgb)

        source = await BrowserLatest(acquire, journal).__aenter__()
        mode, eyes = components("priority", source, GatedReader(0.91), journal)
        await eyes.__aenter__()
        waiting, dispatched = [], []

        async def dispatch(*args):
            dispatched.append(args)
            raise AssertionError("stale prediction reached dispatcher")

        pipe = MeasuredPipeline(None, eyes, dispatch, mode)
        try:
            queue.put_nowait(frame(tag=1))
            first = await eyes.get(0)
            queue.put_nowait(frame(tag=2))
            assert await asyncio.to_thread(entered.wait, 1)
            waiting = [asyncio.create_task(eyes.get(0, seq=1)) for _ in range(4)]
            await asyncio.sleep(0)
            assert not any(waiter.done() for waiter in waiting)
            waiting[0].cancel()
            with pytest.raises(asyncio.CancelledError):
                await waiting[0]
            queue.put_nowait(source_fault)
            with pytest.raises(OSError) as raised:
                await source.worker
            assert raised.value is source_fault
            assert not eyes.worker.done()
            with pytest.raises(RuntimeError) as raised:
                await eyes.get(0)
            assert raised.value.__cause__ is source_fault
            with pytest.raises(RuntimeError) as raised:
                await pipe.operate(Request(1, "fixture"), TARGET)
            assert raised.value.__cause__ is source_fault
            assert not dispatched and not pipe.actions
            for waiter in waiting[1:]:
                with pytest.raises(RuntimeError) as raised:
                    await asyncio.wait_for(asyncio.shield(waiter), 0.25)
                assert raised.value.__cause__ is source_fault
            assert not release.is_set() and not eyes.worker.done()
            release.set()
            with pytest.raises(RuntimeError) as raised:
                await eyes.worker
            if reader_fails:
                assert raised.value is reader_fault
            else:
                assert raised.value.__cause__ is source_fault
            assert eyes.latest is first
        finally:
            release.set()
            for waiter in waiting:
                waiter.cancel()
            await asyncio.gather(*waiting, return_exceptions=True)
            with suppress(RuntimeError):
                await eyes.__aexit__(None, None, None)
            assert not source._terminal_signals
            with suppress(OSError):
                await source.__aexit__(None, None, None)

    asyncio.run(asyncio.wait_for(scenario(), 5))


@pytest.mark.parametrize("reader_fails", [False, True])
def test_published_paired_cancel_during_close_drains_physical_reader(reader_fails):
    async def scenario():
        queue, journal = asyncio.Queue(), Journal()
        entered, release, physical_end = (threading.Event() for _ in range(3))
        fault = RuntimeError("reader failed during drain")

        class GatedReader(Reader):
            def see(self, rgb):
                entered.set()
                assert release.wait(3)
                physical_end.set()
                if reader_fails:
                    raise fault
                return super().see(rgb)

        source = await BrowserLatest(queue.get, journal).__aenter__()
        _, eyes = components("priority", source, GatedReader(0.91), journal)
        await eyes.__aenter__()
        closer = None
        try:
            queue.put_nowait(frame())
            assert await asyncio.to_thread(entered.wait, 1)
            closer = asyncio.create_task(eyes.__aexit__(None, None, None))
            await asyncio.sleep(0)
            assert eyes.closing
            closer.cancel()
            await asyncio.sleep(0)
            closer.cancel()
            with pytest.raises(TimeoutError):
                await asyncio.wait_for(asyncio.shield(closer), 0.05)
            assert not physical_end.is_set() and not eyes.worker.done()
            release.set()
            with pytest.raises(asyncio.CancelledError) as raised:
                await asyncio.wait_for(closer, 1)
            assert physical_end.is_set()
            assert eyes.worker.done() and not eyes.worker.cancelled()
            if reader_fails:
                assert eyes.worker.exception() is fault
                assert raised.value.__cause__ is fault
            else:
                assert eyes.worker.exception() is None
            assert eyes.latest is None
        finally:
            release.set()
            if closer:
                await asyncio.gather(closer, return_exceptions=True)
            else:
                with suppress(RuntimeError):
                    await eyes.__aexit__(None, None, None)
            assert await asyncio.to_thread(physical_end.wait, 1)
            assert not source._terminal_signals
            queue.put_nowait(frame())
            await source.__aexit__(None, None, None)

    asyncio.run(asyncio.wait_for(scenario(), 5))

def test_published_normal_idle_close_releases_duplicate_waiters_without_closing_source():
    async def scenario():
        queue, journal = asyncio.Queue(), Journal()
        async with BrowserLatest(queue.get, journal) as source:
            _, eyes = components("priority", source, Reader(0.91), journal)
            async with eyes:
                queue.put_nowait(frame())
                first = await eyes.get(0)
                await wait_until(lambda: eyes._feed_wait is not None)
                assert source._terminal_signals == {eyes.signal, eyes._wake_event}
                waiters = [asyncio.create_task(eyes.get(0, seq=1)) for _ in range(3)]
                await asyncio.sleep(0)
                assert not any(waiter.done() for waiter in waiters)
            for waiter in waiters:
                with pytest.raises(EOFError):
                    await asyncio.wait_for(waiter, 0.5)
            assert eyes.worker.done() and eyes._feed_wait is None
            assert not source._terminal_signals
            assert not source.worker.done() and not source.stopped
            queue.put_nowait(frame(91))
            assert (await source.get(seq=1)).seq == 2
            assert eyes.latest is first
            queue.put_nowait(frame(92))

    asyncio.run(asyncio.wait_for(scenario(), 5))


def test_published_real_bridge_preserves_causal_generation_for_duplicate_waiters():
    async def scenario():
        from time import perf_counter

        queue, journal = asyncio.Queue(), Journal()
        entered, release = threading.Event(), threading.Event()
        third_capture_started = asyncio.Event()
        captures = 0

        async def acquire():
            nonlocal captures
            captures += 1
            if captures == 3:
                third_capture_started.set()
            return await queue.get()

        class GatedReader(Reader):
            def see(self, rgb):
                if rgb[0, 0, 0] == 2:
                    entered.set()
                    assert release.wait(3)
                return super().see(rgb)

        async with BrowserLatest(acquire, journal) as source:
            _, eyes = components("priority", source, GatedReader(0.91), journal)
            async with eyes:
                waiting = []
                try:
                    queue.put_nowait(frame(tag=1))
                    await eyes.get(0)
                    queue.put_nowait(frame(tag=2))
                    assert await asyncio.to_thread(entered.wait, 1)
                    await third_capture_started.wait()
                    boundary = perf_counter()
                    eyes.request_fresh(boundary)
                    generation = eyes._fresh_generation
                    waiting = [
                        asyncio.create_task(eyes.get(boundary, seq=1))
                        for _ in range(3)
                    ]
                    queue.put_nowait(frame(tag=3))
                    before_boundary = await source.get(seq=2)
                    assert before_boundary.seq == 3 and before_boundary.start < boundary
                    release.set()
                    await wait_until(lambda: eyes.latest.frame.seq == 3)
                    assert not any(waiter.done() for waiter in waiting)
                    queue.put_nowait(frame(tag=4))
                    fresh = await asyncio.gather(*waiting)
                    assert all(
                        obs.frame.seq == obs.source_seq == 4
                        and obs.generation == generation
                        and obs.source_start >= boundary
                        and not obs.cached
                        for obs in fresh
                    )
                finally:
                    release.set()
                    for waiter in waiting:
                        waiter.cancel()
                    await asyncio.gather(*waiting, return_exceptions=True)
            assert eyes._feed_wait is None and not source._terminal_signals
            queue.put_nowait(frame())

    asyncio.run(asyncio.wait_for(scenario(), 5))

def test_direct_latest_health_contract_preserves_original_fault():
    from openskydive.duplex.streams import DuplexEyes

    async def scenario():
        queue, journal = asyncio.Queue(), Journal()
        fault = OSError("direct feed fault")
        entered, release = threading.Event(), threading.Event()

        async def acquire():
            item = await queue.get()
            if isinstance(item, Exception):
                raise item
            return item

        class GatedReader(Reader):
            def see(self, rgb):
                if rgb[0, 0, 0] == 2:
                    entered.set()
                    assert release.wait(3)
                return super().see(rgb)

        source = await BrowserLatest(acquire, journal).__aenter__()
        eyes = await DuplexEyes(source, GatedReader(0.91)).__aenter__()
        waiting = None
        try:
            queue.put_nowait(frame(tag=1))
            first = await eyes.get(0)
            queue.put_nowait(frame(tag=2))
            assert await asyncio.to_thread(entered.wait, 1)
            waiting = asyncio.create_task(eyes.get(0, seq=1))
            await asyncio.sleep(0)
            queue.put_nowait(fault)
            with pytest.raises(OSError):
                await source.worker
            with pytest.raises(OSError) as raised:
                await asyncio.wait_for(asyncio.shield(waiting), 0.25)
            assert raised.value is fault and not eyes.worker.done()
            release.set()
            with pytest.raises(OSError) as raised:
                await eyes.worker
            assert raised.value is fault and eyes.latest is first
        finally:
            release.set()
            if waiting:
                waiting.cancel()
                await asyncio.gather(waiting, return_exceptions=True)
            with suppress(OSError):
                await eyes.__aexit__(None, None, None)
            assert not source._terminal_signals
            with suppress(OSError):
                await source.__aexit__(None, None, None)

    asyncio.run(asyncio.wait_for(scenario(), 5))