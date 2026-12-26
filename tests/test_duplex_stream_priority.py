"""The priority experiment runs the real async DuplexEyes with CPU-only doubles."""

import asyncio
import itertools
from dataclasses import replace
from threading import Event
from time import perf_counter as now

import pytest

from openskydive.duplex.runtime import DuplexPipeline
from openskydive.duplex.streams import MODES, DuplexEyes, PlanStep, frame_delta_fast
from openskydive.studio.capture import Frame
from tools.duplex_stream_priority_probe import (
    TARGET,
    LatestFeed,
    PixelReader,
    image_for,
    paired_report,
)


def mode(**kwargs):
    return replace(MODES["duplex_full"], priority_vision=True, **kwargs)


def frame(seq, rgb, age=0.0):
    t = now() - age
    rgb.setflags(write=False)
    return Frame(seq, t, t, rgb)


async def until(predicate):
    async with asyncio.timeout(2):
        while not predicate():
            await asyncio.sleep(0)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"paced_interval": 0.0},
        {"paced_interval": float("nan")},
        {"priority_min_interval": 0.0},
        {"priority_min_interval": float("inf")},
        {"paced_interval": 0.01, "priority_min_interval": 0.02},
    ],
)
def test_opt_in_rate_bound_rejects_invalid_normal_or_priority_interval(kwargs):
    with pytest.raises(ValueError, match="priority vision experiment bounds"):
        mode(**kwargs)


def test_default_off_tiny_tracked_roi_change_and_no_oracle_position():
    assert all(not m.priority_vision for m in MODES.values())
    a, b = image_for(20), image_for(21)
    assert not frame_delta_fast(a, b)[0]

    async def run():
        feed = LatestFeed()
        base = DuplexEyes(feed, PixelReader(0), MODES["duplex_full"])
        eye = DuplexEyes(feed, PixelReader(0), mode())
        for v in (base, eye):
            await v.encode(frame(1, a.copy()))
            v.set_priority_target(1, TARGET)
        before = await base.encode(frame(2, b.copy()))
        after = await eye.encode(frame(2, b.copy()))
        assert before.cached and before.view.value == 20
        assert not after.cached and after.view.value == 21
        assert eye.priority_roi_encodes == 1
        with pytest.raises(ValueError, match="registered app icon"):
            eye.set_priority_target(1, "oracle:10,20")

    asyncio.run(run())


def test_watchdog_catches_relocated_marker_outside_prior_roi_and_static_is_free():
    a = image_for(24)
    b = image_for(25, moved=True, old=24)
    assert not frame_delta_fast(a, b)[0]

    async def run():
        eyes = DuplexEyes(LatestFeed(), PixelReader(0), mode())
        await eyes.encode(frame(1, a.copy(), age=0.20))
        eyes.set_priority_target(1, TARGET)
        static = await eyes.encode(frame(2, a.copy()))
        assert static.cached and eyes.priority_watchdog_encodes == 0
        changed = await eyes.encode(frame(3, b.copy()))
        assert not changed.cached and changed.view.value == 25
        assert changed.view.xy != static.view.xy
        assert eyes.priority_watchdog_encodes == 1

    asyncio.run(run())


def test_priority_epoch_cannot_be_reopened_by_stale_request():
    async def run():
        eyes = DuplexEyes(
            LatestFeed(), PixelReader(0), mode(priority_watchdog_interval=0.9)
        )
        await eyes.encode(frame(1, image_for(20)))
        eyes.set_priority_target(1, TARGET)
        eyes.set_priority_target(2, None)
        eyes.set_priority_target(1, TARGET)  # stale producer
        got = await eyes.encode(frame(2, image_for(21)))
        assert got.cached
        assert eyes._priority_epoch == 2 and eyes._priority_target is None

    asyncio.run(run())


def test_arrival_during_pacing_wakes_early_and_drains_passive_waits():
    async def run():
        feed = LatestFeed()
        eyes = DuplexEyes(feed, PixelReader(0), mode(paced_interval=0.30))
        async with eyes:
            try:
                feed.push(1, image_for(20))
                await eyes.get(0)
                eyes.set_priority_target(1, TARGET)
                eyes.set_llm_active(True)
                feed.push(2, image_for(20, decoration=192))
                await until(lambda: eyes.paced_waits and feed.waiters == 1)
                feed.push(3, image_for(21, decoration=192))
                await until(
                    lambda: eyes.latest is not None and eyes.latest.view.value == 21
                )
                assert eyes.latest.source_seq == 3
                assert eyes.priority_feed_wakes == 1
                assert eyes.priority_roi_encodes == 1
            finally:
                feed.close()
        assert feed.max_waiters == 1 and feed.waiters == 0

    asyncio.run(run())


@pytest.mark.parametrize("phase", ["paced", "encoding"])
def test_motor_freshness_gate_survives_race_and_inflight_encoding(phase):
    entered, release = Event(), Event()

    class Reader(PixelReader):
        def see(self, image):
            v = super().see(image)
            if phase == "encoding" and v.value == 21:
                entered.set()
                if not release.wait(2):
                    raise TimeoutError("test failed to release CPU encoder")
            return v

    async def run():
        feed = LatestFeed()
        eyes = DuplexEyes(feed, Reader(0), mode(paced_interval=0.30))
        async with eyes:
            try:
                feed.push(1, image_for(20))
                await eyes.get(0)
                eyes.set_priority_target(1, TARGET)
                eyes.set_llm_active(True)
                if phase == "paced":
                    feed.push(2, image_for(20, decoration=192))
                    await until(lambda: eyes.paced_waits and feed.waiters == 1)
                else:
                    feed.push(2, image_for(21))
                    await until(entered.is_set)
                boundary = now()
                eyes.notify_action_dispatched()
                feed.push(3, image_for(22, decoration=192))
                release.set()
                got = await eyes.get(boundary, 2)
                assert got.source_start >= boundary
                assert got.generation == eyes._fresh_generation
                assert got.source_seq == 3 and got.view.value == 22
                assert not got.cached
            finally:
                release.set()
                feed.close()
        assert feed.waiters == 0 and feed.max_waiters <= 1

    asyncio.run(run())


def test_unmarked_or_noncontinuous_feed_never_gets_a_second_capture_request():
    class NonPassive:
        latest = None
        continuous = False

        async def get(self, seq):
            raise AssertionError("priority path must not call nonpassive feed")

    async def run():
        eyes = DuplexEyes(
            NonPassive(),
            PixelReader(0),
            mode(paced_interval=0.01, priority_min_interval=0.005),
        )
        await eyes.encode(frame(1, image_for(20)))
        eyes.set_llm_active(True)
        result = await eyes.encode(frame(2, image_for(20, decoration=192)))
        assert not result.cached
        assert eyes.paced_waits == 1 and eyes.priority_feed_wakes == 0

    asyncio.run(run())


def test_closing_inside_pace_does_not_leave_arrival_waiter():
    async def run():
        feed = LatestFeed()
        eyes = DuplexEyes(feed, PixelReader(0), mode(paced_interval=0.30))
        async with eyes:
            feed.push(1, image_for(20))
            await eyes.get(0)
            eyes.set_llm_active(True)
            feed.push(2, image_for(20, decoration=192))
            await until(lambda: eyes.paced_waits and feed.waiters)
            feed.close()
        assert feed.waiters == 0 and eyes.worker.done()

    asyncio.run(run())


def test_committed_pipeline_navigation_sets_and_clears_read_only_demand():
    async def run():
        m = mode()
        eyes = DuplexEyes(LatestFeed(), PixelReader(0), m)
        pipe = DuplexPipeline(None, eyes, None, m)
        demands = []

        async def produce(req, buffer):
            buffer.put(PlanStep("open", "notes"))
            buffer.close()

        async def execute(req, step, **kwargs):
            demands.append((req.version, eyes._priority_epoch, eyes._priority_target))

        pipe.language_stream.produce = produce
        pipe._execute_step = execute
        req = pipe.submit("synthetic navigation")
        await pipe.finish()
        assert req.status == "complete"
        assert demands == [(req.version, req.version, TARGET)]
        assert eyes._priority_target is None

    asyncio.run(run())


def test_priority_flood_respects_min_interval_while_llm_active():
    async def run():
        feed = LatestFeed()
        m = mode(paced_interval=0.15, priority_min_interval=0.025)
        from tools.duplex_stream_priority_probe import ObservedEyes

        eyes = ObservedEyes(feed, PixelReader(0), m)
        async with eyes:
            try:
                feed.push(1, image_for(20))
                await eyes.get(0)
                eyes.set_priority_target(1, TARGET)
                eyes.set_llm_active(True)
                for k in range(2, 30):
                    feed.push(k, image_for(20 + k))
                    await asyncio.sleep(0.002)
                # Closing the feed on a wall-clock delay can cancel an encode
                # before the event loop publishes it on a busy host.
                await until(lambda: eyes.latest.source_seq == 29)
            finally:
                feed.close()
        calls = [o for _, o in eyes.readiness if not o.cached]
        assert len(calls) >= 2
        assert all(
            b.start - a.end >= m.priority_min_interval
            for a, b in itertools.pairwise(calls)
        )
        assert feed.max_waiters == 1 and feed.waiters == 0

    asyncio.run(run())


@pytest.mark.parametrize("priority", [False, True])
def test_preemption_retains_llm_active_until_actual_fake_decode_finishes(priority):
    entered, release = Event(), Event()

    class FakeQwen:
        def generate_stream_json(self, prompt, max_tokens, prefix, cancelled):
            entered.set()
            # Model stub deliberately doesn't exit immediately on preemption.
            if not release.wait(2):
                raise TimeoutError("fake decode release missing")
            return "-", 1

    async def run():
        m = replace(MODES["duplex_full"], priority_vision=priority)
        eyes = DuplexEyes(LatestFeed(), PixelReader(0), m)
        pipe = DuplexPipeline(FakeQwen(), eyes, None, m)
        old = pipe.submit("synthetic navigation")
        try:
            await until(entered.is_set)
            assert eyes.llm_active.is_set() and not old.done.is_set()
            stop = pipe.submit("\u505c")  # explicit hard stop, no new model call
            assert old.cancel.is_set() and eyes.llm_active.is_set()
            eyes._wake_event.clear()
            release.set()
            await pipe.finish()
            assert not eyes.llm_active.is_set() and eyes._wake_event.is_set()
            assert old.status == "cancelled" and stop.status == "stopped"
        finally:
            release.set()

    asyncio.run(run())


def test_passive_feed_fault_while_pacing_is_not_hidden_as_eof_or_cache():
    class FaultFeed(LatestFeed):
        async def get(self, seq=0):
            f = await super().get(seq)
            if f.seq == 3:
                raise RuntimeError("synthetic latched feed fault")
            return f

    async def run():
        feed = FaultFeed()
        eyes = DuplexEyes(feed, PixelReader(0), mode(paced_interval=0.30))
        with pytest.raises(RuntimeError, match="latched feed fault"):
            async with eyes:
                try:
                    feed.push(1, image_for(20))
                    await eyes.get(0)
                    eyes.set_llm_active(True)
                    feed.push(2, image_for(20, decoration=192))
                    await until(lambda: eyes.paced_waits and feed.waiters == 1)
                    feed.push(3, image_for(21, decoration=192))
                    await until(lambda: eyes.worker.done())
                    assert eyes.latest.source_seq == 1
                    with pytest.raises(RuntimeError, match="latched feed fault"):
                        await eyes.get(0)
                finally:
                    feed.close()
        assert feed.waiters == 0 and feed.max_waiters == 1

    asyncio.run(run())


def test_latched_feed_fault_survives_simultaneous_llm_wake_and_get_rejects_old():
    async def run():
        feed = LatestFeed()
        eyes = DuplexEyes(feed, PixelReader(0), mode(paced_interval=0.30))
        with pytest.raises(
            RuntimeError, match="Continuous passive feed fault"
        ) as caught:
            async with eyes:
                try:
                    feed.push(1, image_for(20))
                    await eyes.get(0)
                    eyes.set_llm_active(True)
                    feed.push(2, image_for(20, decoration=192))
                    await until(lambda: eyes.paced_waits and feed.waiters == 1)
                    # Both waiters wake in the same event-loop turn; there is no
                    # valid latest frame to return after the capture fault.
                    feed.fail(RuntimeError("synthetic latched capture fault"))
                    eyes.set_llm_active(False)
                    await until(lambda: eyes.worker.done())
                    assert eyes.latest.source_seq == 1
                    with pytest.raises(
                        RuntimeError, match="Continuous passive feed fault"
                    ):
                        await eyes.get(0)
                finally:
                    feed.close()
        assert "synthetic latched capture fault" in str(caught.value.__cause__)
        assert feed.waiters == 0

    asyncio.run(run())


@pytest.mark.parametrize("priority", [False, True])
def test_latched_feed_fault_during_encoder_not_published(priority):
    entered, release = Event(), Event()

    class Reader(PixelReader):
        def see(self, image):
            v = super().see(image)
            if v.value == 21:
                entered.set()
                if not release.wait(2):
                    raise TimeoutError("blocked fake encoder")
            return v

    async def run():
        feed = LatestFeed()
        eyes = DuplexEyes(
            feed, Reader(0), replace(MODES["duplex_full"], priority_vision=priority)
        )
        with pytest.raises(RuntimeError, match="Continuous passive feed fault"):
            async with eyes:
                try:
                    feed.push(1, image_for(20))
                    await eyes.get(0)
                    eyes.set_priority_target(1, TARGET)
                    feed.push(2, image_for(21, decoration=0 if priority else 155))
                    await until(entered.is_set)
                    feed.fail(RuntimeError("synthetic failure during inference"))
                    release.set()
                    await until(lambda: eyes.worker.done())
                    assert eyes.latest.source_seq == 1
                    with pytest.raises(
                        RuntimeError, match="Continuous passive feed fault"
                    ):
                        await eyes.get(0)
                finally:
                    release.set()
                    feed.close()
        assert feed.waiters == 0

    asyncio.run(run())


@pytest.mark.parametrize("priority", [False, True])
def test_encoder_eof_is_fault_not_passive_feed_closure(priority):
    class Broken:
        def see(self, image):
            raise EOFError("synthetic encoder EOF fault")

    async def run():
        feed = LatestFeed()
        m = replace(MODES["duplex_full"], priority_vision=priority)
        eyes = DuplexEyes(feed, Broken(), m)
        with pytest.raises(EOFError, match="encoder EOF"):
            async with eyes:
                try:
                    feed.push(1, image_for(20))
                    await until(lambda: eyes.worker.done())
                finally:
                    feed.close()
        assert eyes.latest is None and feed.waiters == 0

    asyncio.run(run())


@pytest.mark.parametrize("priority", [False, True])
def test_cancelled_async_language_worker_does_not_release_live_qwen_lock(priority):
    from threading import Lock

    from openskydive.duplex.runtime import Request
    from openskydive.duplex.streams import GoalBuffer, LanguageStream

    entered_a, entered_b, release_a, release_b = Event(), Event(), Event(), Event()

    class BlockingQwen:
        def __init__(self):
            self.lock = Lock()
            self.calls = self.active = self.max_active = 0

        def generate_stream_json(self, prompt, max_tokens, prefix, cancelled):
            with self.lock:
                self.calls += 1
                i = self.calls
                self.active += 1
                self.max_active = max(self.max_active, self.active)
            entered, release = (
                (entered_a, release_a) if i == 1 else (entered_b, release_b)
            )
            entered.set()
            try:
                if not release.wait(2):
                    raise TimeoutError("synthetic thread release missing")
                return "-", 1
            finally:
                with self.lock:
                    self.active -= 1

    async def run():
        m = replace(MODES["duplex_full"], priority_vision=priority)
        eyes = DuplexEyes(LatestFeed(), PixelReader(0), m)
        qwen = BlockingQwen()
        lang = LanguageStream(qwen, mode=m, eyes=eyes)
        a, b = (
            Request(1, "first synthetic request"),
            Request(2, "second synthetic request"),
        )
        bufa, bufb = GoalBuffer(1), GoalBuffer(2)
        task_a = asyncio.create_task(lang.produce(a, bufa))
        task_b = None
        try:
            await until(entered_a.is_set)
            assert eyes.llm_active.is_set() and lang._lock.locked()
            task_a.cancel()
            await until(a.cancel.is_set)
            assert not task_a.done() and eyes.llm_active.is_set()
            task_b = asyncio.create_task(lang.produce(b, bufb))
            await asyncio.sleep(0)
            task_a.cancel()  # repeated cancel still must drain the first thread
            await asyncio.sleep(0)
            assert (
                not entered_b.is_set()
                and lang._lock.locked()
                and eyes.llm_active.is_set()
            )
            release_a.set()
            with pytest.raises(asyncio.CancelledError):
                await task_a
            await until(entered_b.is_set)
            assert eyes.llm_active.is_set() and qwen.max_active == 1
            release_b.set()
            await task_b
            assert not eyes.llm_active.is_set() and eyes._wake_event.is_set()
            assert qwen.max_active == 1 and bufa.closed and not bufa.items
        finally:
            release_a.set()
            release_b.set()
            await asyncio.gather(
                *(t for t in (task_a, task_b) if t is not None), return_exceptions=True
            )

    asyncio.run(run())


@pytest.mark.parametrize("fault_type", [EOFError, RuntimeError])
@pytest.mark.parametrize("priority", [False, True])
def test_late_encoder_fault_rejects_even_old_boundary_and_preserves_error(
    fault_type, priority
):
    class BrokenAfterFirst(PixelReader):
        def see(self, image):
            v = super().see(image)
            if v.value == 21:
                raise fault_type("late encoder fault")
            return v

    async def run():
        feed = LatestFeed()
        eyes = DuplexEyes(
            feed,
            BrokenAfterFirst(0),
            replace(MODES["duplex_full"], priority_vision=priority),
        )
        with pytest.raises(fault_type, match="late encoder fault"):
            async with eyes:
                try:
                    feed.push(1, image_for(20))
                    assert (await eyes.get(0)).view.value == 20
                    eyes.set_priority_target(1, TARGET)
                    feed.push(2, image_for(21, decoration=0 if priority else 155))
                    await until(lambda: eyes.worker.done())
                    assert eyes.latest.source_seq == 1 and feed.latest.seq == 2
                    # No native capture latch: worker health itself must win.
                    assert feed._error is None
                    for boundary in (0.0, now()):
                        with pytest.raises(fault_type, match="late encoder fault"):
                            await eyes.get(boundary)
                finally:
                    feed.close()
        assert feed.waiters == 0

    asyncio.run(run())


@pytest.mark.parametrize("priority", [False, True])
def test_normal_feed_close_or_producer_closing_rejects_old_cache(priority):
    async def run():
        feed = LatestFeed()
        eyes = DuplexEyes(
            feed,
            PixelReader(0),
            replace(MODES["duplex_full"], priority_vision=priority),
        )
        async with eyes:
            feed.push(1, image_for(20))
            assert (await eyes.get(0)).view.value == 20
            eyes.closing = True
            eyes._wake_event.set()
            with pytest.raises(EOFError, match="closing|stopped"):
                await eyes.get(0)
            feed.close()
            await until(lambda: eyes.worker.done())
            with pytest.raises(EOFError, match="stopped"):
                await eyes.get(0)
        assert feed.waiters == 0

    asyncio.run(run())


def test_paired_fake_actual_producer_same_schedule():
    report = asyncio.run(paired_report())
    a, b = report["baseline"], report["candidate"]
    assert a["changes"] == b["changes"] == 10
    # A real wall-clock fake schedule can coalesce differently on a busy host.
    # Causal logic is gated by the event-driven tests above; the paired run
    # reports performance descriptively and tests only evidence accounting.
    for arm in (a, b):
        assert arm["detected"] + arm["missed_persistent_changes"] == arm["changes"]
        assert (
            arm["fake_encoder_calls"] + arm["cached_observations"]
            == arm["published_observations"]
        )
        assert len(arm["changes_detail"]) == arm["changes"]
        assert (
            sum(x["ready_latency_ms"] is not None for x in arm["changes_detail"])
            == arm["detected"]
        )
        for item in arm["changes_detail"]:
            if item["ready_latency_ms"] is not None:
                assert item["ready_latency_ms"] >= 0
                assert item["matched_source_seq"] >= item["source_release_seq"]
                assert item["matched_source_age_ms"] >= 0
            else:
                assert (
                    item["matched_source_seq"] is None
                    and item["matched_source_age_ms"] is None
                )
    assert a["remaining_passive_waiters"] == b["remaining_passive_waiters"] == 0
    assert a["max_passive_waiters"] == b["max_passive_waiters"] == 1


@pytest.mark.parametrize("priority", [False, True])
def test_idle_feed_closes_without_another_frame(priority):
    async def run():
        feed = LatestFeed()
        async with asyncio.timeout(2):
            async with DuplexEyes(
                feed,
                PixelReader(0),
                replace(MODES["duplex_full"], priority_vision=priority),
            ) as eyes:
                await until(lambda: feed.waiters == 1)
            assert eyes.worker.done() and feed.waiters == 0

    asyncio.run(run())
