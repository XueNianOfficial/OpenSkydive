"""Public synthetic CPU receipts. Times in the journal are not measured latency."""

import asyncio
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch

from openskydive.recall import COMMANDS
from openskydive.recall.receipt_lane_probe import Episode, SlowGate, run_burst, until
from openskydive.relay import CLASSES


def test_same_final_bookmark_with_bounded_physical_work():
    async def run():
        asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(max_workers=8))
        eager = await run_burst(False)
        bounded = await run_burst(True)
        for result in (eager, bounded):
            assert result["committed"] == 1
            assert result["obsolete"] == 7
            assert result["final_query_correct"]
            assert result["remaining_live"] == 0
        assert (eager["physical_candidates"], eager["peak_live"]) == (8, 8)
        assert (bounded["physical_candidates"], bounded["peak_live"]) == (2, 1)
    asyncio.run(run())


async def running_two(gate=None):
    e = Episode(True, gate)
    first_ticket = e.add()
    first = asyncio.create_task(e.memory.consume(first_ticket,e.journal))
    await until(lambda: e.gate.started == 1)
    second_ticket = e.add()
    second = asyncio.create_task(e.memory.consume(second_ticket,e.journal))
    await until(lambda: e.memory._lane.waiter is not None)
    assert await e.memory.consume(second_ticket,e.journal) == "obsolete"
    return e, first, second, second_ticket


@pytest.mark.parametrize(("change","reason"), [
    ("invalidated","expired"),("truncated","comparison"),
    ("wrong_goal","foreground"),("new_boundary","superseded_action"),
])
def test_wait_revalidates_current_journal_before_starting_thread(change, reason):
    async def run():
        e, first, second, _ = await running_two()
        try:
            if change == "invalidated":
                e.journal["requests"][-1]["invalidated_at"] = e.now
            elif change == "truncated":
                e.journal["receipts"].pop()
            elif change == "wrong_goal":
                e.journal["readings"][-1]["scores"] = [0] * (CLASSES-1)
            else:
                e.journal["boundaries"].append({"at":e.now})
        finally:
            e.gate.release.set()
        assert await first == "obsolete"
        assert await second == reason
        assert e.gate.started == 1 and e.memory.session.tick == 0
    asyncio.run(run())


def test_cancelled_caller_does_not_release_physical_slot():
    async def run():
        e, first, second, _ = await running_two()
        try:
            first.cancel()
            with pytest.raises(asyncio.CancelledError):
                await first
            assert not second.done()
            assert (e.gate.live, e.gate.started) == (1,1)
        finally:
            e.gate.release.set()
        assert await second == "committed"
        assert (e.gate.peak,e.gate.started) == (1,2)
        assert e.memory.session.tick == 1
    asyncio.run(run())


def test_cancelled_waiter_leaves_active_job_and_allows_newest():
    async def run():
        e, first, second, old = await running_two()
        try:
            second.cancel()
            with pytest.raises(asyncio.CancelledError):
                await second
            assert e.memory._lane.waiter is None
            assert await e.memory.consume(old,e.journal) == "obsolete"
            third = asyncio.create_task(e.memory.consume(e.add(),e.journal))
            await until(lambda: e.memory._lane.waiter is not None)
        finally:
            e.gate.release.set()
        assert await first == "obsolete"
        assert await third == "committed"
        assert (e.gate.peak,e.gate.started) == (1,2)
    asyncio.run(run())


def test_close_waits_for_physical_end_does_not_write():
    async def run():
        e, first, second, _ = await running_two()
        try:
            close = asyncio.create_task(e.memory.close_staging())
            await until(second.done)
            assert await second == "obsolete"
            assert not close.done() and e.gate.live == 1
            assert await e.memory.consume(e.add(),e.journal) == "obsolete"
        finally:
            e.gate.release.set()
        assert await first == "obsolete"
        await close
        assert e.memory.session.tick == 0 and e.gate.started == 1 and e.gate.live == 0
    asyncio.run(run())


@pytest.mark.parametrize("cancel_close,broken", [(True, False), (True, True), (False, True)])
def test_close_drains_abandoned_job_before_cancellation_or_failure(cancel_close, broken):
    failure = RuntimeError("staging failed during close")

    class Gate(SlowGate):
        def __call__(self, scores):
            result = super().__call__(scores)
            if broken:
                raise failure
            return result

    async def run():
        e = Episode(True, Gate())
        caller = asyncio.create_task(e.memory.consume(e.add(), e.journal))
        try:
            await until(lambda: e.gate.live == 1)
            caller.cancel()
            with pytest.raises(asyncio.CancelledError):
                await caller
            close = asyncio.create_task(e.memory.close_staging())
            await until(lambda: e.memory._lane.closed)
            if cancel_close:
                for reason in ("first cancellation", "second cancellation"):
                    assert close.cancel(reason)
                    await asyncio.sleep(0)
                    assert not close.done() and e.memory._lane.busy
            assert e.gate.live == 1
            assert await e.memory.consume(e.add(), e.journal) == "obsolete"
        finally:
            e.gate.release.set()
        if cancel_close:
            with pytest.raises(asyncio.CancelledError, match="first cancellation") as err:
                await close
            assert err.value.__cause__ is (failure if broken else None)
        else:
            with pytest.raises(RuntimeError) as err:
                await close
            assert err.value is failure
        assert (e.gate.live, e.gate.started, e.memory.session.tick) == (0, 1, 0)
        await e.memory.close_staging()

    asyncio.run(run())


def test_explicit_command_cancels_waiter_without_needing_thread():
    async def run():
        e, first, second, _ = await running_two()
        try:
            e.memory.command(torch.zeros(CLASSES-1),COMMANDS[3])
            await until(second.done)
            assert await second == "obsolete"
            assert e.gate.live == 1
        finally:
            e.gate.release.set()
        assert await first == "obsolete"
        assert e.gate.started == 1 and e.memory.session.tick == 1
    asyncio.run(run())


def test_abandoned_fault_is_drained_and_latest_can_run():
    class BrokenFirst(SlowGate):
        def __call__(self, scores):
            value = super().__call__(scores)
            if self.started == 1:
                raise RuntimeError("first synthetic job failed")
            return value
    async def run():
        e = Episode(True, BrokenFirst())
        first = asyncio.create_task(e.memory.consume(e.add(),e.journal))
        await until(lambda: e.gate.started == 1)
        try:
            first.cancel()
            with pytest.raises(asyncio.CancelledError):
                await first
            second = asyncio.create_task(e.memory.consume(e.add(),e.journal))
            await until(lambda: e.memory._lane.waiter is not None)
        finally:
            e.gate.release.set()
        assert await second == "committed"
        await e.memory.close_staging()
        assert (e.gate.peak,e.gate.started) == (1,2)
    asyncio.run(run())

def test_truncated_at_arrival_cannot_heal_while_waiting():
    async def run():
        e = Episode(True)
        first = asyncio.create_task(e.memory.consume(e.add(), e.journal))
        await until(lambda: e.gate.started == 1)
        try:
            ticket = e.add()
            receipt = e.journal["receipts"].pop()
            assert await e.memory.consume(ticket, e.journal) == "comparison"
            e.journal["receipts"].append(receipt)
            assert await e.memory.consume(ticket, e.journal) == "obsolete"
        finally:
            e.gate.release.set()
        assert await first == "obsolete"
        assert e.gate.started == 1 and e.memory.session.tick == 0
    asyncio.run(run())


def test_observation_changed_while_waiting_does_not_start_worker():
    async def run():
        e, first, second, _ = await running_two()
        try:
            e.journal["readings"][-1]["scores"][0] = 0.2
        finally:
            e.gate.release.set()
        assert await first == "obsolete"
        assert await second == "changed_observation"
        assert e.gate.started == 1 and e.memory.session.tick == 0
    asyncio.run(run())


@pytest.mark.parametrize(
    ("cancel_receipt_owner", "fault"),
    [(False, False), (False, True), (True, False), (True, True)],
)
def test_concurrent_close_owners_drain_before_shared_resource_reuse(
    cancel_receipt_owner, fault
):
    failure = RuntimeError("synthetic worker failure during close")

    class ClosingGate(SlowGate):
        def __call__(self, scores):
            value = super().__call__(scores)
            if self.started == 1 and fault:
                raise failure
            return value

    async def run():
        e, first, second, _ = await running_two(ClosingGate())
        close = other_close = None
        try:
            close = asyncio.create_task(e.memory.close_staging())
            await until(second.done)
            assert await second == "obsolete"
            if cancel_receipt_owner:
                first.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await first
            else:
                assert not first.done()
            for reason in (
                "first close cancellation",
                "second cancellation",
                "third cancellation",
            ):
                assert close.cancel(reason)
                await asyncio.sleep(0)
                assert not close.done()
                assert e.gate.live == 1 and e.memory._lane.busy

            # A second close owner waits the same physical candidate. The
            # fenced lane cannot admit a new receipt or publish the old one.
            other_close = asyncio.create_task(e.memory.close_staging())
            await asyncio.sleep(0)
            assert not other_close.done()
            assert await e.memory.consume(e.add(), e.journal) == "obsolete"
            assert e.gate.started == 1 and e.memory.session.tick == 0

            e.gate.release.set()
            # Follow reviewed main's contract: first cancellation wins, with
            # worker failure chained; an uncancelled close reports the failure.
            with pytest.raises(
                asyncio.CancelledError, match="first close cancellation"
            ) as err:
                await close
            assert err.value.__cause__ is (failure if fault else None)
            if fault:
                with pytest.raises(RuntimeError) as err:
                    await other_close
                assert err.value is failure
            else:
                await other_close

            if cancel_receipt_owner:
                assert first.cancelled()
            elif fault:
                with pytest.raises(RuntimeError) as err:
                    await first
                assert err.value is failure
            else:
                assert await first == "obsolete"
            assert e.gate.live == 0 and not e.memory._lane.busy
            assert e.memory.session.tick == 0
            await e.memory.close_staging()  # replaying completed close is benign

            # Reuse the same synthetic resource only after both close owners
            # can return; the fresh memory must not overlap the old worker.
            fresh = Episode(True, e.gate)
            assert await fresh.memory.consume(fresh.add(), fresh.journal) == "committed"
            await fresh.memory.close_staging()
            assert (e.gate.started, e.gate.peak, e.gate.live) == (2, 1, 0)
            assert e.memory.session.tick == 0 and fresh.memory.session.tick == 1
        finally:
            e.gate.release.set()
            tasks = [t for t in (first, second, close, other_close) if t is not None]
            await asyncio.gather(*tasks, return_exceptions=True)

    asyncio.run(run())


def test_default_close_staging_does_not_change_eager_receipt_semantics():
    async def run():
        e = Episode(False)
        task = asyncio.create_task(e.memory.consume(e.add(), e.journal))
        try:
            await until(lambda: e.gate.started == 1)
            await e.memory.close_staging()  # no-op for the unbounded default
            assert e.gate.live == 1 and not task.done()
        finally:
            e.gate.release.set()
        assert await task == "committed"
        assert e.memory.session.tick == 1 and e.gate.live == 0

    asyncio.run(run())
