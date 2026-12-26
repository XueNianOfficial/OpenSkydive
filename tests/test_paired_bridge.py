"""CPU contracts for the isolated Relay adapter. No real model, browser or GPU."""

import asyncio
import threading
from collections import Counter
from itertools import pairwise
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from openskydive.duplex.streams import Mode
from openskydive.paired.bridge import MeasuredPipeline, ScheduledEyes, components
from openskydive.paired.cases import SUITES, arms_for, design, spec
from openskydive.paired.evidence import write
from openskydive.paired.hardware import Board
from openskydive.paired.record import BrowserLatest, Journal, Passive, Prediction
from openskydive.relay import APPS
from openskydive.relay.model import View
from openskydive.relay.runtime import MODES, Request
from openskydive.studio.capture import Latest


def prediction():
    scores, cells = torch.zeros(29), torch.zeros(29, dtype=torch.long)
    scores[[0, 12, 13]] = torch.tensor([0.91, 0.83, 0.99])
    cells[[0, 12, 13]] = torch.tensor([0, 539, 155])
    return Prediction(scores, cells)


def test_launcher_channel_is_never_the_foreground_or_oracle():
    view = prediction()
    assert view.xy_of("A") == (16, 16) == view.locate("A")[1]
    assert view.score_of("A") == pytest.approx(0.91)
    assert view.xy_of("page_flip") == (944, 560) == view.xy_of(">")
    assert view.locate("L") == ("page", view.xy_of(">"))
    for c in APPS:
        assert view.locate(c) == View(view.scores, view.cells).locate(c)
    for key in ("", "app_mail", "A,B", "AB", "30,90"):
        with pytest.raises(ValueError):
            view.xy_of(key)


def test_no_on_demand_feed_can_opt_into_passive_reads():
    with pytest.raises(TypeError):
        Passive(Latest(None))
    with pytest.raises(TypeError):
        Passive(SimpleNamespace(continuous=True))


def test_passive_waits_never_capture_and_reject_cached_frame_after_close():
    async def test():
        calls = []
        started = asyncio.Event()
        release = asyncio.Event()

        async def grab():
            calls.append(1)
            if len(calls) > 1:
                started.set()
                await release.wait()
            return np.zeros((32, 32, 3), np.uint8)

        async with Latest(grab) as source:
            feed = Passive(source)
            await started.wait()
            for _ in range(4):
                assert (await feed.get()).seq == 1
            waiter = asyncio.create_task(feed.get(seq=1))
            await asyncio.sleep(0)
            waiter.cancel()
            await asyncio.gather(waiter, return_exceptions=True)
            assert len(calls) == 2 and not source.worker.done()
            release.set()
        assert source.latest is not None
        with pytest.raises(RuntimeError):
            await feed.get()

    asyncio.run(asyncio.wait_for(test(), 3))


def test_passive_fault_supersedes_eligible_cache():
    async def test():
        fail = asyncio.Event()
        first = True

        async def grab():
            nonlocal first
            if first:
                first = False
                return np.zeros((32, 32, 3), np.uint8)
            await fail.wait()
            raise OSError("injected")

        with pytest.raises(OSError, match="injected"):
            async with Latest(grab) as source:
                feed = Passive(source)
                assert (await feed.get()).seq == 1
                fail.set()
                await asyncio.wait([source.worker])
                assert isinstance(feed._error, OSError)
                with pytest.raises(RuntimeError):
                    await feed.get()

    asyncio.run(asyncio.wait_for(test(), 3))


class FakeVision:
    def see(self, _):
        return prediction()


def test_priority_real_producer_and_wait_refresh():
    async def test():
        journal = Journal()
        frames = asyncio.Queue()
        image = np.zeros((32, 32, 3), np.uint8)
        changed = image.copy()
        changed[16, 16, 0] = 1  # invisible to the normal delta gate
        async with BrowserLatest(frames.get, journal) as source:
            mode, eyes = components("priority", source, FakeVision(), journal)
            assert mode is MODES["parallel"]
            async with eyes:
                frames.put_nowait(image)
                await eyes.get(0)
                eyes.active(True)
                eyes.demand(1, "A")
                frames.put_nowait(changed)
                while eyes.priority_roi_encodes == 0 or eyes.gpu_calls < 2:
                    await asyncio.sleep(0)
                assert journal.readings[-1]["reason"] == "target_roi"
                eyes.demand(2, None)
                eyes.demand(1, "A")
                assert eyes._priority_target is None
                with pytest.raises(ValueError):
                    eyes.set_priority_target(2, "AB")
                eyes.active(False)
                frames.put_nowait(changed)
                waiting = asyncio.create_task(eyes.get(0, 2))
                while not journal.rejects:
                    await asyncio.sleep(0)
                assert not waiting.done()
                frames.put_nowait(changed)
                obs = await waiting
                assert obs.source_seq == 4 and obs.generation == 1
                assert journal.reads[-1]["source"] == 4
                action = {"version": 2, "issue": perf_counter()}
                eyes.mark(action, "issue")
                action["sent"] = perf_counter()
                eyes.mark(action, "sent")
                # The producer may already be awaiting a capture begun before 'sent'.
                frames.put_nowait(changed)
                frames.put_nowait(changed)
                obs = await eyes.get(action["sent"], seq=4)
                assert obs.source_start >= action["sent"] and obs.generation == 3
            with pytest.raises(EOFError):
                await eyes.get(0)
            frames.put_nowait(changed)

    asyncio.run(asyncio.wait_for(test(), 5))


def test_duplex_repeated_decode_cancellation_holds_model_lock_and_busy():
    async def test():
        entered, release, second = (threading.Event() for _ in range(3))

        def generate(prompt, limit, stop, cancel):
            if prompt == "old":
                entered.set()
                assert release.wait(2)
                assert cancel()
            else:
                second.set()
            return "邮件", 1

        model = SimpleNamespace(
            tok=SimpleNamespace(
                apply_chat_template=lambda msgs, **kw: msgs[-1]["content"]
            ),
            generate_stream_json=generate,
        )
        eyes = ScheduledEyes(None, None, Mode(priority_vision=True), journal=Journal())
        pipe = MeasuredPipeline(model, eyes, None, MODES["parallel"])
        old, new = Request(1, "old"), Request(2, "new")
        t1 = asyncio.create_task(pipe.language(old, old.text, asyncio.Queue()))
        assert await asyncio.to_thread(entered.wait, 1)
        t1.cancel()
        await asyncio.sleep(0)
        t1.cancel()
        t2 = asyncio.create_task(pipe.language(new, new.text, asyncio.Queue()))
        await asyncio.sleep(0)
        assert old.cancel.is_set() and eyes.llm_active.is_set()
        assert pipe.language_lock.locked() and not second.is_set()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await t1
        await t2
        assert not eyes.llm_active.is_set() and second.is_set() and new.raw == "邮件"

    asyncio.run(asyncio.wait_for(test(), 5))


def test_failed_parse_keeps_decoder_output():
    async def test():
        model = SimpleNamespace(
            tok=SimpleNamespace(apply_chat_template=lambda *a, **kw: "prompt"),
            generate_stream_json=lambda *args: ("邮件|错词", 6),
        )
        eyes = ScheduledEyes(None, None, Mode(priority_vision=True), journal=Journal())
        pipe = MeasuredPipeline(model, eyes, None, MODES["parallel"])
        req = pipe.submit("打开邮件")
        await pipe.finish()
        assert req.status == "failed" and req.error
        assert not pipe.actions and eyes.journal.decoding[0]["raw"] == "邮件|错词"

    asyncio.run(test())


@pytest.mark.parametrize("suite", SUITES)
def test_balanced_order_and_frozen_cases(suite):
    order = design(suite, 4)
    assert len({r["run"] for r in order}) == len(order) == len(SUITES[suite]) * 16
    for index in SUITES[suite]:
        rows = [r for r in order if r["case"] == index]
        case, seed, flipped = spec(index)
        assert set(case.visits) <= set(APPS)
        assert all(r["seed"] == seed and r["flipped"] == flipped for r in rows)
        assert all(r["task"] == rows[0]["task"] for r in rows)
        assert len({(i % 4, r["mode"]) for i, r in enumerate(rows)}) == 16
        pairs = Counter(
            (a["mode"], b["mode"])
            for a, b in pairwise(rows)
            if a["round"] == b["round"]
        )
        assert len(pairs) == 12 and set(pairs.values()) == {1}
        assert {r["mode"] for r in rows} == set(arms_for(suite))


def test_no_overwrite_and_gpu_pressure_columns(tmp_path):
    f = tmp_path / "existing.json"
    write(f, {"run": 1})
    with pytest.raises(FileExistsError):
        write(f, {"run": 2})
    assert not Board.under_pressure((0, 5, 3100, 29000, 50, 60))
    assert Board.under_pressure((0, 5, 25000, 7100, 50, 60))
    assert Board.under_pressure((0, 5, 3100, 29000, 86, 60))
