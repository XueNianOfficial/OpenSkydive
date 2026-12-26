"""Exercise the real input loop and race boundaries without weights or a desktop."""

import asyncio
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np
import pytest
import torch

from openskydive.atlas.__main__ import run_commands
from openskydive.atlas.actions import ActionExecutor
from openskydive.atlas.agent import Proposal, Unresolved
from openskydive.atlas.model import Update
from openskydive.atlas.runtime import Session
from openskydive.atlas.semantic import split_instruction
from openskydive.studio import capture


@pytest.fixture
def session(monkeypatch):
    monkeypatch.setattr(Update, "load", lambda: lambda _: torch.tensor(9.0))
    frame = SimpleNamespace(rgb=np.zeros((5, 5, 3), np.uint8), seq=1, ms=1)
    env = SimpleNamespace(
        observe=AsyncMock(return_value=frame),
        click=AsyncMock(),
        cancel_active=AsyncMock(),
    )
    run = Session(env, None)
    run.agent.propose = lambda rgb, slow: Proposal(
        run.agent.epoch, run.agent.pending[0], False, [2, 2], torch.ones(96), {}
    )
    return run


@pytest.mark.parametrize(
    "note",
    [
        "请记住刚才打开的工具，以后设为常用。",
        "不要把刚才打开的工具设为常用",
        "把刚打开的工具替换成新的常用项。",
    ],
)
def test_reference_is_not_a_click(note):
    assert split_instruction(note) == ("", note)


def test_mixed_request_cannot_silently_drop_later_steps():
    with pytest.raises(ValueError):
        split_instruction("打开相机并设为常用，然后打开主页")
    with pytest.raises(ValueError):
        split_instruction("@")


def test_stop_during_memory_encoding_cannot_overwrite(session):
    session.agent.last = torch.ones(96)
    started = threading.Event()
    stopped = threading.Event()

    def encode(lines):
        started.set()
        assert stopped.wait(3)
        return [torch.zeros(1)]

    async def lines():
        yield "@请设为常用"
        assert await asyncio.to_thread(started.wait, 2)
        yield "停"
        stopped.set()

    asyncio.run(
        run_commands(session, SimpleNamespace(text=encode), lines(), interactive=True)
    )
    assert not session.agent.memory.items
    session.env.click.assert_not_awaited()


def test_action_and_memory_routing(session):
    calls = []

    def plan(lines, cancel_check):
        calls.extend(lines)
        return ["相机" if lines[0] == "打开相机" else "-"]

    q = SimpleNamespace(generate=plan, text=lambda _: [torch.zeros(1)])

    async def lines():
        yield "打开相机并设为常用"
        yield "记住刚才打开的工具"
        yield "打开天气并设为常用"

    asyncio.run(run_commands(session, q, lines()))
    assert calls == ["打开相机", "打开天气"]
    assert session.env.click.await_count == 1
    assert len([e for e in session.events if e["type"] == "memory"]) == 2
    assert not any(e["type"] == "pause" for e in session.events)


def test_stop_while_planning_suppresses_late_result(session):
    started = threading.Event()
    stopped = threading.Event()

    def plan(lines, cancel_check):
        if lines == ["打开相机"]:
            started.set()
            assert stopped.wait(3)
            assert cancel_check()
            return ["相机"]
        return ["邮件"]

    async def lines():
        yield "打开相机"
        assert await asyncio.to_thread(started.wait, 2)
        yield "停"
        stopped.set()
        yield "打开邮件"

    asyncio.run(
        run_commands(session, SimpleNamespace(generate=plan), lines(), interactive=True)
    )
    assert [r["raw"] for r in session.history] == ["邮件"]
    assert len([e for e in session.events if e["type"] == "preempt"]) == 3


@pytest.mark.parametrize("stage", ["observe", "click"])
def test_preempt_during_io_never_commits_old_action(session, stage):
    async def exercise():
        started = asyncio.Event()
        resume = asyncio.Event()

        async def wait_for_stop(*args):
            started.set()
            await resume.wait()
            return SimpleNamespace(rgb=None, seq=1, ms=0)

        setattr(session.env, stage, wait_for_stop)
        session.install("first", "相机")
        action = asyncio.create_task(session.one())
        await asyncio.wait_for(started.wait(), 1)
        stop = asyncio.create_task(session.preempt("停"))
        await asyncio.sleep(0)
        resume.set()
        await asyncio.gather(action, stop)
        assert session.agent.last is None
        assert not session.agent.pending
        if stage == "observe":
            session.env.click.assert_not_awaited()
        else:
            assert session.history[0]["preempted_after_dispatch"]
            assert session.history[0]["prompt"] == "first"

    asyncio.run(exercise())


def test_verification_failure_does_not_repeat_or_commit(session):
    session.verify = True
    session.install("first", "相机|邮件")
    with pytest.raises(Unresolved, match="no visual change"):
        asyncio.run(session.finish())
    session.env.click.assert_awaited_once()
    assert session.history[0]["verified"] is False
    assert session.agent.last is None
    assert session.agent.pending == ""


def test_drag_cancellation_releases_pointer():
    mouse = AsyncMock()
    mouse.move.side_effect = [None, asyncio.CancelledError()]
    keyboard = AsyncMock()
    executor = ActionExecutor(SimpleNamespace(mouse=mouse, keyboard=keyboard))
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(executor.drag((0, 0), (50, 50)))
    mouse.up.assert_awaited_once()
    keyboard.press.assert_awaited_once_with("Escape")
    assert not executor.mouse_down


def test_screencast_late_decode_cannot_replace_new_frame(monkeypatch):
    resume = threading.Event()

    def decode(i):
        if i == 1:
            assert resume.wait(2)
        return np.full((1, 1, 3), i, np.uint8)

    monkeypatch.setattr(capture, "decode", decode)
    handlers = {}
    client = SimpleNamespace(
        on=handlers.__setitem__,
        send=AsyncMock(),
        remove_listener=lambda name, fn: handlers.pop(name),
    )

    async def exercise():
        async with capture.screencast_feed(client) as feed:
            for i in (1, 2):
                handlers["Page.screencastFrame"]({"data": i, "sessionId": i})
            assert (await feed.get(timeout=1)).seq == 2
            resume.set()
            while client.send.await_count < 3:
                await asyncio.sleep(0.001)
            assert feed.latest.seq == 2
        assert not handlers
        with pytest.raises(EOFError):
            await feed.get(seq=2)

    asyncio.run(asyncio.wait_for(exercise(), 4))
