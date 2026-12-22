import asyncio
from time import perf_counter

import numpy as np
import pytest
import torch

from openskydive.studio import VARIANTS
from openskydive.studio.arena import Device, grade
from openskydive.studio.capture import Latest
from openskydive.studio.language import chunks
from openskydive.studio.policy import WIDTH, Core, State, embedding, features
from openskydive.studio.vision import propose


def test_latest_rejects_frames_started_before_barrier():
    async def check():
        gate = asyncio.Queue()
        entered = asyncio.Event()

        async def grab():
            entered.set()
            return np.full((1, 1, 3), await gate.get(), np.uint8)

        async with Latest(grab, 0.002) as feed:
            await entered.wait()
            boundary = perf_counter()
            gate.put_nowait(1)
            gate.put_nowait(2)
            f = await feed.get(after=boundary)
            assert f.seq == 2 and not f.rgb.flags.writeable
            gate.put_nowait(3)

    asyncio.run(check())


def test_failed_capture_wakes_waiter():
    async def bad():
        raise OSError("lost")

    async def check():
        async with Latest(bad) as feed:
            await feed.get()

    with pytest.raises(OSError, match="lost"):
        asyncio.run(check())


@pytest.mark.parametrize("kind", VARIANTS)
def test_temporal_cache_is_causal_and_matches_batch(kind):
    net = Core(kind).eval()
    x = torch.randn(2, 11, WIDTH)
    with torch.inference_mode():
        ops, hue, _ = net(x)
        state = None
        for i in range(x.size(1)):
            a, b, state = net(x[:, i : i + 1], state)
            torch.testing.assert_close(a[:, 0], ops[:, i], atol=2e-5, rtol=2e-5)
            torch.testing.assert_close(b[:, 0], hue[:, i], atol=2e-5, rtol=2e-5)


def test_overwrite_supersedes_only_same_visual_identity():
    state = State(Core("gru"))
    for label, color in [("Q1", [0.0, 1.0]), ("Q2", [1.0, 0.0]), ("Q1", [0.0, -1.0])]:
        v = features(
            "store", None, 0, 0, False, False, embedding(label), torch.tensor(color)
        )
        state.advance(v, store=True)
    assert state.tick == 3 and len(state.records) == 2
    assert state.records[0][1].tolist() == [1.0, 0.0]
    assert state.records[1][1].tolist() == [0.0, -1.0]
    assert not torch.equal(embedding("07"), embedding("7"))


def test_proposals_have_no_required_label_or_position():
    screen = np.zeros((200, 300, 3), np.uint8)
    screen[70:130, 150:219] = [205, 20, 20]
    assert len(list(propose(screen))) == 1
    screen[15:55, 15:65] = [10, 160, 15]
    items = list(propose(screen))
    assert len(items) == 2 and all(not r[2] for r in items)
    assert {tuple(r[0]) for r in items} == {(150, 70, 69, 60), (15, 15, 50, 40)}


def test_keeps_instruction_tokens_separate():
    assert chunks("别点A1，按住Shift选择K2") == ("别点@，按住shift选择@", ["A1", "K2"])


def test_no_stale_regions_after_recolor_and_motion():
    screen = np.zeros((120, 200, 3), np.uint8)
    screen[5:60, 15:75] = [200, 25, 15]
    first = {}
    a = next(iter(propose(screen, {}, first)))
    moved = np.roll(screen, 40, axis=1)
    second = {}
    b = next(iter(propose(moved, first, second)))
    assert a[0][0] + 40 == b[0][0] and a[1] == b[1]
    moved[5:60, 55:115] = [20, 180, 20]
    c = next(iter(propose(moved, second, {})))
    assert c[0] == b[0] and c[1] != b[1]


def test_pressed_buttons_never_count_as_complete():
    assert not grade(
        "click", ["A"], {"active": True, "held": [], "clicks": [["A", False]]}
    )
    assert not grade(
        "click", ["A"], {"active": False, "held": ["Shift"], "clicks": [["A", False]]}
    )


def test_device_releases_all_inputs_and_rejects_out_of_range():
    calls = []

    class TestInput:
        async def down(self, key="mouse"):
            calls.append(("down", key))

        async def up(self, key="mouse"):
            calls.append(("up", key))

    class TestPage:
        mouse = keyboard = TestInput()

    async def check():
        device = Device(TestPage())
        await device.send(["key_down", "Shift"])
        await device.send(["down"])
        with pytest.raises(ValueError):
            await device.send(["move", -1, 0])
        await device.release()
        assert not device.down and not device.keys
        assert calls[-2:] == [("up", "mouse"), ("up", "Shift")]

    asyncio.run(check())
