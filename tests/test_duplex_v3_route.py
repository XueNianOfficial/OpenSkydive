"""Optional source-bound complete transport route; no native I/O."""

import asyncio
import time
from dataclasses import replace

import pytest

from openskydive.duplex.runtime import Request
from openskydive.duplex.streams import MODES, GoalBuffer, LanguageStream
from openskydive.duplex.v3_language_route import decode_complete_v3

PROMPT = "\u6253\u5f00\u8ba1\u7b97\u5668"


class Fake:
    tok = None

    def __init__(self, raw, n=5, delay=0):
        self.raw = raw
        self.n = n
        self.delay = delay

    def generate_stream_json(self, prompt, max_new_tokens, stop_fn, cancel_check):
        assert stop_fn is None
        if self.delay:
            time.sleep(self.delay)
        return self.raw, self.n


@pytest.mark.parametrize(
    "raw,n,status",
    [
        ("PLAN\nOPEN:CALC\nEND", 5, "ready"),
        ("PLAN\nOPEN:CALC", 5, "invalid"),
        ("PLAN\nOPEN:CALC\nEND\nOPEN:MAIL", 8, "invalid"),
        ("PLAN\nOPEN:MAIL\nEND", 5, "invalid"),
        ("PLAN\nOPEN:CALC\nEND", 96, "invalid"),
        ("ABSTAIN\nEND", 2, "abstain"),
        ("STOP\nEND", 2, "invalid"),
    ],
)
def test_v3_full_transport_gate(raw, n, status):
    out = decode_complete_v3(Fake(raw, n), PROMPT, lambda: False)
    assert out.status == status
    if status == "ready":
        assert out.steps[0][:2] == ("open", "calc")
    else:
        assert not out.steps


def test_v3_cancelled_transport_has_no_actions():
    out = decode_complete_v3(Fake("PLAN\nOPEN:CALC\nEND"), PROMPT, lambda: True)
    assert out.status == "cancelled" and not out.steps


def test_optional_route_no_prefix_emits_only_after_full_transport():
    async def check():
        mode = replace(MODES["duplex_full"], plan_protocol="v3_complete")
        req = Request(1, PROMPT)
        buf = GoalBuffer(1)
        task = asyncio.create_task(
            LanguageStream(Fake("PLAN\nOPEN:CALC\nEND", delay=0.05), mode=mode).produce(
                req, buf
            )
        )
        await asyncio.sleep(0.01)
        assert not buf.items and not task.done()
        await task
        assert req.planner_route == "qwen_v3_complete"
        assert [s.target for s in buf.items] == ["calc"]
        assert MODES["duplex_full"].plan_protocol == "v2_stream"

    asyncio.run(check())


def test_optional_route_cancel_while_decode_discards_completed_output():
    async def check():
        mode = replace(MODES["duplex_full"], plan_protocol="v3_complete")
        req = Request(2, PROMPT)
        buf = GoalBuffer(2)
        task = asyncio.create_task(
            LanguageStream(Fake("PLAN\nOPEN:CALC\nEND", delay=0.05), mode=mode).produce(
                req, buf
            )
        )
        await asyncio.sleep(0.01)
        req.cancel.set()
        await task
        assert not buf.items

    asyncio.run(check())


def test_v3_complete_multi_line_is_canonicalized_only_after_end():
    prompt = "\u5148\u6253\u5f00\u8ba1\u7b97\u5668\uff0c\u518d\u6253\u5f00\u65e5\u5386"
    ready = decode_complete_v3(
        Fake("PLAN\nOPEN:CALC \n OPEN:CALENDAR\nEND"), prompt, lambda: False
    )
    assert ready.status == "ready" and [x[1] for x in ready.steps] == [
        "calc",
        "calendar",
    ]
    for malformed in (
        "PLAN\nOPEN:CALC\nEND\nOPEN:CALENDAR",
        "PLAN\nOPEN:CALC,OPEN:CALENDAR\nEND",
        "PLAN\nOPEN:CALC\n\nOPEN:CALENDAR\nEND",
    ):
        assert (
            decode_complete_v3(Fake(malformed), prompt, lambda: False).status
            == "invalid"
        )
