import asyncio
from types import SimpleNamespace

import pytest
import torch

from openskydive.atlas import CODES, HEIGHT, WIDTH
from openskydive.atlas.agent import Agent, Proposal, Unresolved
from openskydive.atlas.model import Archive, Pointer
from openskydive.atlas.screens import render
from openskydive.atlas.semantic import parse


def test_plan_parser_preserves_order_and_multiplicity():
    assert parse("邮件 | 主页 | 邮件 | 常用\n") == "DBDX"
    assert parse("-") == ""
    for raw in ("", "邮件|", "天气", "邮件\n点击相机", "|".join(["主页"] * 9)):
        with pytest.raises(ValueError):
            parse(raw)


def test_update_is_soft_and_scoped_to_alias():
    bank = Archive()
    a, b = torch.eye(2)
    with pytest.raises(LookupError):
        bank.read("A")
    bank.write("A", a, 0.99)
    bank.write("B", a, 0.01)
    with pytest.raises(LookupError):
        bank.read("B")
    bank.write("A", b, 0.1)
    assert 0 < float(bank.read("A")[1]) < 0.2
    bank.write("B", b, 0.98)
    assert int(bank.read("B").argmax()) == 1
    assert int(bank.read("A").argmax()) == 0


def test_superseded_plan_and_device_event_are_discarded(monkeypatch):
    from openskydive.atlas.model import Update

    monkeypatch.setattr(Update, "load", lambda: None)
    a = Agent(SimpleNamespace())
    epoch = a.interrupt()
    assert a.install(epoch, "搜索|邮件")
    p = Proposal(epoch, "A", False, [16, 16], torch.ones(96), {})
    assert a.valid(p)
    fresh = a.interrupt()
    assert not a.install(epoch, "邮件")
    assert a.install(fresh, "搜索|主页")
    with pytest.raises(Unresolved, match="stale action"):
        a.commit(p)
    assert a.pending == "AB"
    p.epoch = fresh
    p.navigate = True
    a.commit(p)
    assert a.pending == "AB" and a.last is None
    assert not a.valid(p)
    p.epoch = a.epoch
    p.navigate = False
    a.commit(p)
    assert a.pending == "B" and a.last is not None


def test_no_fixed_attention_peak_or_permuted_readout():
    q = torch.eye(4)
    z = q[torch.tensor([3, 1, 0, 2])][None]
    assert Pointer.scores(q, z).argmax(-1).tolist() == [[2, 1, 3, 0]]
    assert Pointer.scores(q.flip(0), z).argmax(-1).tolist() == [[0, 3, 1, 2]]


def test_stronger_check_only_after_refusal_and_no_old_click(monkeypatch):
    from openskydive.atlas.model import Update
    from openskydive.atlas.runtime import Session

    monkeypatch.setattr(Update, "load", lambda: None)
    teacher = object()
    calls = []

    class Env:
        async def observe(self):
            return SimpleNamespace(rgb=None)

        async def click(self, xy):
            raise AssertionError("obsolete action executed")

    run = Session(Env(), None, teacher=teacher)
    run.install("first", "邮件")

    def propose(frame, source=None):
        calls.append(source)
        if source is None:
            raise Unresolved("low confidence")
        return Proposal(run.agent.epoch, "D", False, [50, 32], torch.ones(96), {})

    run.agent.propose = propose
    asyncio.run(run.one(replace=("replacement", "相机")))
    assert calls == [None, teacher]
    assert run.agent.pending == "F"
    assert run.events[-1]["type"] == "discard"


@pytest.mark.parametrize("style", ["grid", "bar", "rail", "orbit"])
def test_screen_matches_physical_hit_area(style):
    rgb, points = render(7, CODES[:6], style)
    assert rgb.shape == (HEIGHT, WIDTH, 3)
    assert set(points) == set(CODES[:6] + ">")
    for a, (x, y) in points.items():
        assert 30 <= x < WIDTH - 30 and 30 <= y < HEIGHT - 30
        assert all(
            (x - p) ** 2 + (y - q) ** 2 > 60**2
            for b, (p, q) in points.items()
            if b != a
        )
