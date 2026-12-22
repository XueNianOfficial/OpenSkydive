import os
from concurrent.futures import Future
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from openskydive.continuum import VARIANTS
from openskydive.continuum.agent import Agent, Engine, Memory, Record
from openskydive.continuum.evaluate import MOTOR, read_frame, translate, unshift
from openskydive.continuum.policy import Policy
from openskydive.continuum.scheduler import Scheduler, Task, choose
from openskydive.continuum.train import labels
from openskydive.continuum.vision import NAMES, Retina
from openskydive.motor import ACTIONS


@pytest.mark.parametrize("kind", VARIANTS)
def test_streaming_matches_full_causal_sequence(kind):
    torch.manual_seed(7)
    model = Policy(kind).eval()
    tokens = torch.randn(2, 9, len(NAMES), 17)
    prev = torch.randint(0, len(ACTIONS) + 1, (2, 9))
    with torch.no_grad():
        expected = model(tokens, prev)
        state = None
        for i in range(9):
            step = model(tokens[:, i : i + 1], prev[:, i : i + 1], state)
            state = step[-1]
            for a, b in zip(expected[:-1], step[:-1]):
                torch.testing.assert_close(a[:, i], b[:, 0], atol=2e-5, rtol=2e-5)
            assert (state[0] is None) == (kind == "transformer")
            assert len(state[1]) == (0 if kind == "gru" else 2)


def test_memory_uses_content_and_recency_and_expires():
    m = Memory(capacity=2)
    q = torch.ones(32)
    assert m.read(q, 0) == (None, [])

    def put(i, v):
        m.add(Record(i, v, torch.zeros(7, 19), (4, 5)))

    put(1, q)
    put(2, -q)
    assert m.read(q, 3)[0].step == 1
    put(3, -q)
    assert [v.step for v in m.entries] == [2, 3]
    assert m.read(-q, 4)[0].step == 3


def test_demonstrations_link_only_previous_versions():
    w, links = labels(
        [
            "stock",
            "lot",
            "type.amount",
            "read",
            "primary",
            "site",
            "mail",
            "files",
            "type.document",
            "read",
            "primary",
            "type.seal",
        ]
    )
    assert w.tolist() == [1, 2, 0, 0, 3, 0, 0, 1, 0, 0, 3, 0]
    assert links[[1, 2, 5, 8, 11]].tolist() == [0, 1, 4, 7, 10]
    assert all(t < j for j, t in enumerate(links))
    assert links[1] == 0 and links[2] == 1


def test_spatial_localization_translates():
    torch.manual_seed(83)
    rgb = torch.randint(0, 256, (1, 96, 112, 3), dtype=torch.uint8)
    eye = Retina(rgb[:, 16:48, 36:68].float().expand(len(NAMES), -1, -1, -1))
    _, pos, _ = eye(rgb)
    _, moved, _ = eye(rgb.roll((6, 12), (1, 2)))
    assert pos[0, 0].tolist() == [52, 32]
    assert moved[0, 0].tolist() == [64, 38]
    a = np.zeros((30, 40, 3), np.uint8)
    a[15, 8] = 1
    assert translate(a, (12, -10))[5, 20].tolist() == [1, 1, 1]
    assert unshift(["click", [20, 5]], (12, -10)) == ["click", [8, 15]]


def test_suspend_resume_and_wait_do_not_reset_session():
    s = Scheduler()
    a = Task("A", 1, SimpleNamespace(trace=[]), None)
    b = Task("B", 3, SimpleNamespace(trace=[{}]), None, paused=True)
    s.add(a)
    s.add(b)
    state = a.agent
    assert choose(s.tasks.values()) is a
    s.post("B", "resume")
    s.poll()
    assert choose(s.tasks.values()) is b
    b.pending = Future()
    delivered = []
    b.worker = SimpleNamespace(
        env=SimpleNamespace(signal=delivered.append), call=lambda fn, arg: fn(arg)
    )
    s.post("B", "signal", "reroute")
    s.poll()
    assert not delivered
    assert choose(s.tasks.values()) is a and a.agent is state
    s.post("A", "pause")
    s.poll()
    assert choose(s.tasks.values()) is None
    s.post("A", "resume")
    s.poll()
    assert choose(s.tasks.values()).agent is state
    b.pending.set_result(1.25)
    s.poll()
    assert choose(s.tasks.values()) is b
    assert b.agent.trace[-1]["execute"] == 1.25
    assert delivered == ["reroute"]


@pytest.mark.skipif(
    os.environ.get("OPENSKYDIVE_CUDA_TEST") != "1",
    reason="requires trained GPU fixture",
)
def test_graphs_replay_isolated_sessions():
    engine = Engine()
    a, b = Agent(engine), Agent(engine)
    for i in range(5):
        frame = read_frame(MOTOR / "train" / "split-4217", i)
        action = a.act(frame)
        assert action == b.act(translate(frame, (0, 0)))
        r = a.trace[-1]
        assert r["ms"] == pytest.approx(sum(r["timing"].values()))
        assert len(r["raw"]["action"]) == len(ACTIONS)
    assert a.memory.entries is not b.memory.entries
    assert a.memory.entries[0].value.data_ptr() != b.memory.entries[0].value.data_ptr()
