"""No formal input or text model calls. Optionally compare the trained models on T1 development."""
import os

import numpy as np
import pytest
import torch

from openskydive.revision_memory.control import ControlFactory, ControlNet
from openskydive.revision_memory.memory_shared import SharedMemory, SharedNet
from openskydive.revision_memory.onset_replay import Cache, METHODS, Runtime, Selector, make_runtime
from openskydive.revision_memory.time_gate import GateNet, TimeGate
from openskydive.revision_memory.time_run import replay_time


@pytest.fixture(scope="module")
def engine():
    if os.getenv("OPENSKYDIVE_ONSET_DEV") == "1":
        return make_runtime()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(811)
        return Runtime(SharedMemory(SharedNet(), "cpu", False),
                       ControlFactory(ControlNet(), None, "neural", "cpu"),
                       TimeGate([GateNet() for _ in range(3)]))


def test_onset_and_calibrated_queries_use_arrival_not_reply():
    class Score:
        @staticmethod
        def votes(delta):
            return np.tile([0.2, 0.8], (len(delta), 3, 1))

    selector = Selector(Score())
    one = Cache(None, np.array([-950,-830]), np.array([-1010,-835]))
    choice, delta, _ = selector.evaluate([one], 2)
    assert choice[:, 0].tolist() == [1,0,1,1]
    assert delta[:, 0].tolist() == [[-50,70],[-50,70],[-82,38],[-110,65]]
    tie = Cache(None, np.array([-1000,-800]), np.array([-1020,-1020]))
    assert selector.evaluate([tie], 2)[0][:,0].tolist() == [1,0,1,0]
    reverse = Cache(None, np.array([-960,-800]), np.array([-970,-1030]))
    assert selector.evaluate([reverse], 2)[0][3,0] == 0
    with pytest.raises(ValueError):
        selector.evaluate([one], 2, 1)


@pytest.mark.parametrize("r,pred,arrival", [
    (2, "time", 6), (4, "time", 7), (4, "first", 9), (2, "second", 5),
    (4, "hold", 9), (2, "cancel", 6), (4, "unsure", 6), (2, "time", None)
])
def test_replay_preserves_two_registered_policies(engine,r,pred,arrival):
    old = replay_time(engine.memory.memory, engine.factory, engine.selector.net,
                      r, "dev", r, arrival, pred, 150000000)
    frozen = engine.prepare(r, "dev")
    current = engine.replay(frozen, r, arrival, pred)
    assert len(current) == 32
    assert [e["role"] for e in current[::8]] == list(METHODS)
    for a,b in zip(old[:16], current[:16]):
        for key in ("proposals", "guarded", "actions", "goal", "selection", "cache_ms", "initial_read",
                    "receipt_tick", "available_tick", "pending", "history", "clock", "swap", "delta_ms"):
            assert a[key] == b[key], key
    for i,row in enumerate(current):
        assert row["actions"][:r] == current[i%8]["actions"][:r]
        assert row["diagnostic_only"] == (arrival is None or pred != "time")
        assert row["pending"] == [r <= t < (16 if arrival is None else arrival) for t in range(16)]
        assert not any(row["actions"][r:arrival])
        if pred == "unsure" or arrival is None:
            assert row["goal"] is None and not any(row["actions"][r:])
        elif pred == "time":
            assert row["selection"] == row["goal"]
        else:
            assert row["actions"] == current[i%8]["actions"]


def test_frozen_is_shared_before_a_change_and_never_rewritten(engine):
    obs = engine.prepare(0, "dev")
    pristine = [(r.images.copy(),r.stamps.copy(),r.onsets.copy()) for r in obs.cache]
    left = engine.replay(obs,2,7,"first")
    right = engine.replay(obs,2,7,"second")
    for a,b in zip(left,right):
        assert a["actions"][:7] == b["actions"][:7] and a["goal"] != b["goal"]
    for item, saved in zip(obs.cache, pristine):
        for array, before in zip((item.images,item.stamps,item.onsets), saved):
            assert np.array_equal(array, before) and not array.flags.writeable
    with pytest.raises(ValueError):
        engine.replay(obs, 4, 3, "time")
    with pytest.raises(ValueError):
        engine.replay(obs, 2, 16, "time")
