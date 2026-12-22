from threading import Event

import pytest
import torch
from safetensors.torch import load_file

from openskydive.encode import OUT, CACHE
from openskydive.scene import (TRAIN_LAYOUTS, TEST_LAYOUTS, COMMANDS, NO_POINTER,
                               LAYOUTS)
from openskydive.evaluate import UNSEEN, HOLDOUT
from openskydive.policy import DualPolicy, POINT, WAIT, CANCEL
from openskydive.runtime import Session
from openskydive.train import features

torch.set_num_threads(2)


def test_no_overlap():
    assert set(TRAIN_LAYOUTS).isdisjoint(TEST_LAYOUTS)
    assert len(set(COMMANDS + UNSEEN + HOLDOUT)) == len(COMMANDS + UNSEEN + HOLDOUT)


def test_branch_gradients_and_shapes():
    m = DualPolicy(16, 12, 32)
    action, location, state, goal = m(torch.randn(2, 4, 6, 16), torch.randn(2, 12),
                                      torch.tensor([True, False]), m.initial(2),
                                      torch.tensor([1, 4]))
    assert [t.shape[1] for t in (action, location, state, goal)] == [3, 4, 32, 6]
    (action.sum() + location.sum() + goal.sum()).backward()
    for layer in (m.visual[1], m.language[1], m.memory, m.operation, m.intent):
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in layer.parameters())


def test_one_commit_per_frame_and_stop():
    policy = DualPolicy(16, 12, 32)
    screen = torch.zeros(4, 6, 16)
    with Session(policy) as session:
        stale = session.propose(screen)
        current = session.propose(screen)
        assert not session.commit(stale)
        assert session.commit(current)
        assert not session.commit(current)
        session.instruct(torch.randn(12))
        pending = session.propose(screen)
        session.stop()
        assert not session.commit(pending)
        with pytest.raises(RuntimeError):
            session.propose(screen)


@pytest.mark.skipif(not CACHE.exists() or not (OUT/'policy.safetensors').exists(),
                    reason='Needs local Qwen features and trained policy')
def test_correct_while_slow_branch_busy(monkeypatch):
    frames, words = features('cpu')
    policy = DualPolicy()
    policy.load_state_dict(load_file(OUT/'policy.safetensors'))
    started, release = Event(), Event()
    slow = policy.slow

    def delayed(obs):
        started.set()
        assert release.wait(10)
        return slow(obs)

    monkeypatch.setattr(policy, 'slow', delayed)
    layout = TEST_LAYOUTS[0]
    with Session(policy) as stream:
        try:
            stream.instruct(words[0])
            red = stream.propose(frames[layout, NO_POINTER])
            assert started.wait(5)
            old_job = stream.job
            assert red.action == POINT and LAYOUTS[layout][red.slot] == 0
            stream.instruct(words[7])
            assert not stream.commit(red)
            blue = stream.propose(frames[layout, NO_POINTER])
            assert stream.commit(blue)
            assert blue.action == POINT and LAYOUTS[layout][stream.pointer] == 1
            assert not old_job.done()
        finally:
            release.set()
        assert old_job.result(timeout=5) is False
        assert stream.job.result(timeout=5) is True
        layout = TEST_LAYOUTS[1]
        moved = stream.propose(frames[layout, stream.pointer])
        assert stream.commit(moved)
        assert moved.action == POINT and LAYOUTS[layout][stream.pointer] == 1
        previous = stream.pointer
        stream.instruct(words[4])
        wait = stream.propose(frames[layout, previous])
        assert wait.action == WAIT and stream.commit(wait) and stream.pointer == previous
        stream.instruct(words[5])
        cancel = stream.propose(frames[layout, previous])
        assert cancel.action == CANCEL and stream.commit(cancel) and stream.stopped
