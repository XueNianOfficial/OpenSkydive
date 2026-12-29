"""Virtual-clock and synthetic RGB checks, with no GPU, language package or real input."""
import numpy as np
import pytest
import torch

from openskydive.revision_memory import language as foreground
from openskydive.revision_memory import language_run as runner
from openskydive.revision_memory.control import ControlFactory, ControlNet
from openskydive.revision_memory.language import Cohort, Revision, freeze, replay
from openskydive.revision_memory.scenario import ESC, HORIZON, LEFT, RIGHT, WAIT, make_prefix


@pytest.fixture(scope="module", autouse=True)
def thread_context():
    previous = torch.get_num_threads()
    rng = torch.random.get_rng_state()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.random.set_rng_state(rng)
        torch.set_num_threads(previous)


class DummyWriter:
    def __init__(self):
        self.images = []
        self.clock = []

    def push(self, image, time):
        self.images.append(image[0].copy())
        self.clock.append(int(time[0]))

    def snapshot(self):
        idx = np.array([[1, 5]])
        assert self.clock[0] == 0 and (np.diff(self.clock)>0).all()
        return np.stack(self.images)[idx], np.array(self.clock)[idx], idx


class DummyMemory:
    def new_writer(self, method, batch):
        assert method=="learned" and batch==1
        return DummyWriter()

    def batch_read(self, images, times, rgb):
        assert images.shape == (4,2,3,48,80) and rgb.shape == (4,3,48,80)
        assert (times < 0).all()
        return np.tile(np.eye(2), (4,1,1))


def setup():
    memory = DummyMemory()
    model = ControlNet()
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
        for head, code in enumerate((LEFT,RIGHT,WAIT,ESC)):
            model.policy[-1].bias[head*5+code] = 2.
    factory = ControlFactory(model, memory, "neural", "cpu")
    return memory, factory


def test_superseded_and_duplicate_recognition_cannot_undo_cancel():
    revision = Revision()
    old = revision.receive()
    latest = revision.receive()
    assert not revision.resolve(old, "keep")
    assert revision.pending and revision.defer("freeze") and not revision.defer("continue")
    assert revision.resolve(latest, "cancel")
    assert not revision.resolve(old, "second")
    assert not revision.resolve(latest, "first")
    assert revision.prediction == "cancel" and not revision.pending


def test_unknown_intent_does_not_release():
    r = Revision()
    token = r.receive()
    with pytest.raises(ValueError):
        r.resolve(token, "inject")
    assert r.resolve(token,"unsure")
    assert r.defer("continue") and r.defer("freeze")


def test_snapshot_clock_rebased_once():
    memory, _ = setup()
    captured = freeze(memory, 1032)
    for history, (_, rgb, times) in captured.items():
        original = make_prefix(1032, history, split="dev")
        np.testing.assert_array_equal(times, original.times_ms[[1,5]])
        np.testing.assert_array_equal(rgb, original.frames[[1,5]])


def test_pending_wait_feeds_back_actual_not_proposed():
    memory, motor = setup()
    cohort = Cohort(memory, motor, freeze(memory,1001), 2, "freeze")
    cohort.decide()
    cohort.decide()
    cohort.decide()
    assert (cohort.log[-1][0]==LEFT).all()
    assert (cohort.log[-1][2]==WAIT).all()
    cohort.decide("second")
    assert (cohort.motor.issued.offset == -2).all()
    assert (cohort.log[-1][2]==RIGHT).all()


@pytest.mark.parametrize("label,action",[("keep",LEFT),("first",LEFT),("second",RIGHT),
                                         ("hold",WAIT),("cancel",ESC),("unsure",WAIT)])
def test_immediate_replay_choices(label, action):
    m, f = setup()
    row = replay(m, f, seed=1012, history=1, swap=False, receipt_tick=4,
                 available_tick=4, prediction=label, mode="freeze")
    assert row["actions"][:4]==[LEFT]*4 and row["actions"][4]==action
    if action == ESC:
        assert not any(row["actions"][5:])


def test_no_early_or_repeated_adoption():
    m, f = setup()
    cohort = Cohort(m, f, freeze(m,1005), 2, "continue")
    with pytest.raises(ValueError):
        cohort.decide("first")
    with pytest.raises(ValueError):
        replay(m, f, seed=1038, history=1, swap=False, receipt_tick=4,
               available_tick=2, prediction="second", mode="continue")


@pytest.mark.parametrize("mode", ["continue", "freeze"])
@pytest.mark.parametrize("delay,steps", [(83,2),(150,3),(1000,None)])
def test_staggered_clock_and_late_semantics(monkeypatch,mode,delay,steps):
    memory, factory = setup()
    clock = [10**10]
    def advance(seconds):
        clock[0] += int(round(seconds*1e9))
    class Future:
        def __init__(self):
            self.read_at = clock[0]+delay*10**6
        def done(self):
            return clock[0] >= self.read_at
        def result(self,timeout=None):
            assert timeout is not None or self.done()
            return dict(worker_start_ns=self.read_at-delay*10**6, worker_done_ns=self.read_at,
                        host_ready_ns=self.read_at, prediction="second")
    class Server:
        def request(self,context,text):
            assert (context,text)==("example","new message")
            assert clock[0]==10**10+200*10**6
            return Future()
    monkeypatch.setattr(runner,"sleep",advance)
    monkeypatch.setattr(runner,"perf_counter_ns",lambda:clock[0])
    monkeypatch.setattr(foreground,"perf_counter_ns",lambda:clock[0])
    row = runner.timed(Server(), ("local","example","new message"), 4, mode, memory, factory,
                       freeze(memory,1004))
    assert len(row["episodes"])==8
    runner.verify_trace(row,memory,factory)
    for ep in row["episodes"]:
        cut=ep["receipt_tick"]
        assert ep["available_tick"] == (None if steps is None else cut+steps)
        assert ep["actions"][:cut]==[LEFT]*cut
        end=HORIZON if steps is None else cut+steps
        assert ep["actions"][cut:end]==[WAIT if mode=="freeze" else LEFT]*(end-cut)
        assert ep["actions"][end:]==[RIGHT]*(HORIZON-end)
        assert ep["sent_ns"][cut]==0


def test_assignment_has_no_class_input_and_is_balanced():
    plan=list(runner.assignments(92))
    assert sorted(i for _,i,_ in plan)==list(range(92))
    assert sum(seq[0]=="freeze" for _,_,seq in plan)==46
    assert all(set(seq)==set(foreground.MODES) for _,_,seq in plan)
    assert plan == list(runner.assignments(92))
