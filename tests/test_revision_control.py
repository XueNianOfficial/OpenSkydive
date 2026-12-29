"""Small independent checks of information boundaries, batching and live revision."""
import numpy as np
import pytest
import torch

from openskydive.revision_memory.control import (
    CANCEL, ESC, FIRST, FORMAT, HOLD, LEFT, RIGHT, SECOND, UP, WAIT, ControlFactory,
    ControlNet, Issued, guard, load_controller, visual_features,
)
from openskydive.revision_memory.control_double import DoubleAblation
from openskydive.revision_memory.scenario import Episode, make_prefix


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    threads = torch.get_num_threads()
    state = torch.random.get_rng_state()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.random.set_rng_state(state)
        torch.set_num_threads(threads)


def test_issued_consumes_only_actual_previous_send():
    state = Issued.empty(2)
    state.observe(np.array([WAIT, WAIT]), np.array([0, 0]))
    state.observe(np.array([RIGHT, LEFT]), np.array([50, 51]))
    state.observe(np.array([WAIT, RIGHT]), np.array([100, 102]))
    assert state.offset.tolist() == [1, 0]
    np.testing.assert_array_equal(state.committed, [False, False])
    features = state.observe(np.array([ESC, UP]), np.array([150, 153]))
    assert features[:, 17].tolist() == [1., 1.]
    with pytest.raises(ValueError):
        state.observe(np.array([0, 0]), np.array([149, 154]))


def test_guard_has_no_location_or_release_oracle():
    raw = np.array([UP, LEFT, RIGHT, ESC, RIGHT, LEFT, ESC])
    requests = np.array([FIRST, SECOND, HOLD, FIRST, CANCEL, FIRST, CANCEL])
    stop = np.array([False] * 5 + [True, True])
    out = guard(raw, requests, stop)
    assert out.tolist() == [UP, LEFT, WAIT, WAIT, ESC, WAIT, WAIT]


@pytest.mark.parametrize("name", ["full", "no_queue", "no_recurrence", "double"])
def test_causal_scan_equals_incremental_without_future(name):
    torch.manual_seed(72)
    model = (DoubleAblation() if name == "double" else ControlNet(name)).eval()
    images = torch.randint(0, 256, (2*6, 3, 48, 80), dtype=torch.uint8)
    values = visual_features(images).reshape(2, 6, -1)
    commands = torch.rand(2, 6, 19)
    with torch.inference_mode():
        whole = model(values, commands)[0]
        changed = values.clone()
        changed[:, 4:] = 9.
        later = commands.clone()
        later[:, 4:] *= -1
        torch.testing.assert_close(whole[:, :4], model(changed, later)[0][:, :4])
        ref = h = None
        clicks = []
        for i in range(6):
            logits, _, ref, h = model(values[:, i:i+1], commands[:, i:i+1], ref, h)
            clicks.append(logits)
        torch.testing.assert_close(torch.cat(clicks, dim=1), whole, atol=1e-6, rtol=1e-5)
        if name in ("no_queue", "double"):
            later = commands.clone()
            later[..., :17] = 42.
            torch.testing.assert_close(whole, model(values, later)[0], rtol=0, atol=0)
        if name in ("no_recurrence", "double"):
            changed = values.clone()
            changed[:, 2:4] = 100.
            torch.testing.assert_close(whole[:, 4:], model(changed, commands)[0][:, 4:])


def test_revise_keeps_state_and_single_visual_read(tmp_path):
    p = make_prefix(3, 1, "train")
    path = tmp_path/"weights.pt"
    net = ControlNet()
    with torch.no_grad():
        for param in net.parameters():
            param.zero_()
        for head, action in enumerate([LEFT, RIGHT, RIGHT, UP]):
            net.policy[-1].bias[head * 5 + action] = 10.
    torch.save(dict(format=FORMAT, variant="full", state_dict=net.state_dict()), path)

    class Reader:
        calls = 0

        def read(self, frames, times, current):
            self.calls += 1
            assert np.array_equal(current, p.current)
            return np.eye(2, dtype=np.float32)

    reader = Reader()
    factory = load_controller(path, memory=reader)
    cmd = factory(p.frames[:2], p.times_ms[:2], FIRST)
    assert cmd(p.current, 0, WAIT) == LEFT
    ref, hidden = cmd.batch.reference, cmd.batch.state
    cmd.revise(SECOND)
    assert cmd.batch.reference is ref and cmd.batch.state is hidden
    assert cmd(p.current, 50, LEFT) == RIGHT
    assert cmd.batch.issued.offset.tolist() == [-1]
    cmd.revise(HOLD)
    assert cmd(p.current, 100, WAIT) == WAIT
    assert cmd.last_proposal == RIGHT and cmd.last_guard
    assert cmd.batch.issued.offset.tolist() == [-1]
    cmd.revise(CANCEL)
    assert cmd(p.current, 150, WAIT) == ESC
    assert cmd.last_proposal == UP and cmd.last_guard
    assert cmd(p.current, 200, ESC) == WAIT
    assert reader.calls == 1
    raw = load_controller(path, memory=reader, mode="raw").from_logits(np.eye(2), HOLD)
    assert raw(p.current, 0, WAIT) == RIGHT and not raw.last_guard


def test_batch_matches_scalar_action_history():
    torch.manual_seed(127)
    f = ControlFactory(ControlNet(), None, "neural", "cpu")
    envs = [Episode(make_prefix(i, i, "train"), 0, bool(i%2)) for i in range(4)]
    scores = np.tile(np.eye(2), (4, 1, 1))
    together = f.batch_from_logits(scores, [0]*4)
    separate = [f.from_logits(x, 0) for x in scores]
    prev = np.zeros(4, dtype=np.int64)
    for tick in range(8):
        if tick == 2:
            together.revise([1, 0, 2, 3])
            for a, req in zip(separate, [1, 0, 2, 3]):
                a.revise(req)
        rgb = np.stack([e.rgb() for e in envs])
        out = together(rgb, np.full(4, 50*tick), prev)
        assert out.tolist() == [s(frame, tick*50, prior) for s, frame, prior in zip(separate, rgb, prev)]
        assert together.last_proposal.tolist() == [s.last_proposal for s in separate]
        for e, a in zip(envs, out):
            e.step(int(a))
        prev = out


def test_cache_cannot_include_fork_or_future():
    factory = ControlFactory(ControlNet(), None, "neural", "cpu")
    p = make_prefix(0, 0, "train")
    for times in ([0, 1], [-10, 0], [-4, -4], [-10, -20]):
        with pytest.raises(ValueError):
            factory(p.frames[:2], times, FIRST)
    with pytest.raises(ValueError):
        factory.from_logits(np.full((2, 2), np.nan), FIRST)
