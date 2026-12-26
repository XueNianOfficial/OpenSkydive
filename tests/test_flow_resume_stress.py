"""Causal counterfactual retention and corruption checks on CPU."""

import json

import pytest
import torch

from openskydive.flow import resume_stress as stress


@pytest.fixture(autouse=True)
def cpu():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(51)
            yield
    finally:
        torch.set_num_threads(threads)


def history():
    events = (0, 1, 2, 1, 2, 1, 3, 3, 3)
    x = torch.zeros((len(events), 12))
    for i, event in enumerate(events):
        x[i, :4] = 1
        x[i, 4 + i % 4] = 1
        x[i, 8 + event] = 1
    return x


@pytest.mark.parametrize(
    "arm,peak,discarded,changed,empty",
    [("full", 3, 0, 0, 0), ("one_parent", 1, 2, 0, 2), ("first_as_revise", 2, 0, 1, 1)],
)
@torch.inference_mode()
def test_actual_restored_states_and_underflow(arm, peak, discarded, changed, empty):
    session = stress.StressStream(stress.rm.ResumePolicy(True), arm)
    x = history()
    clean = x.clone()
    states = []
    for obs in x:
        session.step(obs)
        states.append(session.session.slow)
    assert torch.equal(x, clean)
    assert session.max_depth == peak
    assert (session.evicted, session.replaced, session.empty_returns) == (
        discarded,
        changed,
        empty,
    )
    assert states[6] is states[4]
    assert states[7] is states[4 if arm == "one_parent" else 2]
    assert states[8] is states[{"full": 0, "one_parent": 4, "first_as_revise": 2}[arm]]


@torch.inference_mode()
def test_only_the_first_interrupt_changes_and_later_observations_are_clean():
    net = stress.rm.ResumePolicy(True)
    stream = stress.StressStream(net, "first_as_revise")
    seen = []
    handle = net.slow.register_forward_pre_hook(
        lambda mod, args: seen.append(args[0].clone())
    )
    x = history()
    try:
        for obs in x:
            stream.step(obs)
    finally:
        handle.remove()
    expected = x[:6, 4:].clone()
    expected[1, 5:7] = torch.tensor([0.0, 1.0])
    torch.testing.assert_close(torch.cat(seen).squeeze(1), expected)
    torch.testing.assert_close(x, history())
    assert stream.replaced == 1


def test_counterfactual_does_not_depend_on_later_inputs():
    net = stress.rm.ResumePolicy(True)
    x = history().numpy()[None]
    for arm in stress.ARMS:
        original = stress.predict(net, x, arm)
        for t in (1, 4, 7):
            prefix = stress.predict(net, x[:, :t], arm)
            assert prefix["outputs"][0] == original["outputs"][0][:t]


def test_bad_arms_or_disabled_stack_rejected():
    with pytest.raises(ValueError):
        stress.StressStream(stress.rm.ResumePolicy(False), "full")
    with pytest.raises(ValueError):
        stress.StressStream(stress.rm.ResumePolicy(True), "invented")


@pytest.fixture
def small_run(monkeypatch, tmp_path):
    monkeypatch.setattr(stress.mr, "UPDATES", 1)
    monkeypatch.setattr(stress.mr, "BATCH", 4)
    monkeypatch.setattr(stress.mr, "TRAIN_PAIRS", 6)
    monkeypatch.setattr(stress.mr, "TRAIN_SEEDS", (5191,))
    monkeypatch.setattr(stress.cases, "PAIRS", 2)
    path = tmp_path / "out" / "stress.json"
    stress.main(["--output", str(path)])
    stress.main(["--verify", str(path)])
    return json.loads(path.read_text(encoding="utf8"))


def test_small_run_rejects_changed_scores_or_counts(small_run):
    groups = small_run["runs"][0]["suites"]
    assert groups["twice"]["arms"]["full"] == groups["twice"]["arms"]["one_parent"]
    scores = groups["twice"]["scores"]["first_as_revise"]
    scores["exact"] += 1
    with pytest.raises(ValueError, match="scores"):
        stress.verify(small_run)
    scores["exact"] -= 1
    groups["nested3"]["arms"]["one_parent"]["evicted"] -= 1
    with pytest.raises(ValueError, match="intervention"):
        stress.verify(small_run)
