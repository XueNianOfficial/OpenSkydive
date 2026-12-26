"""CPU-only checks of memory updates, evidence pairing and stream isolation."""

import json

import pytest
import torch

from openskydive.recall import COMMANDS, WAIT, Session, vector
from openskydive.recall.delta import DeltaPolicy
from openskydive.recall.dense import (
    ARCHIVE,
    evidence,
    generate,
    measure,
    predict,
    state_bytes,
)
from openskydive.relay import BUTTONS, CLASSES


@pytest.fixture(scope="module", autouse=True)
def small_cpu():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


@pytest.mark.parametrize("erase", [True, False])
@torch.inference_mode()
def test_batch_stream_state_and_future(erase):
    torch.manual_seed(80)
    model = DeltaPolicy(erase=erase).eval()
    x = vector(torch.rand(4, 20, CLASSES - 1), torch.randint(len(COMMANDS), (4, 20)))
    full, end = model(x)
    state = None
    out = []
    for tick in x.split(1, 1):
        y, state = model(tick, state)
        out.append(y)
        assert state_bytes(state) == 4 * 512
    torch.testing.assert_close(torch.cat(out, 1), full, rtol=1e-5, atol=1e-5)
    for final, expected in zip(state, end, strict=True):
        torch.testing.assert_close(final, expected)
    x[:, 10:] = 0
    torch.testing.assert_close(model(x)[0][:, :10], full[:, :10])


@pytest.mark.parametrize("erase", [False, True])
@torch.inference_mode()
def test_same_key_replaces_or_adds_independent_key_unchanged(erase):
    model = DeltaPolicy(erase=erase).eval()
    model.key.weight.zero_()
    model.key.weight[0, 1] = 1
    model.key.weight[1, 2] = 1
    model.strength.weight.fill_(1)
    scores = torch.zeros(1, 3, CLASSES - 1)
    scores[0, :, len(BUTTONS) : len(BUTTONS) + 3] = torch.eye(3)
    x = vector(scores, torch.tensor([[1, 2, 1]]))
    _, (_, matrix) = model(x)
    assert matrix[0, 0, 0].item() == (0 if erase else 1)
    assert matrix[0, 0, 2].item() == 1
    assert matrix[0, 1, 1].item() == 1
    assert matrix.count_nonzero() == (2 if erase else 3)


@torch.inference_mode()
def test_sparse_inputs_independent_across_batch_and_reset():
    torch.manual_seed(81)
    model = DeltaPolicy().eval()
    scores = torch.rand(3, 243, CLASSES - 1)
    events = torch.randint(len(COMMANDS), (3, 243))
    events[:, 0] = 1
    expected = predict(model, vector(scores, events))
    s = Session(model, readonly_idle=True)
    for i in range(len(scores)):
        s.reset()
        assert s.state is None
        actual = [
            int(s.advance(v, COMMANDS[e]).argmax())
            for v, e in zip(scores[i], events[i], strict=True)
        ]
        assert actual == expected[i].tolist()
        assert state_bytes(s.state) == 512


def _read():
    return json.loads(ARCHIVE.read_text(encoding="utf8"))


def _gate(_):
    return torch.tensor([0.0, 1.0])


def test_layout_pairs_are_checked_after_shuffle():
    report = _read()
    report["trials"].reverse()
    pool = evidence(report, _gate)
    assert {k: len(v) for k, v in pool.items()} == dict.fromkeys(pool, 12)
    assert all(r.valid == r.write for group in pool.values() for r in group)
    report["trials"].pop()
    with pytest.raises(ValueError, match="paired"):
        evidence(report, _gate)


def test_scoring_label_change_cannot_reach_model():
    report = _read()
    features = torch.rand(2, WAIT, CLASSES - 1)

    def sample():
        return generate(evidence(report, _gate), features, 30601, False, n=2, cycles=4)

    scores, events, truth, history, valid = sample()
    for trial in report["trials"]:
        trial["intact"] = False
    s, e, t, h, v = sample()
    assert torch.equal(scores, s) and torch.equal(events, e) and history == h
    assert not torch.equal(truth, t) and valid.all() and not v.any()
    assert ((scores[::2] != scores[1::2]).any(-1).sum(1) == 1).all()
    assert (scores[::2, 1] != scores[1::2, 1]).any(-1).all()
    assert torch.equal(events[::2], events[1::2])
    with pytest.raises(ValueError, match="cycle"):
        generate(evidence(report, _gate), features, 30601, False, n=2, cycles=51)


def test_replacement_count_includes_first_write_and_distinguishes_preservation():
    truth = torch.tensor(
        [[WAIT, WAIT, 0, WAIT, WAIT, WAIT, 1, 2, WAIT, WAIT, WAIT, 2, 1]] * 2
    )
    events = torch.tensor([[1, 2, 3, 5, 1, 3, 6, 4, 5, 0, 4, 6, 3]] * 2)
    valid = torch.tensor([[True, False]] * 2)
    pred = truth.clone()
    pred[0, 6] = 0
    pred[1, -1] = 0
    metrics = measure(pred, truth, events, valid)
    assert metrics["changed"] == 2 and metrics["stale"] == 1
    assert metrics["preserved"] == 1 and metrics["invalid"] == 2
    assert metrics["work"] == 2 and metrics["backup"] == 4
    assert metrics["full"] == 0 and metrics["both_twins_last_backup"] == 1
