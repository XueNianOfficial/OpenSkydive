"""Memory experiments run on CPU. These tests need no weights, browser or GPU."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from openskydive.recall import (
    COMMANDS,
    KINDS,
    WAIT,
    Policy,
    Session,
    vector,
    visual_command,
)
from openskydive.recall.evaluate import cases, readonly_stream, score
from openskydive.recall.replay import export
from openskydive.recall.silent import pairs
from openskydive.recall.train import targets
from openskydive.relay import CLASSES


@pytest.fixture(scope="module", autouse=True)
def small_cpu():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


@pytest.mark.parametrize("gap", [0, 16, 64, 192])
def test_twins_change_one_fact_and_need_distinct_answers(gap):
    w, c = cases(812, gap, 20)
    y = targets(w, c)
    assert np.array_equal(w[::3], w[2::3])
    assert np.array_equal(c[::3], c[1::3])
    assert ((w[::3] != w[1::3]).sum(1) == 1).all()
    assert ((c[::3] != c[2::3]).sum(1) == 1).all()
    assert (w[:, -1] != y[:, -1]).all()
    assert (y[:, 4:-2] == WAIT).all()
    assert np.array_equal(w[::3, 5], y[::3, -1])
    assert np.array_equal(w[1::3, 5], y[1::3, -1])
    assert all(len(set(triple)) == 3 for triple in y[:, -1].reshape(-1, 3))
    assert score(y, y, w)["all_three"] == 20
    assert score(y, np.full_like(y, WAIT), w)["final"] == 0


def test_silent_pairs_differ_only_in_prior_pixels():
    w, c, s, y = pairs(16, 64, 5)
    assert np.array_equal(w[::2], w[1::2])
    assert np.array_equal(c[::2], c[1::2])
    assert ((s[::2] != s[1::2]).sum(1) == 1).all()
    assert (s[::2, -1] == s[1::2, -1]).all()
    assert (y[::2, -1] != y[1::2, -1]).all()
    assert (y[::2, -1] == w[::2, 0]).all()
    assert (y[1::2, -1] == w[1::2][s[1::2] == 3]).all()


@pytest.mark.parametrize("kind", KINDS)
@torch.inference_mode()
def test_causal_stream_equals_batch_and_reset(kind):
    net = Policy(kind).eval()
    scores = torch.rand(11, CLASSES - 1)
    c = torch.tensor([1, 2, 3, 4, 5, 1, 4, 0, 0, 6, 0])
    x = vector(scores, c)[None]
    expected = net(x)[0][0]
    session = Session(net, limit=len(c))
    out = torch.stack(
        [session.advance(s, COMMANDS[i]) for s, i in zip(scores, c, strict=True)]
    )
    torch.testing.assert_close(out, expected, atol=1e-5, rtol=1e-5)
    with pytest.raises(RuntimeError):
        session.advance(scores[0], "")
    session.reset()
    torch.testing.assert_close(session.advance(scores[0], COMMANDS[1]), out[0])
    changed = x.clone()
    changed[:, 6:] = 0
    torch.testing.assert_close(net(changed)[0][:, :6], expected[None, :6])


@pytest.mark.parametrize("kind", ["gru", "hybrid", "transformer"])
@torch.inference_mode()
def test_read_only_frames_run_inference_without_committing(kind):
    net = Policy(kind).eval()
    session = Session(net, readonly_idle=True)
    scores = torch.rand(7, CLASSES - 1)
    c = torch.tensor([1, 3, 5, 0, 0, 6, 0])
    predictions = []
    for s, i in zip(scores, c, strict=True):
        prev = session.state
        predictions.append(session.advance(s, COMMANDS[i]))
        if not i:
            assert session.state is prev
    torch.testing.assert_close(
        torch.stack(predictions), readonly_stream(net, vector(scores, c)[None])[0]
    )
    if kind != "gru":
        assert session.state[1][0][0].shape[2] == 4


@torch.inference_mode()
def test_visual_event_can_write_but_never_supersedes_a_user_event():
    def gate(x):
        return torch.stack([torch.zeros_like(x[..., 0]), x[..., 0]], -1)

    scores = torch.ones(len(COMMANDS), CLASSES - 1)
    commands = torch.arange(len(COMMANDS))
    out = visual_command(gate, scores, commands)
    assert out.tolist() == [1, 1, 2, 3, 4, 5, 6]
    stream = Session(Policy("hybrid").eval(), readonly_idle=True, save_gate=gate)
    stream.advance(scores[0], "")
    state = stream.state
    assert state is not None
    stream.advance(-scores[0], "")
    assert state is stream.state
    stream.advance(scores[0], COMMANDS[5])
    assert stream.state is not state
    with pytest.raises(ValueError):
        stream.advance(scores[0], "unknown")


def test_replay_rejects_missing_images_and_escapes_embedded_input(tmp_path):
    row = {"trials": [{"frames": [{"frame": 0, "message": "</script>"}]}]}
    (tmp_path / "browser.json").write_text(json.dumps(row), encoding="utf8")
    with pytest.raises(FileNotFoundError):
        export(tmp_path)
    sub = tmp_path / "live" / "0"
    sub.mkdir(parents=True)
    (sub / "0.jpg").touch()
    export(tmp_path)
    page = (sub.parent / "index.html").read_text(encoding="utf8")
    assert "/*DATA*/" not in page and "\\u003c/script>" in page


RESULTS = Path(__file__).resolve().parents[1] / "research" / "recall"


@pytest.mark.parametrize("seed", [20402, 20403])
def test_published_pairs(seed):
    report = json.loads((RESULTS / f"paired-{seed}.json").read_text(encoding="utf8"))
    for gap, group in report["delays"].items():
        w, c = cases(seed, int(gap), report["triples"])
        expected = targets(w, c)[:, -1]
        assert expected.tolist() == group["final_expected"]
        for kind, predictions in group["final_predictions"].items():
            matches = (expected == predictions).reshape(-1, 3)
            summary = group["summary"][kind]
            assert matches.sum() == summary["final"]
            assert matches.all(1).sum() == summary["all_three"]
            assert matches[:, [0, 1]].all(1).sum() == summary["visual_pair"]
            assert matches[:, [0, 2]].all(1).sum() == summary["instruction_pair"]


def test_published_silent_pairs():
    report = json.loads((RESULTS / "silent.json").read_text(encoding="utf8"))
    for gap, group in report["gaps"].items():
        *_, y = pairs(report["pairs"], int(gap), report["seed"])
        assert group["expected"] == y[:, -1].tolist()
        for mode in group["modes"].values():
            ok = mode["predicted"] == y[:, -1]
            assert ok.reshape(-1, 2).all(1).sum() == mode["paired"]


def test_published_browser_receipts():
    from openskydive.recall.browser import summarize
    from openskydive.relay import APPS

    report = json.loads((RESULTS / "browser.json").read_text(encoding="utf8"))
    trials = report["trials"]
    assert summarize(trials) == report["summary"]
    w, c = cases(report["seed"], report["gap"], len(trials) // 3)
    for trial, labels, commands in zip(trials, targets(w, c), c, strict=True):
        frames = trial["frames"]
        assert [f["expected"] for f in frames] == labels.tolist()
        assert [f["message"] for f in frames] == [COMMANDS[i] for i in commands]
        for kind, outcome in trial["results"].items():
            answers = np.array([f["decisions"][kind]["proposal"] for f in frames])
            assert outcome["trajectory"] == np.array_equal(answers[2:], labels[2:])
            assert outcome["clean_pause"] == bool((answers[4:-2] == WAIT).all())
            events = outcome["events"]
            click = [e["event"] for e in events if e["event"] != ">"]
            assert outcome["success"] == (
                click == [APPS[labels[-1]]]
                and all(e["outcome"] == "applied" for e in events)
            )
