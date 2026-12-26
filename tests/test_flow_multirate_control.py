"""Matched training, independent stress generation and archive guards."""

import hashlib
import json

import numpy as np
import pytest

from openskydive.flow import multirate_control as control

mr = control.mr


def test_two_revisions_are_distinct_and_recovery_requires_initial_cue():
    x, y = control.twice(12)
    np.testing.assert_array_equal(x[::2, 1:], x[1::2, 1:])
    for i, row in enumerate(x):
        times = np.flatnonzero(row[:, 8:].any(-1))
        np.testing.assert_array_equal(row[times, 8:].argmax(-1), [0, 1, 2, 2, 3])
        assert np.all(np.diff(times) >= 8)
        a, b, c, d, e = y[i, times]
        assert a == e and b == d and len({a, b, c}) == 3
        assert e != y[i ^ 1, times[-1]]
        assert np.all(row[times, :4] == 1)


def test_heldout_sequences_are_separate_from_training():
    tests = control.evaluation()
    held = {r[:56].tobytes() for x, _ in tests.values() for r in x}
    assert len(held) == 4 * 2 * mr.TEST_PAIRS
    for seed in mr.TRAIN_SEEDS:
        tx, _ = mr.episodes(np.random.default_rng(seed), mr.TRAIN_PAIRS, 56)
        assert held.isdisjoint(r.tobytes() for r in tx)


def test_two_revisions_count_independently_and_pairing_uses_the_same_rows():
    x, y = control.twice(2)
    changed = y.copy()
    t = np.flatnonzero(x[0, :, 10])[1]
    changed[0, t] = 0
    arms = {
        "single": {"outputs": mr.codes(changed)},
        "events": {"outputs": mr.codes(y)},
    }
    assert control.paired(x, y, arms) == {
        "both": 3,
        "single_only": 0,
        "events_only": 1,
        "neither": 0,
    }
    assert arms["single"]["revision_hits_by_order"] == [4, 3]
    assert arms["events"]["revision_hits_by_order"] == [4, 4]


def test_event_reference_mismatch_is_rejected():
    prior = {"events_trained": {"outputs": ["A"]}}
    with pytest.raises(ValueError, match="predictions"):
        control.compare_prior({"events": {"outputs": ["B"]}}, prior)


def test_cli_does_not_overwrite_original_archive(tmp_path, monkeypatch):
    monkeypatch.setattr(control, "run", lambda: {"test": True})
    with pytest.raises(SystemExit):
        control.main(["--output", str(control.BASE)])
    assert control.OUT.parts[-3:] == ("artifacts", "flow", "multirate_control.json")
    target = tmp_path / "new.json"
    control.main(["--output", str(target)])
    assert json.loads(target.read_text()) == {"test": True}


def test_archive_decisions_reproduce_the_declared_counts():
    data = json.loads(
        control.BASE.with_name("multirate_control.json").read_text(encoding="utf8")
    )
    base = json.loads(control.BASE.read_text(encoding="utf8"))
    raw = control.BASE.read_bytes().replace(b"\r\n", b"\n")
    assert data["reference_sha256"] == hashlib.sha256(raw).hexdigest()
    tests = control.evaluation()
    for run, prior in zip(data["runs"], base["runs"], strict=True):
        assert run["seed"] == prior["seed"]
        assert run["train_sha256"] == prior["train_sha256"]
        for name, (x, y) in tests.items():
            group = run["suites"][name]
            arms = group["arms"]
            assert data["evaluation"][name]["observations_sha256"] == mr.digest(x)
            assert data["evaluation"][name]["truth"] == mr.codes(y)
            for mode in control.MODES:
                arm = arms[mode]
                decisions = control.decisions(arm["outputs"])
                for k, v in mr.summarize(x, y, decisions).items():
                    assert arm[k] == v
                calls = y.size if mode == "single" else int(x[:, :, 8:].sum())
                assert arm["slow_calls"] == calls
                if name != "twice":
                    previous = prior["suites"][name][mode]["exact"]
                    assert arm["shared_weight_exact"] == previous
                    assert arm["specialization_delta"] == arm["exact"] - previous
            if name != "twice":
                control.compare_prior(arms, prior["suites"][name])
            before = {m: arms[m]["revision_hits_by_order"] for m in control.MODES}
            assert group["paired"] == control.paired(x, y, arms)
            assert before == {
                m: arms[m]["revision_hits_by_order"] for m in control.MODES
            }
