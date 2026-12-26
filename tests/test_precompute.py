"""Archive replay, command provenance and simulation-only deadline accounting."""

import gzip
import json
from hashlib import sha256

import numpy as np
import pytest

from openskydive.flow import precompute as p


def test_primary_archive_matches_preceding_budget_and_independent_replay():
    with gzip.open(p.ev.DATA / "precompute.json.gz", "rt") as f:
        report = json.load(f)
    assert report["prior"] == sha256(p.BASE.read_bytes()).hexdigest()
    with gzip.open(p.BASE, "rt") as f:
        prior = json.load(f)["runs"]
    main = "0/16000/stack"
    for old, trial in zip(prior, report["runs"], strict=True):
        assert old["seed"] == trial["seed"]
        assert trial["books"]["stack"]["single_target"] == 174
        assert len(trial["groups"]) == 9
        proposals = {}
        for name, group in trial["groups"].items():
            primary = group[main]
            proposals[name] = primary["proposals"]
            assert (
                primary["proposals"] == old["groups"][name]["0/0/latest"]["proposals"]
            )
            assert not primary["timing"]["queued_commands"]
            assert not primary["timing"]["on_ready"]
        packed = json.dumps(proposals, separators=(",", ":")).encode()
        assert (
            sha256(packed).hexdigest()
            == "60349cb8b90030a1c788c6f304bcd2bb1b4ee78e6ba5f8783643b140a397d615"
        )
        counts = p.totals(trial, main)
        assert (counts["correct"], counts["false_actions"], counts["within_30ms"]) == (
            1055,
            188,
            125,
        )
        assert p.totals(trial, main, 4000)["within_30ms"] == 6
        assert p.totals(trial, "0/16000/flat")["wrong_target"] == 877
        assert p.totals(trial, "0/256000/stack")["correct"] == 29


def test_rebuild_without_visual_or_resume_focus_input():
    with gzip.open(p.ev.DATA / "precompute.json.gz", "rt") as f:
        trial = json.load(f)["runs"][0]
    seed, visual, _, clocks = next(p.deadlines.experiments())
    assert trial["seed"] == seed
    name, x, y = next(p.delivery.worlds())
    observed = p.delivery.visual(x, visual)
    stream = p.build(observed, clocks["one"], "arrival")
    saved = trial["books"]["stack"]
    x_without_pictures = x.copy()
    x_without_pictures[:, :, :4] = np.nan
    x_without_pictures[:, :, 4:8][x[:, :, 11] > 0] = np.nan
    history, tables, record = p.compile_trial(None, x_without_pictures, "stack", saved)
    assert record == saved
    rows = p.schedule(stream, history, tables)
    result = p.evaluate(x, y, rows, 16000)
    archived = trial["groups"][name + "/one"]["0/16000/stack"]
    assert result == {k: archived[k] for k in result}
    with pytest.raises(ValueError, match="history"):
        p.schedule(stream, history[::-1], tables)
    with pytest.raises(ValueError, match="action"):
        p.compile_trial(None, x, "stack", {"tables": "ff" + saved["tables"][2:]})


def test_lag_is_charged_after_lookup_and_command_at_issue_wins():
    x = np.zeros((1, 3, 12))
    x[0, 0, 11] = x[0, 1, 8] = 1
    y = np.array([[1, 0, 0]])
    table = [mask & 1 for mask in range(16)]
    result = p.evaluate(x, y, [[(0, 0, 1, 4, table), (16000, -1, 0, 1, None)]], 7000)
    assert result["proposals"] == [[0, 0, 7000, 0, 1]]
    assert result["scores"]["0"]["correct"] == 1
    assert result["scores"]["1000"]["cancelled"] == 1
