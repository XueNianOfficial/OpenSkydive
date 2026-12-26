import gzip
import json

import numpy as np
import pytest
import torch

from openskydive.flow import deadlines as d


def test_only_confirm_two_distinct_sources_and_consume_resume_once():
    data = np.zeros((1, 7, 12))
    data[0, 0, 11] = data[0, 5, 11] = 1
    data[0, :, 1] = 1
    times = np.arange(7)[None, :] * 16000
    sources = np.array([[0, 0, 23000, 30000, 60000, 75000, 90000]])
    a = np.full((1, 7), 2)
    assert d.proposals(data, times, sources, a, "confirm") == [[0, 0, 32000, 23000, 2]]
    allowed = np.ones((1, 7, 4), bool)
    allowed[0, :2, 1] = False
    assert d.proposals(data, times, sources, a, "forecast", allowed) == [
        [0, 0, 32000, 23000, 2],
        [0, 80000, 96000, 90000, 2],
    ]
    data[0, 1, 8] = 1
    assert d.proposals(data, times, sources, a, "confirm") == []


def test_gate_only_consumes_visible_prefix():
    data = np.zeros((2, 6, 12))
    times = np.tile(np.arange(6) * 16000, (2, 1))
    sources = times.copy()
    data[1, 3:, :4] = 1
    data[1, 3, 11] = 1
    times[1, 3:] += 200
    with torch.random.fork_rng(devices=[]):
        model = d.dm.Filter().eval()
        logits = model(d.gate.inputs(data, times, sources))
        torch.testing.assert_close(logits[:4, :3], logits[4:, :3])
    sources[1, 4] = times[1, 4] + 1
    with pytest.raises(ValueError, match="noncausal"):
        d.gate.inputs(data, times, sources)


def test_deadline_archive_and_reject_fabricated_success():
    with gzip.open(d.ev.DATA / "deadlines.json.gz", "rt") as f:
        report = json.load(f)
    d.verify(report)
    group = report["runs"][0]["groups"]["rapid/one"]
    group["arrival"]["scores"]["8000"]["correct"] += 1
    with pytest.raises(ValueError, match="score mismatch"):
        d.verify(report)
