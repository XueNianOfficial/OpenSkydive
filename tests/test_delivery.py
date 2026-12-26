import gzip
import json

import numpy as np
import pytest
import torch

from openskydive.flow import delivery as d
from openskydive.flow import delivery_model as dm


def test_end_of_slot_is_exclusive_and_late_copies_cannot_refresh_source():
    track = [(100, 15999), (7000, 16000), (32000, 33000), (7000, 34000), (32000, 48000)]
    newest = dm.receive(track, 5)
    assert newest.stamp.tolist() == [100, 7000, 32000, 32000, 32000]
    assert newest.delivered.tolist() == [15999, 16000, 33000, 33000, 33000]
    assert dm.receive(track, 5, False).stamp[2] == 7000
    with pytest.raises(ValueError, match="noncausal"):
        dm.receive([(20, 10)], 1)
    with pytest.raises(ValueError, match="noncausal"):
        dm.receive([(10, 20), (3, 19)], 1)


def test_freshness_and_resume_boundary_are_distinct():
    x = np.ones((2, 4, 12), np.float32)
    x[:, :, 11] = 0
    x[:, 1, 11] = 1
    packets = [[(1, 16000), (48000, 48001)]]
    assert not dm.available(x, packets, "boundary", {})[:, 1:3].any()
    assert dm.available(x, packets, "ttl32", {})[0, :, 0].tolist() == [0, 1, 0, 1]
    assert dm.available(x, packets, "newest", {})[0, :, 0].tolist() == [0, 1, 1, 1]


def test_filter_prefix_cannot_see_future_pixels_or_commands():
    x, _ = d.af.histories()["warm"]
    heads = {"timed": dm.Filter().eval()}
    schedules = [[(i * 16000, i * 16000 + 8000) for i in range(128)]]
    original = x.copy()
    original[:, 23:] = 0
    for rule in ("timed", "boundary", "newest"):
        result = dm.available(x, schedules, rule, heads)
        short = dm.available(original, schedules, rule, heads)
        np.testing.assert_array_equal(result[:, :23], short[:, :23])
        assert not np.any(result > x[:, :, :4])
    stamp, visible = dm.delivered(x, schedules)
    f = dm.channels(stamp, visible, x, False)
    assert torch.count_nonzero(f[:, :, 4:]) == 0
    with pytest.raises(ValueError, match="future"):
        dm.channels(stamp + dm.STEP, visible, x, True)


def test_replay_report_and_failure_cost():
    with gzip.open(d.ev.DATA / "delivery.json.gz", "rt") as f:
        report = json.load(f)
    d.verify(report)
    for run in report["runs"]:
        table = run["worlds"]["persistent"]["reordered"]
        assert [table[k]["score"]["cost"] for k in ("last", "newest", "boundary")] == [
            2555,
            1960,
            1232,
        ]
        assert table["timed"]["score"]["cost"] > 1232
    report["runs"][0]["worlds"]["variable"]["four"]["timed"]["score"]["cost"] = 0
    with pytest.raises(ValueError, match="wrong score"):
        d.verify(report)
