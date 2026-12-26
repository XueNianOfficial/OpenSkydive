"""Independent checks against the previously published proposals."""

import gzip
import json

import pytest

from openskydive.flow import revisions as r


def test_replay_and_match_previous_decisions():
    with gzip.open(r.d.ev.DATA / "revisions.json.gz", "rt") as f:
        report = json.load(f)
    r.verify(report)
    for trial in report["runs"]:
        for group in trial["groups"].values():
            for lag in ("0", "8000"):
                rows = group[lag]["attempts"]
                assert all(row == rows["keep"] for row in rows.values())
        group = trial["groups"]["rapid/four"]["24000"]
        chain = [row for row in group["attempts"]["retry"] if row[:2] == [53, 1840000]]
        assert [row[2] for row in chain] == [1913958, 1945290, 1986656, 2041690]
        assert [row[-1] for row in chain] == ["revoked"] * 3 + ["cancelled"]
        assert group["stats"]["retry"]["paired"]["changes"]["error_to_correct"] == 5


def test_invalid_prediction_table_is_rejected():
    import numpy as np

    t = np.array([[1, 2]])
    stream = (np.zeros((1, 2, 12)), t, t, None)
    log = [[0, 0, 1, 1, 2, "revoked"]]
    for bad in ([], [0.4, 0.5], [None], [float("nan")], [-0.1], [1.1]):
        with pytest.raises(ValueError):
            r.predictions(stream, 1, log, None, bad)
