import gzip
import json

import numpy as np
import pytest

from openskydive.flow import evidence as e

BANK = e.DATA / "reader_bank.json"


def test_calibration_never_sees_test_layouts_or_novel_opacity():
    scores = e.arrays(json.loads(BANK.read_text(encoding="utf8")))
    original = e.calibrate(scores)
    scores["unseen_disabled"].fill(1)
    np.testing.assert_array_equal(e.calibrate(scores), original)
    for name in ("opaque", "disabled"):
        scores[name][:16] = 0
    np.testing.assert_array_equal(e.calibrate(scores)[:16], original[:16])
    assert (e.calibrate(scores)[16:] == 2).all()


def test_stump_does_not_split_equal_scores_and_abstains_on_tie():
    assert e.threshold(np.array([0.9, 0.9]), np.array([True, False])) > 1
    assert e.threshold(np.array([0.2, 0.8, 0.5]), np.array([True, True, False])) == 0.8


def test_paired_render_and_veto_use_current_observations():
    x = np.zeros((64, 3, 12), dtype=np.float32)
    x[:, :, 4:] = 1
    x[:, :, :4] = e.MASKS[[1, 8, 2]]
    bank = np.zeros((32, 16, 4), bool)
    bank[0, 1, 0] = bank[1, 8, 3] = True
    observed = e.render_history(x, bank)
    np.testing.assert_array_equal(observed[:, :, 4:], x[:, :, 4:])
    actions = np.tile([1, 4, 0], (64, 1))
    result = e.veto(actions, observed)
    assert result[:4].tolist() == [[1, 0, 0]] * 2 + [[0, 4, 0]] * 2
    assert not result[4:].any()


def test_archived_streams_reproduce_scores_and_baseline():
    with gzip.open(e.DATA / "evidence.json.gz", "rt") as fin:
        report = json.load(fin)
    e.verify(report, BANK)
    for trial in report["runs"][1::2]:
        group = trial["suites"]["occluded"]
        assert group["opaque_raw"]["raw"]["exact"] == 64
        assert group["disabled_cal"]["raw"]["exact"] == 62
        unseen = group["unseen_disabled_cal"]
        assert unseen["raw"]["resume_false_actions"] == 112
        assert unseen["veto"]["resume_false_actions"] == 112
    report["runs"][0]["suites"]["once"]["ideal"]["raw"]["exact"] = -1
    with pytest.raises(ValueError, match="inconsistent"):
        e.verify(report, BANK)
    report["runs"][0]["suites"]["once"]["ideal"]["raw"]["exact"] = 64
    group = report["runs"][1]["suites"]["once"]
    x, y = e.resume.evaluation()["once"]
    rows = group["unseen_disabled_raw"]["predictions"]
    group["opaque_raw"] = {
        "predictions": rows,
        **e.assess(x, y, x, e.control.decisions(rows)),
    }
    with pytest.raises(ValueError, match="identical observations"):
        e.verify(report, BANK)
