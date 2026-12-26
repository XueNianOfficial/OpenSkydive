import gzip
import json

import numpy as np
import pytest

from openskydive.flow import affordance as af
from openskydive.flow import affordance_model as model


def test_holdout_is_not_a_training_feature(monkeypatch):
    data = np.random.default_rng(8).random((2, 16, 4, 3, 24, 24), dtype=np.float32)
    data[0] = np.nan
    calls = []

    def fake_train(seed, x, y):
        assert np.isfinite(x).all()
        assert y.shape == (2, 16, 4)
        calls.append(x)

    monkeypatch.setattr(model, "train", fake_train)
    model.fit_fold({k: data for k in ("opaque", "disabled")}, 4, slice(1, 2))
    single, paired, change = calls
    assert not single[..., 12:].any()
    assert not change[..., :12].any()
    np.testing.assert_array_equal(single + change, paired)
    assert not paired[:, -1, :, 12:].any()


def test_shift_starts_after_reference():
    (x, y), (cold, labels) = af.histories().values()
    np.testing.assert_array_equal(cold[:, 1:], x[:, 1:])
    np.testing.assert_array_equal(cold[:, 0, 4:], x[:, 0, 4:])
    assert not cold[:, 0, :4].any() and not labels[:, 0].any()
    np.testing.assert_array_equal(labels[:, 1:], y[:, 1:])
    tabs = {k: {"reader": np.full((32, 16, 4), k == "opaque")} for k in af.SCENARIOS}
    for scenario in ("drift", "faint"):
        obs = af.stream(x, scenario, tabs, "reader")
        assert obs[:, 0, :4].all() and not obs[:, 1:, :4].any()
        np.testing.assert_array_equal(obs[:, :, 4:], x[:, :, 4:])
    assert not af.stream(cold, "cold", tabs, "reader")[:, :, :4].any()


def test_archived_regressions():
    with gzip.open(af.ev.DATA / "affordance.json.gz", "rt") as f:
        report = json.load(f)
    path = af.ev.DATA / "shift.json"
    af.verify(report, path)
    for trial in report["runs"]:
        results = trial["results"]
        assert trial["distance_cutoffs"] == [0, 0]
        for rule in ("paired", "distance", "fused"):
            assert results["unseen_disabled"][rule]["metrics"]["exact"] == 64
            assert results["drift"][rule]["metrics"]["exact"] == 0
            assert results["cold"][rule]["metrics"]["first_frame_false"] == 64
        assert results["faint"]["paired"]["metrics"]["exact"] == 12
    report["runs"][0]["distance_cutoffs"] = [9, 9]
    with pytest.raises(ValueError, match="invalid distance"):
        af.verify(report, path)
    report["runs"][0]["distance_cutoffs"] = [0, 0]
    report["runs"][1]["results"]["drift"]["distance"] = report["runs"][0]["results"][
        "drift"
    ]["paired"]
    with pytest.raises(ValueError, match="distance control"):
        af.verify(report, path)
