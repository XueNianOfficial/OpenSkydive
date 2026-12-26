import gzip
import json

import numpy as np
import pytest

from openskydive.flow import reconfirm as r


def test_global_and_local_apply_only_the_chosen_scale():
    now = np.full((2, 4, 12), 0.5, np.float32)
    anchor = now * 2
    reference = np.full((1, 4, 2), 200, np.float32)
    span = np.broadcast_to([200, 100], (2, 4, 2)).astype(np.float32)
    for name in ("paired", "screen"):
        assert (r.features(anchor, now, reference, span, name)[..., 12:] == -0.5).all()
    assert not r.features(anchor, now, reference, span, "band")[..., 12:].any()
    assert (r.features(anchor, now, reference, span * 0, "band")[..., :12] == now).all()


def test_archive_has_matched_histories_and_gap_controls():
    extra = r.ev.DATA / "reconfirm_bank.json"
    with gzip.open(r.ev.DATA / "reconfirm.json.gz", "rt") as fin:
        report = json.load(fin)
    r.verify(report, extra)
    for run in report["runs"]:
        group = run["results"]["local"]
        assert group["screen"]["score"]["exact"] == 0
        assert group["band"]["score"]["exact"] == 64
        assert group["hold"]["score"]["missing_false_actions"] == 512
        assert group["wait"]["score"]["observable_exact"] == 64
        assert group["confirm"]["score"]["observable_missed_actions"] == 214
    report["runs"][0]["results"]["global"]["wait"]["score"]["observable_exact"] = 0
    with pytest.raises(ValueError, match="incorrect score"):
        r.verify(report, extra)
