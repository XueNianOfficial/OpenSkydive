"""Distinguish original resume-only success from the first fresh response."""

import numpy as np

from openskydive.flow import activation as study
from openskydive.flow.activation_response import first_fresh, summarize


def test_stale_input_is_not_a_response_and_truth_is_at_delivery():
    # The first revision has no fresh arrival. A stale frame in the second
    # revision may not replace the observation captured at 32 ms, seen at 48.
    x = np.zeros((1, 5, 12), np.float32)
    x[0, 0, 10] = x[0, 1, 10] = 1
    now = np.array([[16000, 32000, 39000, 48000, -1]])
    source = np.array([[0, 0, 16000, 32000, -1]])
    y = np.array([[1, 1, 1, 0]])
    raw = {"a": np.array([[1, 1, 1, 1, 0]]), "b": np.zeros((1, 5), int)}
    stats = first_fresh(x, now, source, y, raw)
    assert stats["revise", "a"] == {
        "commands": 2,
        "no_frame": 1,
        "hidden": 1,
        "false": 1,
    }
    assert stats["revise", "b"] == {
        "commands": 2,
        "no_frame": 1,
        "hidden": 1,
        "abstain": 1,
    }


def test_blind_control_restores_the_original_but_never_identifies_the_replacement():
    log = study.load(study.ARCHIVE.with_name("activation.json.gz"))
    for _, rows in summarize(log):
        assert rows["resume", "blind"] == rows["resume", "full"]
        for mode in ("full", "skip"):
            res = rows["resume", mode]
            assert res["visible"] == 320
            assert res["absent_at_capture"] == res["wait_absent_at_capture"] == 273
            assert res["missed_by_reader"] == 0
            assert res["available"] == res["available_hits"] == 47
        for kind, n, correct in (("revise", 2186, 2100), ("interrupt", 1168, 1122)):
            full = rows[kind, "full"]
            assert full["visible"] == n and full["hit"] == correct
            assert full["wrong"] == 0
            for mode in ("skip", "masked", "ignore_source", *study.LIMITS):
                assert rows[kind, mode] == full
            for control in ("blind", "ignore_command"):
                assert rows[kind, control]["hit"] == 0
                assert rows[kind, control]["wrong"] > 0


def test_separate_world_change_reader_failure_and_wrong_policy():
    data = np.zeros((3, 2, 12), np.float32)
    data[:, 0, 11] = 1
    data[2, 1, 0] = 1
    now = np.tile([0, 16000], (3, 1))
    source = np.tile([-1, 0], (3, 1))
    truth = np.array([[0, 1], [1, 1], [1, 1]])
    raw = {"policy": np.array([[0, 0], [0, 0], [0, 2]])}
    c = first_fresh(data, now, source, truth, raw)["resume", "policy"]
    assert c["visible"] == 3 and c["wait"] == 2 and c["wrong"] == 1
    assert c["absent_at_capture"] == c["wait_absent_at_capture"] == 1
    assert c["missed_by_reader"] == 1
    assert c["available"] == 1 and c["available_hits"] == 0
