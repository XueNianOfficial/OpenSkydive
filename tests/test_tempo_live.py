"""The foreground must not adopt even a single tick before the shared answer."""
from concurrent.futures import Future

import pytest

from openskydive.tempo.live import MockGuard, _decode
from openskydive.tempo.score_language import semantic_summary


def test_guard_may_only_decline_or_accept():
    future = Future()
    future.set_result(dict(prediction="time", logits=[0, 0, 0, 0, 1, 0]))
    row = _decode(MockGuard(), "计时检查", future)
    assert row["decisions"]["agree"] == "unsure"
    assert row["probe_start_ns"] <= row["probe_done_ns"] <= row["decide_start_ns"] <= row["ready_ns"]

    class Redirect(MockGuard):
        def decide(self, probe, logits):
            return {**super().decide(probe, logits), "agree": "first"}

    with pytest.raises(RuntimeError):
        _decode(Redirect(), "计时检查", future)


def test_filtered_correct_clear_and_filtered_ambiguous_are_separate():
    sample = dict(raw="hold", confidence="hold", lexical="hold", learned="hold",
                  agree="unsure", reject="unsure", small="unsure")
    summary = semantic_summary([dict(sample, truth="hold"), dict(sample, truth="unsure")])
    assert summary["agree"]["filtered_right"] == summary["agree"]["filtered_wrong"] == 1
    assert summary["agree"]["clear_correct"] == 0 and summary["raw"]["unclear_accepted"] == 1
