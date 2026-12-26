"""One in-flight resume proposal, with decisions limited to the delivered prefix."""

import numpy as np
import pytest

from openskydive.flow.deadline_stream import build
from openskydive.flow.revisions import queue

STEP = 16_000
RULES = ("keep", "veto", "retry", "learned")


def unexpected_prediction(*args):
    pytest.fail(f"Predictor consulted without a live contradiction: {args}")


def stream(positive_slots, packets, *, commands=(), slots=8):
    """Focus on object four, with a permanently visible distractor in slot one."""
    obs = np.zeros((2, slots, 12), dtype=np.float32)
    obs[:, :, 0] = 1
    obs[:, positive_slots, 3] = 1
    obs[:, 1, 11] = 1
    for slot, kind in commands:
        obs[:, slot, kind] = 1
    data, times, sources = build(obs, [packets], "arrival")
    actions = np.zeros_like(times)
    actions[0, data[0, :, 3] > 0] = 4
    return data, times, sources, actions


@pytest.mark.parametrize(
    "rule,expected", [("keep", "sent"), ("veto", "revoked"), ("retry", "revoked")]
)
@pytest.mark.parametrize("offset", [-1, 0, 1])
def test_contradiction_cutoff_is_inclusive(rule, expected, offset):
    # The negative picture was drawn before the deadline in all three cases.
    args = stream([1], [(17_000, 18_000), (32_000, 34_000 + offset)])
    result = queue(*args, STEP, rule, 8 * STEP)
    assert result == [[0, STEP, 18_000, 17_000, 4, expected if offset <= 0 else "sent"]]


@pytest.mark.parametrize("rule", RULES)
@pytest.mark.parametrize("lag", [30_000, 30_001])
def test_command_at_or_before_deadline_beats_even_an_earlier_contradiction(rule, lag):
    args = stream(
        [1, 4],
        [(17_000, 18_000), (32_000, 34_000), (64_000, 65_000)],
        commands=[(3, 10)],
    )
    assert queue(*args, lag, rule, 8 * STEP, unexpected_prediction) == [
        [0, STEP, 18_000, 17_000, 4, "cancelled"]
    ]


@pytest.mark.parametrize("rule", RULES)
def test_same_target_new_resume_cancels_and_rearms_on_the_same_tick(rule):
    args = stream(
        [1, 3, 4],
        [(17_000, 18_000), (48_000, 48_000), (64_000, 65_000)],
        commands=[(3, 11)],
    )
    assert queue(*args, 30_000, rule, 8 * STEP, unexpected_prediction) == [
        [0, STEP, 18_000, 17_000, 4, "cancelled"],
        [0, 48_000, 48_000, 48_000, 4, "sent"],
    ]


@pytest.mark.parametrize("rule", RULES)
@pytest.mark.parametrize(
    "lag,status", [(0, "sent"), (29_999, "sent"), (30_000, "cancelled")]
)
def test_end_is_exclusive_even_with_no_further_arrivals(rule, lag, status):
    args = stream([1], [(17_000, 18_000)], slots=3)
    assert queue(*args, lag, rule, 3 * STEP, unexpected_prediction) == [
        [0, STEP, 18_000, 17_000, 4, status]
    ]


@pytest.mark.parametrize("rule", RULES)
def test_expiry_overrides_an_observed_contradiction(rule):
    args = stream([1], [(17_000, 18_000), (32_000, 34_000)], slots=3)
    assert queue(*args, 30_000, rule, 3 * STEP, unexpected_prediction) == [
        [0, STEP, 18_000, 17_000, 4, "cancelled"]
    ]


@pytest.mark.parametrize("rule", RULES)
def test_wait_until_the_proposed_object_is_observed(rule):
    args = stream([2], [(16_000, 18_000), (32_000, 33_000)])
    # The model proposes object four during a frame showing only object one.
    args[3][0, 1] = 4
    assert queue(*args, STEP, rule, 8 * STEP, unexpected_prediction) == [
        [0, STEP, 33_000, 32_000, 4, "sent"]
    ]


@pytest.mark.parametrize("rule", RULES)
def test_only_latest_evidence_matters_and_success_consumes_resume(rule):
    args = stream(
        [1, 3, 4, 5],
        [
            (17_000, 18_000),
            (32_000, 34_000),
            (48_000, 50_000),
            (64_000, 65_000),
            (80_000, 81_000),
        ],
    )
    assert queue(*args, 32_000, rule, 8 * STEP, unexpected_prediction) == [
        [0, STEP, 18_000, 17_000, 4, "sent"]
    ]


def test_retry_waits_past_due_and_can_be_revoked_more_than_once():
    args = stream(
        [1, 3, 5, 6],
        [
            (17_000, 18_000),
            (32_000, 34_000),
            (48_000, 50_000),
            (64_000, 66_000),
            (80_000, 82_000),
            (96_000, 98_000),
        ],
    )
    # Another positive action at each exact deadline cannot start a retry.
    args[3][0, np.isin(args[1][0], [34_000, 66_000])] = 1
    expected = [
        [0, STEP, 18_000, 17_000, 4, "revoked"],
        [0, STEP, 50_000, 48_000, 4, "revoked"],
        [0, STEP, 82_000, 80_000, 4, "sent"],
    ]
    assert queue(*args, STEP, "veto", 8 * STEP) == expected[:1]
    assert queue(*args, STEP, "retry", 8 * STEP) == expected
    calls = []

    def predict(*args):
        calls.append(args)
        return 0.1

    assert queue(*args, STEP, "learned", 8 * STEP, predict) == expected
    assert calls == [(0, 2, 4, 34_000), (0, 4, 4, 66_000)]


@pytest.mark.parametrize(
    "probability,status", [(0.499, "revoked"), (0.5, "sent"), (0.9, "sent")]
)
def test_learned_gate_gets_last_delivered_column_and_original_target(
    probability, status
):
    args = stream(
        [1, 3],
        [(17_000, 18_000), (32_000, 33_000), (33_500, 34_000), (48_000, 49_000)],
    )
    calls = []

    def predict(*args):
        calls.append(args)
        return probability

    result = queue(*args, STEP, "learned", 8 * STEP, predict)
    expected = [[0, STEP, 18_000, 17_000, 4, status]]
    if status == "revoked":
        expected.append([0, STEP, 49_000, 48_000, 4, "sent"])
    assert result == expected
    assert calls == [(0, 3, 4, 34_000)]


def test_padding_and_old_sources_cannot_supply_new_evidence():
    obs = np.zeros((4, 5, 12), dtype=np.float32)
    obs[:, :, :4] = 1
    obs[:, 1, 11] = 1
    tracks = [
        [(1, 10_000), (15_999, 16_001), (28_000, 29_000), (44_000, 46_000)],
        [(16_000, 16_500)],
    ]
    data, times, sources = build(obs, tracks, "arrival")
    assert times[2, -1] == -1
    actions = np.full_like(times, 2)
    actions[1] = 0
    assert queue(
        data, times, sources, actions, STEP, "learned", 5 * STEP, unexpected_prediction
    ) == [
        [0, STEP, 29_000, 28_000, 2, "sent"],
        [2, STEP, 16_500, 16_000, 2, "sent"],
        [3, STEP, 16_500, 16_000, 2, "sent"],
    ]


@pytest.mark.parametrize(
    "case", ["future", "duplicate", "gap", "outside", "bad_action"]
)
def test_reject_invalid_live_stream_before_prediction(case):
    data, times, sources, actions = stream([1], [(17_000, 18_000), (32_000, 34_000)])
    if case == "future":
        sources[0, 2] = times[0, 2] + 1
    elif case == "duplicate":
        times[0, 2] = times[0, 1]
        sources[0, 2] = times[0, 2]
    elif case == "gap":
        times[0, 1] = -1
    elif case == "outside":
        times[0, 2] = 8 * STEP
    else:
        actions[0, 1] = 5
    with pytest.raises(ValueError):
        queue(
            data,
            times,
            sources,
            actions,
            STEP,
            "learned",
            8 * STEP,
            unexpected_prediction,
        )


@pytest.mark.parametrize("p", [float("nan"), float("inf"), -0.1, 1.1])
def test_invalid_prediction_cannot_approve_action(p):
    args = stream([1], [(17_000, 18_000), (32_000, 34_000)])
    with pytest.raises(ValueError, match="probability"):
        queue(*args, STEP, "learned", 8 * STEP, lambda *args: p)


def test_long_retry_chain_only_counts_one_terminal_cancellation():
    from openskydive.flow.revisions import metrics

    slots = 12
    obs = np.zeros((1, slots, 12), np.float32)
    obs[0, 1, 11] = 1
    y = np.zeros((1, slots), int)
    y[0, 4] = y[0, 9] = 4
    log = [
        [0, STEP, (2 * j + 1) * STEP, (2 * j + 1) * STEP, 4, "revoked"]
        for j in range(3)
    ]
    log.append([0, STEP, 11 * STEP, 11 * STEP, 4, "cancelled"])
    result = metrics(obs, y, log, STEP)
    assert result["terminal"]["cancelled"] == 1
    assert result["terminal"]["issued"] == 0
    assert result["paired"]["changes"]["error_to_stopped"] == 1
    assert result["paired"]["max_attempts"] == 4
    assert result["paired"]["extra_wait_ms"] == [None, None]
