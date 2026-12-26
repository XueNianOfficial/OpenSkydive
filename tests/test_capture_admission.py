"""No browser or board: replay threshold bits and the unscored attempts."""

import pytest

from openskydive.capture_study import admission as a


def test_failed_attempts():
    data = a.verify()
    first, second, third = data.values()
    assert first["first_eligible"] == 719
    assert first["longest_eligible_inclusive_sample_range"] == [571, 719]
    assert first["longest_eligible_seconds"] == 30.0518094
    assert second["first_eligible"] is None
    assert second["longest_eligible_seconds"] == 17.7097866
    assert second["longest_eligible_inclusive_sample_range"] == [233, 320]
    assert [
        second[k]
        for k in (
            "within_limits",
            "high_load_only",
            "low_free_only",
            "high_load_and_low_free",
        )
    ] == [374, 10, 187, 315]
    assert third == {
        "within_limits": 540,
        "high_load_only": 343,
        "low_free_only": 0,
        "high_load_and_low_free": 0,
        "maximum_gap_seconds": 0.2161681,
        "longest_eligible_seconds": 13.4622307,
        "longest_eligible_inclusive_sample_range": [56, 122],
        "first_eligible": None,
    }


def test_no_missing_tail_or_projection_swap(monkeypatch):
    first, last = a.PROJECTIONS.items()
    for projected in ([first], [last, first]):
        monkeypatch.setattr(a, "PROJECTIONS", dict(projected))
        with pytest.raises(ValueError):
            a.verify()


def test_thresholds_and_nanoseconds():
    samples = [
        [0.000000001, 15, 0, 20480, 68.7, 122],
        [0.21, 15.1, 0, 20479.9, 67.9, 126],
    ]
    assert a.project(samples) == [[1, False, False], [210000000, True, True]]
    for value in (-1, True, 0.0000000001, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            a.project([[value, *samples[0][1:]]])
    for value in (None, [1], [0, 101, 0, 0, 0, 0]):
        with pytest.raises(ValueError):
            a.project([value])


def test_strict_timeout_and_reset_on_gap():
    def ten_intervals(start):
        return [[start + i * 3 * a.SECOND, False, False] for i in range(11)]

    deadline = 150 * a.SECOND
    assert a.summarize(ten_intervals(deadline))["first_eligible"] is None
    assert a.summarize(ten_intervals(deadline - 1))["first_eligible"] == 11
    data = [[0, False, False], *ten_intervals(3 * a.SECOND + 1)]
    result = a.summarize(data)
    assert result["first_eligible"] is None
    assert result["longest_eligible_inclusive_sample_range"] == [3, 12]
    assert result["longest_eligible_seconds"] == 27


@pytest.mark.parametrize("bad", [[1, False, True], [1, True, False], [1, True, True]])
def test_either_threshold_resets(bad):
    rows = [[i * a.SECOND, False, False] for i in range(33)]
    rows[1] = bad
    assert a.summarize(rows)["first_eligible"] == 33
    assert a.summarize(rows[:-1])["first_eligible"] is None


@pytest.mark.parametrize(
    "bad",
    [
        [1, False, True],
        [0, False, True],
        [2, 0, False],
        [2, False, 0],
        [True, True, True],
        [3, True, True, 3],
        {},
    ],
)
def test_fail_closed(bad):
    with pytest.raises(ValueError):
        a.summarize([[1, False, False], bad])
