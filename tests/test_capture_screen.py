"""Previous attempts remain closed even if a later passive screen passes."""

import pytest

from openskydive.capture_study import screen as s


def samples(count=61):
    return [[i * 2 * s.SECOND, False, False, False] for i in range(count)]


def test_exact_screen_boundary():
    rows = samples()
    assert s.completed(rows, limit_seconds=120) == {
        "samples": 61,
        "high_utilization": 0,
        "low_free": 0,
        "high_temperature": 0,
        "gap_resets": 0,
        "max_gap_ns": 2 * s.SECOND,
        "usable": 61,
        "longest_range": [1, 61],
        "longest_ns": 120 * s.SECOND,
        "first_eligible": 61,
        "final_streak": 61,
    }
    rows[-1][0] -= 1
    assert s.summarize(rows)["first_eligible"] is None
    with pytest.raises(ValueError, match="stopping"):
        s.completed(rows)


def test_project_boundaries():
    assert s.project([[0, 15, 24576, 79.9], [1e-9, 15.01, 24575.9, 80]]) == [
        [0, False, False, False],
        [1, True, True, True],
    ]


@pytest.mark.parametrize("value", [-1, True, 1e-10, None, float("nan"), float("inf")])
def test_invalid_original(value):
    with pytest.raises(ValueError):
        s.project([[value, 0, 30000, 50]])
    with pytest.raises(ValueError):
        s.project([[0, 101, 30000, 50]])


@pytest.mark.parametrize("bad", [[0, 0, False, False], [], {}, [1, True, True, 1]])
def test_no_coercion(bad):
    with pytest.raises(ValueError):
        s.summarize([bad, *samples()])


@pytest.mark.parametrize("j", [1, 2, 3])
def test_each_threshold_breaks_streak(j):
    rows = samples(63)
    rows[1][j] = True
    assert s.completed(rows)["first_eligible"] == 63
    with pytest.raises(ValueError, match="stopping"):
        s.completed(rows[:-1])
    assert s.completed(rows[:-1], limit_seconds=120)["first_eligible"] is None


def test_gap_breaks_streak_and_clock_must_advance():
    rows = samples(63)
    for x in rows[1:]:
        x[0] += 1
    data = s.completed(rows)
    assert data["longest_range"] == [3, 63] and data["gap_resets"] == 1
    for t in (0, 1):
        rows[4][0] = rows[3][0] - t
        with pytest.raises(ValueError):
            s.summarize(rows)


def test_early_success_or_late_data_rejected():
    with pytest.raises(ValueError, match="stopping"):
        s.completed(samples(62))
    rows = samples()
    for x in rows:
        x[0] += 1
    with pytest.raises(ValueError, match="stopping"):
        s.completed(rows, limit_seconds=120)
    for x in rows:
        x[3] = True
    stats = s.completed(rows, limit_seconds=120)
    assert stats["final_streak"] == stats["longest_ns"] == 0
    assert stats["longest_range"] is None
