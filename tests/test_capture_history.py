"""Timing boundaries and post hoc read-only evidence on three sealed studies."""

from copy import deepcopy

import pytest

from openskydive.capture_study import history
from openskydive.capture_study.timeline import LIMIT, Timeline, proposals, summary
from openskydive.paired import ROOT
from openskydive.paired.evidence import load
from openskydive.paired.exposure import stamp_ns


def frames(*ranges):
    return [{"seq": i, "start": a, "end": b} for i, (a, b) in enumerate(ranges, 1)]


def wake(seq, at, xy=1, *, source=None, kind="open", generation=0, goal="A"):
    src = seq if source is None else source
    return {
        "seq": seq,
        "source": src,
        "read": {"cached": src != seq},
        "generation": generation,
        "decision": {"at": at, "goal": goal, "xy": [xy, 1], "kind": kind},
    }


def test_remaining_work_and_idle_gap_are_separate():
    clock = Timeline(frames((1, 11), (13, 23), (24, 40)))
    assert clock.split(stamp_ns(1))["seq"] == 1
    assert clock.split(stamp_ns(5)) == {
        "seq": 2,
        "in_flight": True,
        "remaining": stamp_ns(6),
        "gap": stamp_ns(2),
        "wait": stamp_ns(8),
        "capture": stamp_ns(10),
        "return": stamp_ns(18),
    }
    gap = clock.split(stamp_ns(11))
    assert not gap["in_flight"] and gap["remaining"] == 0
    assert clock.split(stamp_ns(12))["gap"] == stamp_ns(1)
    assert clock.split(stamp_ns(13))["wait"] == 0
    with pytest.raises(ValueError, match="no capture"):
        clock.split(stamp_ns(24) + 1)
    with pytest.raises(ValueError, match="split"):
        summary([{**gap, "wait": 42}])


def test_deadline_from_query_is_strict_even_when_capture_fits():
    c = Timeline(frames((0, 12), (12, 31)))
    samples = [c.split(stamp_ns(1) + n) for n in (-1, 0, 1)]
    assert samples[1]["return"] == LIMIT
    assert summary(samples)["capture"]["under_30_ms"] == 3
    assert summary(samples)["return"]["under_30_ms"] == 1


@pytest.mark.parametrize(
    "rows",
    [
        [],
        frames((-1, 0)),
        frames((2, 1)),
        frames((0, 1), (0.99, 2)),
        [{"seq": True, "start": 1, "end": 2}],
        [{"seq": 2, "start": 1, "end": 2}],
        frames((0, 0.0000001)),
    ],
)
def test_incomplete_or_nonserial_streams_are_out_of_scope(rows):
    with pytest.raises(ValueError):
        Timeline(rows)


def test_movement_filter_uses_only_the_adjacent_real_open_and_latest_source():
    clock = Timeline(frames(*((i, i + 1) for i in range(12))))
    stream = [
        wake(1, 1),
        wake(2, 2, 2),
        wake(3, 3, 2, source=2),
        wake(4, 4, 3, goal="B"),
        wake(5, 5, 4, goal="B", generation=1),
        wake(6, 6, kind="missing"),
        wake(7, 7, 5),
        wake(8, 8, 6, kind="page"),
        wake(9, 9, 7),
        wake(10, 11, 8),  # #11 returned at the decision timestamp.
        wake(11, 11.5, 8),
        wake(12, 12, 9),
    ]
    before = deepcopy(stream)
    out = proposals(clock, stream)
    assert [q["seq"] for q in out["moved"]] == [2, 12]
    assert [q["seq"] for q in out["latest"]] == [1, 2, 4, 5, 7, 9, 11, 12]
    assert len(out["all"]) == 11 and stream == before
    for n in range(1, 13):
        # A later proposal cannot change a decision on a prefix.
        prefix = proposals(clock, stream[:n])
        assert all(prefix[k] == [q for q in out[k] if q["seq"] <= n] for k in out)


@pytest.mark.parametrize(
    "wakes",
    [
        [wake(1, 0.99)],
        [wake(1, 1, source=0)],
        [wake(1, 2, source=2)],
        [wake(True, 1)],
        [wake(2, 2), wake(1, 3)],
        [wake(1, 3), wake(2, 2)],
        [{**wake(2, 2, source=1), "read": {"cached": False}}],
    ],
)
def test_unavailable_or_inconsistent_awaited_frame(wakes):
    with pytest.raises(ValueError):
        proposals(Timeline(frames((0, 1), (1, 2))), wakes)


def test_refuse_wrong_bytes_before_parsing_gzip(tmp_path):
    raw = tmp_path / "other.gz"
    raw.write_bytes(b"other")
    with pytest.raises(ValueError, match="archive"):
        history.frozen(raw, "0" * 64)


def test_sealed_studies_do_not_gain_a_new_decision_clock():
    data = history.analyze()
    assert data == load(ROOT / "research/capture/history.json")
    h = data["reader_H"]
    assert h["in_flight"] == 260 and h["prior_ends_by_return"] == 261
    assert h["prior_starts_after_query"] == h["same_rgb"] == h["n"] == 264
    assert h["capture_start_to_issue"]["under_30_ms"] == 199
    assert h["query_to_issue"]["under_30_ms"] == 49
    cells = [*data["pulse05"].values(), *data["pulse06"].values()]
    assert sum(x["n"] for x in cells) == sum(x["in_flight"] for x in cells) == 960
    assert (
        sum(x["capture_started_after_first_proposal"]["under_30_ms"] for x in cells)
        == 10
    )
    assert sum(x["strict_source_after_first_proposal"]["n"] for x in cells) == 229
    assert (
        sum(x["strict_source_after_first_proposal"]["under_30_ms"] for x in cells) == 0
    )
    for x in cells:
        for k, result in x["first_retained"].items():
            assert sum(result["changes"].values()) == x["n"]
            expected = "aligned_non_strict" if k == "all" else "absent"
            assert result["static"] == {expected: x["n"] // 8}
    assert data["pulse06"]["F-40"]["first_retained"]["moved"]["changes"]["wrong"] == 1
    assert data["pulse06"]["R-40"]["first_retained"]["latest"]["changes"]["wrong"] == 62
