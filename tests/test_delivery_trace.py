"""The archived transport supplies time alone, including late and replayed rows."""

import gzip
import json
from collections import Counter
from itertools import pairwise

import pytest

from openskydive.flow import delivery_trace as dt
from openskydive.flow import metrics


def read(name):
    folder = dt.DATA / name
    return json.loads(gzip.decompress((folder / "video.json.gz").read_bytes()))


@pytest.fixture(scope="module")
def traces():
    return dt.schedules()


def test_all_eight_pairs_use_the_first_scored_paint_and_original_completion(traces):
    assert set(traces) == {"one", "four", "reordered"}
    for name, total, late in (("one", 562, 9), ("four", 1383, 14)):
        trials = [t for t in read(name)["trials"] if t["mode"] == "video"]
        assert [t["seed"] for t in trials] == list(range(27501, 27509))
        tracks = traces[name]
        assert len(tracks) == 8
        for t, track in zip(trials, tracks, strict=True):
            log = t["log"]
            origin = log["paint"][log["events"][1]["first"] - 1]
            expected = [
                (
                    round((log["paint"][r["id"] - 1] - origin) * 1000),
                    round((r["end"] - origin) * 1000),
                )
                for r in t["rows"]
            ]
            assert track == [(s, d) for s, d in expected if 0 <= s < 128 * 16_000]
            assert all(
                type(tick) is tuple
                and len(tick) == 2
                and all(type(v) is int for v in tick)
                for tick in track
            )
            assert all(s <= d for s, d in track)
            assert all(a[1] <= b[1] for a, b in pairwise(track))
        assert sum(map(len, tracks)) == total
        assert sum(d >= dt.HORIZON_US for t in tracks for _, d in t) == late
    # The first available result can refer to a later paint than the anchor.
    assert traces["one"][3][0] == (24_200, 64_120)


def test_round_before_half_open_source_filter_and_retain_late_completion():
    trial = {
        "log": {
            "paint": [99.9995, 100, 100.0005, 2147.9994, 2147.9995, 2148],
            "events": [{"first": 1}, {"first": 2}, {"first": 6}],
        },
        "rows": [
            {"id": i, "end": end}
            for i, end in enumerate([101, 102.0005, 105, 2220, 2225, 2230], 1)
        ],
    }
    assert dt._timings(trial) == [(0, 2001), (1, 5000), (2_047_999, 2_120_000)]
    trial["rows"][1]["end"] = 99
    with pytest.raises(ValueError, match="completion before"):
        dt._timings(trial)


def test_every_fifth_and_seventh_use_original_delivery_at_a_shared_ordinal():
    source = [(i * 100, i * 100 + 5) for i in range(1, 36)]
    result = dt._reorder(source)
    assert len(result) == 40
    assert result == sorted(result, key=lambda p: p[1])
    assert [d for s, d in result if s == 500] == [80_505]
    assert [d for s, d in result if s == 700] == [705, 120_705]
    assert [d for s, d in result if s == 3500] == [83_505, 123_505]
    assert source[-1] == (3500, 3505)


def test_actual_four_thread_schedules_create_out_of_order_and_duplicate_arrivals(
    traces,
):
    rows = traces["reordered"]
    assert len(rows) == 8
    for original, track in zip(traces["four"], rows, strict=True):
        assert all(a[1] <= b[1] for a, b in pairwise(track))
        assert any(a[0] > b[0] for a, b in pairwise(track))
        assert Counter(s for s, _ in track) == Counter(
            {s: 1 + int(i % 7 == 0) for i, (s, _) in enumerate(original, 1)}
        )
    assert sum(map(len, rows)) == 1578
    assert sum(d >= dt.HORIZON_US for t in rows for _, d in t) == 41
    stale = 0
    for track in rows:
        newest = -1
        for source, _ in track:
            stale += source < newest
            newest = max(newest, source)
    assert stale == 466


def test_digest_summary_and_all_raw_arms_checked_before_extraction(monkeypatch):
    monkeypatch.setitem(dt.ARCHIVES, "one", "0" * 64)
    with pytest.raises(ValueError, match="digest"):
        dt.schedules()
    record = read("one")
    with pytest.raises(ValueError, match="summary"):
        dt._validated(record, {})
    control = next(t for t in record["trials"] if t["mode"] == "pull")
    control["log"]["errors"].append("bad control")
    with pytest.raises(ValueError, match="source errors"):
        dt._validated(record, {})


def test_changed_predictions_cannot_select_which_rows_are_exposed(traces):
    record = read("four")
    for trial in record["trials"]:
        if trial["mode"] == "video":
            for row in trial["rows"]:
                row["scores"] = [1] + [0] * (len(row["scores"]) - 1)
    assert dt._validated(record, metrics.summarize(record)) == traces["four"]
