"""Timing records paired within source, then within trajectory."""

import gzip
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

import pytest

from openskydive.flow import band_time as timing
from openskydive.flow.band_stream import MODES

PATH = Path(__file__).resolve().parents[1] / "research/flow/band_time.json.gz"


def fake_rounds(n=1):
    return [
        [[[100 + 10 * MODES.index(mode) + i, 9] for _ in range(n)] for mode in order]
        for i, order in enumerate(timing.ORDERS)
    ]


def test_balanced_order_covers_first_and_successor_positions():
    for j in range(4):
        assert {r[j] for r in timing.ORDERS} == set(MODES)
    edges = Counter(
        (order[i], order[i + 1]) for order in timing.ORDERS for i in range(3)
    )
    assert len(edges) == 12 and set(edges.values()) == {1}


def test_paired_differences_use_original_mode_order_per_repetition():
    rows = [{"rounds": fake_rounds(2), "sources": [0, 2]}]
    group = timing.group_summary(rows)
    assert group["paired"] == {"dense": 20, "frame": 10}
    assert group["arms"]["dense"]["reader_p50_ns"] == 101.5
    assert group["arms"]["halo"]["total_p95_ns"] == 130.5
    assert not group["gate"]


def test_total_is_median_of_paired_sums():
    rounds = fake_rounds()
    pairs = [[1, 1], [1, 100], [90, 2], [80, 40]]
    for order, r, pair in zip(timing.ORDERS, rounds, pairs, strict=True):
        r[order.index("frame")] = [pair]
    med = timing.source_medians(rounds, 1)["frame"][0]
    assert med == (40.5, 21.0, 96.5)
    assert sum(med[:2]) != med[2]


@pytest.mark.parametrize(
    ("observations", "value"),
    [([5], 5), ([0, 1], 0.95), ([24, 2, 10], 22.6), (list(range(21)), 19)],
)
def test_exact_interpolated_p95(observations, value):
    assert timing.p95(observations) == value


@pytest.mark.parametrize("bad", [True, 1.1, -1, "1", None])
def test_invalid_deltas(bad):
    rounds = fake_rounds()
    rounds[2][1][0][1] = bad
    with pytest.raises(ValueError):
        timing.source_medians(rounds, 1)


def test_missing_or_unbalanced_records_rejected():
    with pytest.raises(ValueError):
        timing.p95([])
    with pytest.raises(ValueError):
        timing.validate_rounds(fake_rounds()[:-1], 1)
    with pytest.raises(ValueError):
        timing.validate_rounds(fake_rounds(), 2)
    with pytest.raises(ValueError):
        timing.validate_rounds([r[:-1] for r in fake_rounds()], 1)
    with pytest.raises(ValueError):
        timing.summarize([])


def test_duplicate_source_or_episode_out_of_order_is_rejected():
    case, name, link, bg = next(timing.schedule())
    sources = timing.indices(case, link)
    row = {
        "split": case.layout.split,
        "index": case.layout.index,
        "scene": name,
        "link": link,
        "background": bg,
        "sources": sources,
    }
    with pytest.raises(ValueError, match="unpaired sources"):
        timing.summarize([dict(row, sources=[sources[0]] + sources)])
    with pytest.raises(ValueError, match="unexpected episode"):
        timing.summarize([dict(row, index=True)])
    with pytest.raises(ValueError, match="unexpected episode"):
        timing.summarize([row, row])


def test_frozen_measurements_bind_inputs_and_recompute_all_groups():
    digest, semantic = timing.study(timing.DEFAULT)
    with gzip.open(PATH) as source:
        raw = source.read()
    assert (
        sha256(raw).hexdigest()
        == "b39c2e12c8e5d027c54a75340c988d392da8b85aff14c95eded756f38cc4d96a"
    )
    assert digest == "c73547409d406702538d1cd1a6c8ad0686eda4f68500c8153e60f8bd1de5aad1"
    summary = timing.verify(raw, digest)
    record = json.loads(raw)
    assert len(record["episodes"]) == 768
    for ep in record["episodes"]:
        row = semantic[timing.key(ep)]
        assert ep["sources"] == [i for _, i, k in row["gate"] if k == "read"]
    assert all(group["trajectories"] == 64 for group in summary["groups"].values())
    assert len(summary["groups"]) == 12
    with pytest.raises(ValueError):
        timing.verify(raw, "0" * 64)
    record["orders"][0].reverse()
    with pytest.raises(ValueError):
        timing.verify(timing.encode(record), digest)
    record["orders"][0].reverse()
    record["summary"]["timing_passed"] = 1
    with pytest.raises(ValueError, match="summary"):
        timing.verify(timing.encode(record), digest)


def test_reject_semantic_schedule_and_summary_changes_before_timing(tmp_path):
    path = tmp_path / "altered.json.gz"
    with gzip.open(timing.DEFAULT) as src:
        study = json.load(src)

    def reject(message):
        with gzip.open(path, "wb", compresslevel=1) as dst:
            dst.write(timing.encode(study))
        with pytest.raises(ValueError, match=message):
            timing.study(path)

    study["design"][0]["end"] += 1
    reject("semantic")
    study["design"][0]["end"] -= 1
    study["episodes"][0]["gate"][-1][0] -= 1
    reject("arrival plan")
    study["episodes"][0]["gate"][-1][0] += 1
    study["summary"]["exact"]["halo"] = 1  # Compares equal to True in Python.
    reject("semantic")
