"""Bind the balanced timing sample to its observations and frozen labels."""

import gzip
import json
from hashlib import sha256
from itertools import count, pairwise
from pathlib import Path

import pytest

from openskydive.flow import mask_time as panel

MEASURED = Path(__file__).resolve().parents[1] / "research/flow/mask_time.json.gz"


def test_rotation_is_balanced_by_position_and_predecessor():
    modes = panel.inputs.MEASURED
    assert modes == ("bytes", "halo", "shape", "stripe")
    for i in range(4):
        assert {o[i] for o in panel.ORDERS} == set(modes)
    assert {pair for o in panel.ORDERS for pair in pairwise(o)} == {
        (a, b) for a in modes for b in modes if a != b
    }


def fake_group(tail):
    # 20 sources. Stripe wins on the median and loses a tail if two are slow.
    raw = []
    for repeat, order in enumerate(panel.ORDERS):
        rows = []
        for name in order:
            ns = {"bytes": 200, "halo": 180, "stripe": 120, "shape": 110}[name]
            rows.append(
                [
                    [ns + repeat + (tail if name == "stripe" and i >= 18 else 0), 15]
                    for i in range(20)
                ]
            )
        raw.append(rows)
    row = {"rounds": raw, "sources": list(range(20))}
    return panel.clocks.group_summary(
        [row], orders=panel.ORDERS, candidate="stripe", references=("bytes", "halo")
    )


def test_shape_is_secondary_and_p95_can_block_median_advantage():
    first = fake_group(0)
    assert first["gate"]
    assert first["paired"] == {"bytes": -80, "halo": -60}
    assert (
        first["arms"]["shape"]["total_p50_ns"] < first["arms"]["stripe"]["total_p50_ns"]
    )
    assert fake_group(60)["gate"]
    assert not fake_group(61)["gate"]


def test_missing_extra_or_wrong_schedule_identity_is_rejected():
    spec = next(panel.inputs.schedule(panel.inputs.design(), True))
    c, scene, link, bg = spec
    row = {
        "index": 8,
        "split": "old",
        "scene": scene,
        "link": link,
        "background": bg,
        "sources": panel.clocks.indices(c, link),
    }
    for wrong in (
        dict(row, index=0),
        dict(row, split="new"),
        dict(row, background="wash"),
        dict(row, sources=row["sources"][1:]),
    ):
        with pytest.raises(ValueError):
            panel.summarize([wrong])
    with pytest.raises(ValueError):
        panel.summarize([row, row])
    with pytest.raises(ValueError):
        panel.summarize([])


def test_monotone_clock_can_be_replaced_without_changing_recognition(monkeypatch):
    spec = next(panel.inputs.schedule(panel.inputs.design(), True))
    c, name, _link, bg = spec
    ref = panel.study.trajectory(*spec, panel.inputs.paint(c, name, bg))
    monkeypatch.setattr(panel, "perf_counter_ns", count(0, 37).__next__)
    row = panel.measure(*spec, ref)
    times = row["rounds"]
    assert all(pair == [37, 37] for r in times for arm in r for pair in arm)
    with pytest.raises(ValueError, match="inputs"):
        panel.measure(*spec, dict(ref, rgb_sha256="0" * 64))
    ref["arms"]["stripe"]["work"] = "S"
    with pytest.raises(ValueError, match="timed reader"):
        panel.measure(*spec, ref)


def test_verify_all_source_ids_and_the_paired_time_summary():
    digest, records = panel.reference(panel.DEFAULT)
    with gzip.open(MEASURED) as source:
        raw = source.read()
    assert digest == "a235136be36aceed4f35265aba5bea24ee3d50e9a8122f29a28995b44c9dacf3"
    assert (
        sha256(raw).hexdigest()
        == "ff300af2200dedb261182a39f683e14994932724729562d740a7d1062780e43f"
    )
    summary = panel.verify(raw, digest)
    measured = json.loads(raw)
    assert len(measured["episodes"]) == 1024
    assert len(summary["groups"]) == 16
    assert all(g["trajectories"] == 64 for g in summary["groups"].values())
    for row in measured["episodes"]:
        expected = records[panel.clocks.key(row)]
        assert row["sources"] == [
            i for _, i, flag in expected["gate"] if flag == "read"
        ]
    measured["orders"][0].reverse()
    with pytest.raises(ValueError):
        panel.verify(panel.encode(measured), digest)
    measured["orders"][0].reverse()
    measured["summary"]["timing_passed"] = 1
    with pytest.raises(ValueError, match="summary"):
        panel.verify(panel.encode(measured), digest)


def test_design_is_checked_before_clock_reconciliation(tmp_path):
    path = tmp_path / "wrong-design.json.gz"
    with gzip.open(path, "wb") as stream:
        stream.write(panel.encode({"format": panel.study.VERSION, "design": []}))
    with pytest.raises(ValueError, match="semantic"):
        panel.reference(path)
