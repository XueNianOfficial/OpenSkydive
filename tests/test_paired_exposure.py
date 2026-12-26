"""Exposure matching uses adjacent design pairs and the original timing precision."""

from copy import deepcopy

import pytest

from openskydive.paired.archive import ARCHIVE, archived
from openskydive.paired.evidence import load
from openskydive.paired.exposure import pairs, sensitivity, stamp_ns


@pytest.mark.parametrize(
    "label,counts",
    [("pulse01", [(7, 0, 3), (3, 2, 2)]), ("pulse02", [(48, 20, 29), (48, 29, 31)])],
)
def test_exposure_is_a_secondary_analysis(label, counts):
    report = sensitivity(label)
    assert report == load(ARCHIVE / f"{label}-exposure.json")
    assert len(report["windows"]) == 96
    for i, ms in enumerate(("40", "75")):
        group = report["results"][ms]
        a, m, x = (group[k] for k in ("all", "matched", "excluded"))
        assert a["pairs"] == a["both_busy"] == m["pairs"] + x["pairs"] == 48
        assert (m["pairs"], m["strict"]["paced"], m["strict"]["priority"]) == counts[i]
        for key in ("strict", "pixel"):
            for field, value in a[key].items():
                assert value == m[key][field] + x[key][field]
            assert (
                a[key]["priority_minus_paced"]
                == a[key]["priority_only"] - a[key]["paced_only"]
            )
    if label == "pulse02":
        assert report["results"]["40"]["matched"]["pixel"]["priority"] == 48
        assert report["results"]["40"]["matched"]["strict"]["paced_only"] == 5


def test_matching_uses_raw_time_and_preserves_ab_ba():
    meta, rows, summary = archived("pulse02")
    design = meta["manifest"]
    records = summary["events"]
    for row in rows[:4]:
        w = row["windows"][0]
        w["ack"] = 10
        w["until"] = 50 if row["mode"] == "paced" else 51.5
    rows[2]["windows"][0]["until"] = 51.500001
    measured = list(pairs(design, rows, records))
    assert measured[0]["included"] and measured[0]["gap_ns"] == 1_500_000
    assert measured[0]["runs"] == ["p01-paced", "p02-priority"]
    assert not measured[8]["included"] and measured[8]["gap_ns"] == 1_500_001
    assert measured[8]["runs"] == ["p04-paced", "p03-priority"]
    with pytest.raises(ValueError, match="order"):
        list(pairs(design, rows[::-1], records))
    changed = deepcopy(records)
    changed[0]["index"] = 8
    with pytest.raises(ValueError, match="missing window"):
        list(pairs(design, rows, changed))
    with pytest.raises(ValueError, match="identity"):
        list(pairs(design, rows, records + records[:1]))
    with pytest.raises(ValueError, match="precision"):
        stamp_ns(0.0000001)
