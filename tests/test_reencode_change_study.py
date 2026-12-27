"""Conservation of online evidence and first choices under delayed renewal."""

import gzip
import json
from dataclasses import replace
from itertools import product

import pytest

from openskydive.reencode import change_returns as control
from openskydive.reencode import change_study as study
from openskydive.reencode.source_pairs import Read

MS = 1_000_000


def sample(seq, source=None, column=16):
    src = source if source is not None else seq
    return seq * MS, Read(seq, src, 0, src != seq, "A", "open", (column, 16))


def test_drop_direct_and_associated_cache_only():
    frames = [
        sample(3, 1),
        sample(4),
        sample(5, 4),
        sample(7),
        sample(8, 7),
        sample(11),
        sample(12, 4),
        sample(15),
        sample(16, 15),
        sample(19),
    ]
    reports = study.decisions(frames)
    assert reports["whole"]["removed"] == []
    assert reports["thin0"]["removed"] == [4, 5, 12, 15, 16]
    assert reports["thin1"]["removed"] == [7, 8, 19]
    assert reports["thin2"]["removed"] == [11]
    assert reports["thin0"]["kept"]["direct"] == [7, 11, 19]
    assert reports["thin0"]["kept"]["change"] == [7]
    assert reports["thin1"]["kept"]["change"] == [4]
    assert all(3 not in p["removed"] for p in reports.values())
    assert 3 not in reports["whole"]["kept"]["direct"]


@pytest.mark.parametrize("phase", [0.0, False, -1, 3, "0"])
def test_no_extra_phases(phase):
    with pytest.raises(ValueError):
        list(study.thin([sample(1)], phase))


def test_all_deletion_panels_see_the_same_single_pass_log():
    frames = [sample(i, column=i) for i in range(1, 6)]
    reports = study.decisions(iter(frames))
    assert reports == study.decisions(frames)
    assert reports["thin0"]["removed"] == [1, 4]
    assert reports["thin0"]["kept"]["direct"] == [2, 3, 5]


def test_earlier_results_persist_and_timestamps_need_no_clock_origin():
    frames = [sample(i, column=16 + int(i in (8, 17, 21, 37))) for i in range(1, 42)]
    frames[12] = (13 * MS, replace(frames[12][1], kind="missing", xy=None))
    reports = study.decisions(frames)
    assert reports == study.decisions([(t - 90 * MS, r) for t, r in frames])
    for i in range(len(frames) + 1):
        prefix = study.decisions(frames[:i])
        for k, rec in prefix.items():
            assert rec["removed"] == [seq for seq in reports[k]["removed"] if seq <= i]
            for mode, ids in rec["kept"].items():
                assert ids == [seq for seq in reports[k]["kept"][mode] if seq <= i]


def test_score_does_not_replace_wrong_and_30_ms_is_excluded():
    window = {
        "ack": 100,
        "events": [
            {"seq": 5, "at": 101, "label": "wrong"},
            {"seq": 7, "at": 30 * MS + 100, "label": "strict"},
        ],
    }
    assert study.first(window, {5, 7}) == [5, "wrong", 1]
    assert study.first(window, {8}) == [None, "absent", None]
    assert not study.timely(study.first(window, {7}))
    assert study.timely([17, "strict", 30 * MS - 1])
    assert not study.timely([17, "aligned_non_strict", 30 * MS - 1])


def test_aggregate_improvement_cannot_hide_a_lost_first_success():
    ok = [1, "strict", 5 * MS]
    wrong = [1, "wrong", 5 * MS]
    gone = [None, "absent", None]
    rows = [{"direct": ok, "change": gone, "renew": ok}]
    rows.extend({"direct": wrong, "change": ok, "renew": ok} for _ in range(2))
    observed = study.metrics(rows)
    assert observed["change"]["strict"] == 2
    assert observed["change"]["strict_lost"] == observed["change"]["timely_lost"] == 1
    assert not observed["change"]["gate"]
    assert observed["renew"]["gate"]


@pytest.mark.parametrize("split", ("old", "new"))
@pytest.mark.parametrize("visible", (False, True))
def test_unseen_excursion_has_identical_visible_history(split, visible):
    layout = next(
        c.layout for c in control.band_stream.design() if c.layout.split == split
    )
    steady = control.run(layout, "steady", True, visible)
    hidden = control.run(layout, "excursion", True, visible)
    assert steady["stream"] == hidden["stream"]
    assert steady["kept"] == hidden["kept"]
    assert all(s[1] not in (5, 6) for s in hidden["stream"])
    assert (
        hidden["first"]["direct"] == hidden["first"]["renew"] == [7, "strict", 16 * MS]
    )
    assert hidden["first"]["change"] == (
        [7, "strict", 16 * MS] if visible else [None, "absent", None]
    )


@pytest.mark.parametrize("scene,visible", tuple(product(control.SCENES, (False, True))))
def test_generation_cannot_refresh_a_stale_capture(scene, visible):
    layout = control.band_stream.design()[0].layout
    first = control.run(layout, scene, False, visible)["first"]
    early = [5, "wrong" if scene == "excursion" else "aligned_non_strict", 4 * MS]
    assert first["direct"] == early
    if visible or scene != "steady":
        assert first["change"] == first["renew"] == early
    else:
        assert first["change"] == [None, "absent", None]
        assert first["renew"] == [7, "strict", 16 * MS]


def test_full_schedules_preserve_order_and_repeat_deliveries():
    for j in (0, 31, 32, 63):
        c = control.band_stream.design()[j]
        for scene in control.SCENES:
            observations = list(control.stream(c.layout, scene, False, True))
            assert len(observations) == 12
            for i in range(0, 12, 2):
                t, a = observations[i]
                u, b = observations[i + 1]
                assert a.source == b.source == i + 1 and a.xy == b.xy
                assert not a.cached and b.cached and u - t == 4 * MS
                assert a.generation == b.generation == int(t >= 20 * MS)


def test_public_and_synthetic_archives_rebuild_without_labels_in_the_filter():
    data = study.study()
    assert study.canonical(data) == gzip.decompress(study.ARCHIVE.read_bytes())
    assert not data["input_authorized"] and not data["default_changed"]
    assert len(data["synthetic"]) == 768
    earlier = json.loads(gzip.decompress(study.pairs.ARCHIVE.read_bytes()))
    reference = earlier["total"]["first"]["single"]
    for condition, panel in data["total"].items():
        for count in panel["first"].values():
            assert (
                sum(count[k] for k in study.LABELS)
                == sum(count["from_direct"].values())
                == 960
            )
            assert count["timely"] <= count["strict"]
        if condition == "whole":
            direct = panel["first"]["direct"]
            assert all(direct[k] == reference[k] for k in study.LABELS)
            assert direct["timely"] == reference["strict_under_30_ms"]
        else:
            assert panel["removed"] > 0
    for run in data["runs"]:
        panels = run["panels"]
        whole = panels["whole"]["kept"]["direct"]
        lost = [
            {seq for seq in whole if seq in panels[name]["removed"]}
            for name in ("thin0", "thin1", "thin2")
        ]
        assert set(whole) == set.union(*lost)
        assert sum(map(len, lost)) == len(whole)
        for p in panels.values():
            assert len(p["windows"]) == 8
            assert not set(p["kept"]["direct"]) & set(p["removed"])


def test_paired_first_errors_include_old_pixels_even_if_the_location_changes():
    from collections import Counter
    from hashlib import sha256

    raw = gzip.decompress(study.ARCHIVE.read_bytes())
    assert (
        sha256(raw).hexdigest()
        == "e0b7215ecb8004a0cf54b711a871184407b50ad4f75c5ecc6262a735c3a65309"
    )
    current = json.loads(raw)
    earlier = json.loads(gzip.decompress(study.pairs.ARCHIVE.read_bytes()))
    clocks = Counter()
    recovered = Counter()
    later = Counter()
    for row, prior in zip(current["runs"], earlier["runs"], strict=True):
        assert row["run"] == prior["run"]
        panel = row["panels"]["whole"]
        for result, original in zip(panel["windows"], prior["windows"], strict=True):
            events = {e["seq"]: e for e in original["events"]}
            for m, (seq, label, _) in result.items():
                if study.timely(result[m]) and not study.timely(result["direct"]):
                    recovered[m, row["group"]] += 1
                if label != "wrong":
                    continue
                reading = events[seq]
                assert reading["source_state"] != original["state"]
                assert reading["start"] < original["ack"]
                assert panel["kept"]["direct"][0] < seq
                same = reading["support"] is not None
                across = reading["end"] >= original["ack"]
                clocks[m, same, across] += 1
                if any(i > seq and e["label"] == "strict" for i, e in events.items()):
                    later[m] += 1
    assert recovered == {("change", "pulse06-R-40"): 32, ("renew", "pulse06-R-40"): 32}
    assert later["change"] == 14
    assert clocks == {
        ("direct", True, False): 90,
        ("direct", True, True): 97,
        ("direct", False, False): 26,
        ("direct", False, True): 14,
        ("change", False, False): 26,
        ("change", False, True): 14,
        ("renew", False, False): 26,
        ("renew", False, True): 14,
        ("renew", True, False): 52,
        ("renew", True, True): 26,
    }


@pytest.mark.parametrize("phase,missing", [("thin0", 44), ("thin1", 62), ("thin2", 54)])
def test_dropped_distinct_encodings_can_hide_the_whole_return(phase, missing):
    current = json.loads(gzip.decompress(study.ARCHIVE.read_bytes()))
    cases = [
        w
        for row in current["runs"]
        for w in row["panels"][phase]["windows"]
        if study.timely(w["direct"])
    ]
    assert sum(w["change"][1] == "absent" for w in cases) == missing
    assert all(w["change"][1] == "absent" or study.timely(w["change"]) for w in cases)
    assert all(study.timely(w["renew"]) for w in cases)
