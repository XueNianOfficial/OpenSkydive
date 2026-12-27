"""Verify the public stripe results, corrupt inputs and exact selection boundaries."""

from copy import deepcopy
from fractions import Fraction
from hashlib import sha256
from itertools import permutations

import pytest
import torch

from openskydive.relay.model import read_grid
from openskydive.stripe_study import (
    accuracy,
    archive,
    design,
    diagnostics,
    downstream,
    replay,
    timing,
)


def worker(a, b):
    return {
        "start": a - 2,
        "bound_at": a - 1,
        "model_start": a,
        "model_end": b,
        "returned_at": b + 1,
        "end": b + 2,
        "threads": 1,
        "before_class": 1,
        "after_class": 1,
        "same_processor": False,
        "cycles": 100,
        "original": [16, 16],
        "restored": [16, 16],
        "active": [0, 16],
        "on_return": [0, 16],
    }


def call():
    return {
        "arm": "P3",
        "times": [1, 2, 3, 32, 40, 44],
        "workers": [worker(6, 20), worker(8, 26), worker(14, 21)],
        "grid": "a" * 64,
        "scores": [0.0] * 29,
        "cells": [0] * 29,
    }


def test_exact_union_and_conservation_including_ties():
    rec = call()
    for seq in permutations(rec["workers"]):
        values = timing.segments({**rec, "workers": list(seq)})
        assert values["call"] == 43
        assert values["model_sum"] == 39
        assert values["model_union"] == 20
        assert values["parallel"] == 13
        assert values["full_width"] == 6
        assert values["non_model_in_forward"] == 9
        assert values["scope_overhead_sum"] == 12
        assert values["before_first_model"] == 3
        assert values["after_last_model"] == 6
    rec["workers"] = [worker(6, 12), worker(12, 18), worker(18, 24)]
    value = timing.segments(rec)
    assert value["model_union"] == value["model_sum"] == 18
    assert value["parallel"] == value["full_width"] == 0


@pytest.mark.parametrize(
    "key,v",
    [
        ("start", True),
        ("start", 0),
        ("bound_at", 7),
        ("model_end", 6),
        ("end", 33),
        ("active", [16, 0]),
        ("on_return", [True, 16]),
        ("restored", [0, 16]),
        ("before_class", 0),
        ("after_class", True),
        ("threads", 2),
        ("cycles", 0),
        ("cycles", True),
        ("same_processor", 1),
        ("thread_id", 17),
    ],
)
def test_untrusted_worker_values(key, v):
    rec = call()
    rec["workers"][0][key] = v
    with pytest.raises(ValueError):
        timing.segments(rec)


def test_shortcuts_rejected():
    x = call()
    for t in ([0, 1, 2, 3], [0, 2, 1, 32, 40, 44], [0, 1, 2, 32, 40, False]):
        with pytest.raises(ValueError):
            timing.segments({**x, "times": t})
    with pytest.raises(ValueError, match="overlapped"):
        timing.segments({**x, "arm": "S4", "workers": x["workers"] + [worker(12, 19)]})
    with pytest.raises(ValueError, match="count"):
        timing.segments({**x, "arm": "H"})


@pytest.mark.parametrize(
    "field,value",
    [
        ("grid", "A" * 64),
        ("grid", "../" + ("a" * 61)),
        ("scores", [0.2] * 28),
        ("scores", [float("nan")] * 29),
        ("scores", [True] * 29),
        ("cells", [540] * 29),
        ("cells", [14.0] * 29),
        ("cells", [-1] * 29),
        ("extra", "metadata"),
    ],
)
def test_reject_unknown_fields_or_bad_output(field, value):
    with pytest.raises(ValueError):
        accuracy.check_call({**call(), field: value})


def test_historical_control_and_cells_even_if_not_visible():
    x = call()
    accuracy.check_call(x)
    reference = {0: x}
    y = deepcopy(x)
    y["grid"] = "b" * 64
    y["cells"][17] = 1
    calls = {a: reference for a in design.ARMS}
    calls["Z4"] = {0: y}
    pair = [x["grid"], y["grid"]]
    stats = accuracy.errors(calls, [[*pair, 0.0001, 1, 0]])
    positions = {r["grid"]: accuracy.locations(r) for r in (x, y)}
    assert all(c is None for c in positions[x["grid"]])
    changes = accuracy.compare_call(y, x, stats, positions)
    assert changes["flags_changed"] == changes["visible_cells_changed"] == 0
    assert changes["cells_changed"] == 1 and changes["grid_above_limit"] == 0
    z = deepcopy(y)
    z["grid"] = x["grid"]
    with pytest.raises(ValueError, match="colliding"):
        accuracy.compare_call(z, x, {}, positions)
    for bad in [
        [],
        [[*pair, 1e-4, 1, 1]],
        [[*pair, 1.01e-4, 1, 0]],
        [[*pair, 0, 1, 0]],
        [[*reversed(pair), 1e-5, 1, 0]],
        [[*pair, 1, 0, 1]],
        [[*pair, 1, 16201, 1]],
    ]:
        with pytest.raises(ValueError):
            accuracy.errors(calls, bad)


def test_location_and_threshold_checks_are_independent_of_tolerance():
    x = call()
    y = deepcopy(x)
    y["grid"] = "b" * 64
    for r in (x, y):
        r["scores"][12] = 0.9
        r["cells"][12] = 481
    x["scores"][0] = 0.499999
    y["scores"][0] = 0.5
    pos = {r["grid"]: accuracy.locations(r) for r in (x, y)}
    assert pos[x["grid"]][0] == ["page", [48, 528]]
    assert pos[y["grid"]][0] == ["open", [16, 16]]
    changes = accuracy.compare_call(y, x, {(x["grid"], y["grid"]): [1e-5, 1, 0]}, pos)
    assert changes["locations_changed"] == changes["flags_changed"] == 1
    assert changes["score_above_limit"] == 0
    assert accuracy.differences([1e-5, 1.0000199], [0, 1])[1] == 0
    assert accuracy.differences([1.0000001e-5, 1.0000201], [0, 1])[1] == 2


def test_directional_effects_count_images_once_and_include_abstentions():
    ref = call()
    after = deepcopy(ref)
    after["grid"] = "b" * 64
    after["scores"][0:2] = [0.8, 0.9]
    after["scores"][12] = 0.6
    after["cells"][12] = 51
    by_arm = {a: {(0, "x"): ref, (1, "x"): ref} for a in design.ARMS}
    by_arm["Z4"] = {(0, "x"): after, (1, "x"): after}
    pos = {r["grid"]: accuracy.locations(r) for r in (ref, after)}
    result = accuracy.impacts(by_arm, pos)
    assert result["H"]["changed_locations"] == 0
    assert result["Z4"]["changed_location_images"] == 1
    assert result["Z4"]["transitions"] == {"abstain_to_open": 2, "abstain_to_page": 10}
    assert result["Z4"]["classes"]["page"] == {
        "flags": 1,
        "cells": 1,
        "images": 1,
        "above_tolerance": 1,
    }
    assert result["Z4"]["first_changed_location"]["arm"] == ["open", [16, 16]]


def test_projection_exposes_original_cell_but_never_cache_frame():
    row = {
        "captures": [{"rgb": "first"}, {"rgb": "cache"}, {"rgb": "second"}],
        "readings": [
            {"source": 1, "seq": 1},
            {"source": 1, "seq": 2},
            {"source": 3, "seq": 3},
        ],
        "actions": [{"seq": 2, "goal": "B", "kind": "open", "checks": [{"seq": 3}]}],
        "commands": [{"purpose": "x", "start": 1, "seq": 2}],
        "transactions": [],
    }
    m = replay.event_inputs(row)
    assert m["delta"] == [["first", None, "x"]]
    assert m["effect"] == [["second", "first", "open B"]]
    assert m["locate"] == [["first", None, "B"]]


def test_committed_and_discarded_events_in_order_not_replayed_twice():
    cmd = {"purpose": "other_role", "logits": [7], "start": 3}
    row = {
        "commands": [cmd, {"purpose": "receipt", "at": 20}],
        "transactions": [
            {"delivery": None},
            {"delivery": {"result": "obsolete"}},
            {
                "delivery": {
                    "worker_start": 1,
                    "gate_logits": [1],
                    "candidate_logits": [2],
                    "result": "obsolete",
                }
            },
        ],
        "actions": [
            {"kind": "save", "checks": [{"raw": [1, 0, 0], "verdict": "retry"}]}
        ],
    }
    assert downstream.historical(row) == {
        "locate": [],
        "effect": [[1, 0, 0]],
        "delta": [[7]],
        "gate": [[1]],
        "candidate": [[2]],
    }
    cmd["start"] = 1
    with pytest.raises(ValueError):
        downstream.events(row)


def test_p95_and_cycle_boundaries_are_exact():
    assert timing.p95([0, 1]) == Fraction(19, 20)
    assert timing.p95([0] * 20 + [1]) == 0
    samples = {"x": {"layout": 1}, "y": {"layout": 2}}
    h = {(r, k): {"times": [0, 10_000_000]} for r in range(6) for k in samples}
    p = {k: {"times": [0, 9_000_000]} for k in h}
    assert timing.paired(samples, h, p, 4, 9)["failures"] == []
    assert timing.paired(samples, h, p, 4, 10)["failures"] == ["cycles"]
    p[5, "y"]["times"][-1] = 10_000_000
    assert timing.paired(samples, h, p, 4, 9)["failures"] == []
    p[4, "y"]["times"][-1] = 9_500_000
    assert timing.paired(samples, h, p, 4, 9)["failures"] == ["p95"]
    for i in range(4):
        p[i, "y"]["times"][-1] = 10_000_000
    assert timing.paired(samples, h, p, 4, 9)["failures"] == [
        "paired_median",
        "layout",
        "p95",
    ]
    del p[0, "x"]
    with pytest.raises(ValueError):
        timing.paired(samples, h, p, 4, 9)


def test_selection_uses_per_image_medians_and_cannot_promote_ablations():
    records = {
        a: {"failures": [], "median_image_delta_ms": d}
        for a, d in zip(design.ARMS, [0, -6, -2, -2.249, -2.25, -7], strict=True)
    }
    good = dict.fromkeys(records, True)
    assert timing.select(records, good)["next_trial"] == "P2"
    records["P4"]["median_image_delta_ms"] = -2.25000025
    assert timing.select(records, good)["next_trial"] == "P3"
    records["P3"]["failures"] = ["cycles"]
    assert timing.select(records, good)["next_trial"] == "P4"
    assert timing.select(records, {**good, "H": False}) == {
        "reference_valid": False,
        "next_trial": "H",
        "qualified": [],
    }
    assert (
        timing.select(records, {**good, "P2": False, "P4": False})["next_trial"] == "H"
    )


def test_local_fp32_pooling_digest_and_inventory(tmp_path):
    x = torch.zeros(1, 30, 18, 30)
    y = x.clone()
    y[0, 2, 6, 4] = 0.25
    data = {a: {} for a in design.ARMS}
    for arm in design.ARMS:
        grid = y if arm == "Z4" else x
        raw = grid.numpy().astype("<f4").tobytes()
        key = sha256(raw).hexdigest()
        (tmp_path / (key + ".f32")).write_bytes(raw)
        s, c = read_grid(grid.contiguous(memory_format=torch.channels_last))
        data[arm][0, "test"] = {
            "grid": key,
            "scores": s[0].tolist(),
            "cells": c[0].tolist(),
        }
    changes = accuracy.grids(tmp_path, data)
    assert changes == [[data["H"][0, "test"]["grid"], key, 0.25, 1, 1]]
    assert diagnostics.crossing([9]) == [7, 8, 9, 10, 11]
    assert diagnostics.crossing([9], 16) == [8, 9]
    assert diagnostics.crossing([], 45) == []
    pair = [(data["H"][0, "test"], data["Z4"][0, "test"])]
    geometry = diagnostics.spatial(pair, tmp_path)
    assert geometry["images"] == geometry["positions"] == 1
    assert geometry["logits"] == geometry["logits_away_from_cuts"] == 1
    assert geometry["peak_by_column"][4] == geometry["max_away_from_cuts"] == 0.25
    extra = tmp_path / "abc"
    extra.write_bytes(b"")
    with pytest.raises(ValueError, match="inventory"):
        accuracy.grids(tmp_path, data)
    extra.unlink()
    rec = data["Z4"][0, "test"]
    saved = rec["cells"][1]
    rec["cells"][1] = 0
    with pytest.raises(ValueError, match="pooling"):
        accuracy.grids(tmp_path, data)
    rec["cells"][1] = saved
    (tmp_path / (key + ".f32")).write_bytes(raw[::-1])
    with pytest.raises(ValueError, match="digest"):
        accuracy.grids(tmp_path, data)


def test_cohort_rejects_duplicate_or_mislabelled_predictions():
    row = {
        "schedule": {"seed": 416332},
        "readings": [
            {"seq": 1, "reason": "original", "source": 1, "scores": [0.4], "cells": [1]}
        ],
        "captures": [{"rgb": "fake", "seq": 1}],
    }
    batch = {"rclass01": [row, deepcopy(row)]}
    batch["rclass01"][1]["readings"][0]["cells"] = [2]
    with pytest.raises(ValueError, match="diverge"):
        design.cohort(batch)
    row["readings"][0]["source"] = 2
    with pytest.raises(ValueError, match="unmatched"):
        design.cohort(batch)
    row["schedule"]["seed"] = 416333
    with pytest.raises(ValueError, match="layout"):
        design.cohort(batch)


def test_replay_archive_is_exclusive_and_verified(tmp_path):
    spec = {"index.html": b"demo", "images/frame.png": b"demo"}
    dest = tmp_path / "view"
    result = replay.bundle(dest, spec, create=True)
    assert result == replay.bundle(dest, spec)
    with pytest.raises(FileExistsError):
        replay.bundle(dest, spec, create=True)
    (dest / "metadata").write_bytes(b"")
    with pytest.raises(ValueError, match="unexpected"):
        replay.bundle(dest, spec)
    (dest / "metadata").unlink()
    (dest / "index.html").write_bytes(b"demo2")
    with pytest.raises(ValueError, match="unexpected"):
        replay.bundle(dest, spec)


def test_published_results():
    meta, calls, result = archive.study()
    assert len(calls) == 6 and all(len(v) == 1971 for v in calls.values())
    assert meta["complete"]["blocks"] == 1971
    assert sum(r["forwards"] for r in result["measurements"].values()) == 35424
    assert sum(r["forwards"] for r in result["warmups"].values()) == 54
    assert result["selection"]["reference_valid"]
    assert result["selection"]["next_trial"] == "P4"
    assert result["selection"]["qualified"] == ["P2", "P3", "P4"]
    assert all(
        v["same_grid_calls"] == (0 if a == "Z4" else 1971)
        for a, v in result["reader_including_warmups"].items()
    )
    order = {(r, k): seq for r, k, seq in design.schedule({k for _, k in calls["H"]})}
    p = diagnostics.tails(calls, "P4", order)
    assert p["wins"] == 1966 and p["ties"] == 0
    assert [v["delta_ns"] for v in p["slowest_losses"]] == [5038600, 1236800]
    assert result["round_zero_diagnostics"]["Z4"]["transitions"] == {"open_to_page": 36}
    assert result["history"]["Z4"]["locate"]["changed"] == 0
    assert result["history"]["Z4"]["effect"]["numeric_failures"] == 55
