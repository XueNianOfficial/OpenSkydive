"""Synthetic evidence only: no original pictures or model weights."""

from copy import deepcopy
from hashlib import sha256

import numpy as np
import pytest
import torch

from openskydive.effect_study import (
    collect,
    features,
    inference,
    inputs,
    metrics,
    numerics,
    verification,
)
from openskydive.effect_study.boundary import TAGS, Trace, relation, selected
from openskydive.stripe_study import downstream


def test_start_inclusive_and_return_exactly_on_boundary():
    frames = [(2, 10), (10, 11), (15, 20), (20, 25)]
    groups = selected(frames, 10, 20)
    assert tuple(groups) == TAGS
    assert groups == {
        "during": [2, 3],
        "cross_issue": [],
        "cross_sent": [],
        "first_during": [2],
        "last_complete": [3],
        "last_return": [3],
        "first_after": [4],
    }


def test_one_long_capture_can_cross_both_clocks_but_has_one_identity():
    groups = selected([(5, 25)], 10, 20)
    assert groups["cross_issue"] == groups["cross_sent"] == [1]
    assert not any(groups[k] for k in TAGS if not k.startswith("cross_"))
    assert len({i for group in groups.values() for i in group}) == 1


def test_last_return_is_separate_from_eligible_complete_during_dispatch():
    groups = selected([(2, 8), (9, 12), (13, 30), (31, 40)], 10, 20)
    assert groups["cross_issue"] == groups["last_return"] == [2]
    assert groups["cross_sent"] == groups["during"] == [3]
    assert groups["first_after"] == [4]
    assert groups["last_complete"] == []


def test_clock_order_and_gaps():
    with pytest.raises(ValueError, match="reversed"):
        selected([], 21, 20)
    with pytest.raises(ValueError, match="serial"):
        selected([(2, 11), (10, 21)], 10, 20)
    with pytest.raises(ValueError, match="serial"):
        selected([(1, 2), (20, 15)], 10, 20)
    groups = selected([(1, 2), (23, 32)], 10, 20)
    assert groups["last_return"] == [1] and groups["first_after"] == [2]
    assert groups["during"] == groups["cross_sent"] == groups["cross_issue"] == []


def test_pixel_relations():
    assert relation("x", "x", "x") == "both"
    assert relation("x", "x", "y") == "before_only"
    assert relation("x", "y", "x") == "verified_only"
    assert relation("x", "y", "z") == "neither"
    assert relation("x", "y", "y") == "neither"


@pytest.mark.parametrize("clock", [0.0, None, True, 1.5, "123"])
def test_invalid_clock_type(clock):
    with pytest.raises(ValueError):
        selected([(2, 3)], clock, 20)
    with pytest.raises(ValueError):
        selected([(2, clock)], 1, 20)


def test_zero_dispatch_and_ties():
    g = selected([(0, 2), (2, 2), (2, 3)], 2, 2)
    assert not g["during"] and not g["cross_issue"] and not g["cross_sent"]
    assert g["last_return"] == g["first_after"] == [2]


def history():
    def obs(seq, source, start, generation, signal):
        return {
            "seq": seq,
            "source": source,
            "reason": "cache" if seq != source else "normal",
            "source_start": captures[source - 1]["start"],
            "generation": generation,
            "signal_generation": signal,
            "signal_closing": False,
            "version_at_entry": 1,
            "entry_seq": seq,
            "entry": start,
            "start": start,
            "end": start + 2,
            "published_at": start + 3,
        }

    def read(seq, after, previous, end, generation):
        return {
            "seq": seq,
            "source": seq,
            "after": after,
            "boundary": after,
            "min_seq": previous,
            "generation": generation,
            "end": end,
        }

    b, v, other = "b" * 64, "a" * 64, "c" * 64
    captures = [
        {"seq": seq, "start": start, "end": end, "rgb": rgb}
        for seq, (start, end, rgb) in enumerate(
            ((1, 3, b), (7, 11, b), (12, 15, other), (16, 23, v), (24, 26, v)), 1
        )
    ]
    probabilities = [0.9, 0.05, 0.05]
    return {
        "captures": captures,
        "readings": [
            obs(1, 1, 3, 0, 0),
            obs(2, 2, 11, 0, 1),
            obs(3, 2, 15, 0, 1),
            obs(5, 5, 26, 2, 2),
        ],
        "reads": [read(1, 0, 0, 7, 0), read(5, 20, 1, 30, 2)],
        "rejects": [],
        "producer_end": {"closing_at": 40, "unpublished": []},
        "actions": [
            {
                "goal": "A",
                "kind": "open",
                "input": [16, 16],
                "version": 1,
                "seq": 1,
                "checks": [
                    {"seq": 5, "verdict": "accept", "raw": probabilities, "at": 33}
                ],
                "issue": 10,
                "sent": 20,
            }
        ],
        "boundaries": [
            {"phase": "issue", "version": 1, "at": 10, "generation": 1},
            {"phase": "sent", "version": 1, "at": 20, "generation": 2},
        ],
        "effects": [
            {"start": 31, "end": 32, "verdict": "accept", "raw": probabilities}
        ],
        "timings": {"cpu_reader": [{"start": x, "end": x + 1} for x in (4, 12, 27)]},
    }


def synthetic(data=None):
    t = Trace(history() if data is None else data)
    a = t.action(
        0,
        {"proposal": 0, "start": 0, "end": 34, "version": 1},
        {"opens": ["A"]},
        {"window": "B", "outcome": "applied", "event": "A"},
    )
    return {
        "batch": "rpage01",
        "arm": "H",
        "key": [1, 416332, "synthetic", 0, 0, 0],
        **a,
    }


def test_real_source_and_cached_delivery_are_different():
    a = synthetic()
    assert a["groups"] == {
        "during": [3, 4],
        "cross_issue": [2],
        "cross_sent": [4],
        "first_during": [3],
        "last_complete": [3],
        "last_return": [3],
        "first_after": [5],
    }
    assert [x["seq"] for x in a["images"]] == [2, 3, 4, 5]
    prior, cached, skipped, after = a["images"]
    assert cached["relation"] == "neither" and cached["view"]["source"] == 2
    assert cached["view"]["source_rgb"] == prior["rgb"] != cached["rgb"]
    assert cached["view"]["reader"] is None
    assert cached["view"]["source_reader"] == prior["view"]["reader"]
    assert cached["from_sent"] == [-8_000_000, -5_000_000, -2_000_000]
    assert skipped["view"] is None and skipped["from_issue"][2] is None
    assert (
        after["view"]["source_start"] == 24_000_000
        and after["view"]["read"] == 30_000_000
    )
    assert a["verified"]["seq"] == after["seq"] == 5
    assert len(inputs.gallery([a])) == 3
    assert [k for k, _, _ in inputs.cases(a)] == ["BV", *(["BX"] * 4), "BB", "VV", "VB"]


def test_missing_signal_is_only_a_discard():
    data = history()
    last = data["readings"][-1]
    data["reads"].pop()
    data["producer_end"]["closing_at"] = 27
    data["producer_end"]["unpublished"] = [5]
    for k in ("signal_generation", "signal_closing", "published_at"):
        del last[k]
    picture = Trace(data).picture(5, 10, 20)
    assert picture["view"]["published"] is None and picture["from_sent"][-1] is None
    with pytest.raises(ValueError, match="unbound"):
        synthetic(data)
    data["producer_end"]["unpublished"] = []
    with pytest.raises(ValueError, match="discard"):
        Trace(data).picture(5, 10, 20)


@pytest.mark.parametrize(
    "path,value",
    [
        (("actions", 0, "seq"), 2),
        (("actions", 0, "goal"), "B"),
        (("actions", 0, "version"), 2),
        (("actions", 0, "checks", 0, "verdict"), "retry"),
        (("boundaries", 1, "generation"), 3),
        (("boundaries", 1, "at"), 19),
        (("effects", 0, "start"), 29),
        (("readings", 3, "signal_generation"), 3),
        (("readings", 3, "source_start"), 21),
        (("readings", 3, "signal_closing"), True),
        (("readings", 3, "published_at"), 31),
        (("readings", 3, "reason"), "cache"),
        (("readings", 1, "published_at"), 12),
        (("reads", 1, "boundary"), 25),
        (("reads", 1, "after"), 19),
        (("reads", 1, "min_seq"), 0),
        (("reads", 1, "generation"), 1),
        (("reads", 1, "seq"), 1),
        (("reads", 1, "source"), 4),
        (("producer_end", "closing_at"), 28),
        (("captures", 0, "seq"), 3),
        (("captures", 3, "end"), 25),
    ],
)
def test_action_rejects_misbound_or_stale_evidence(path, value):
    data = history()
    parent = data
    for k in path[:-1]:
        parent = parent[k]
    parent[path[-1]] = value
    with pytest.raises(ValueError):
        synthetic(data)


def series(a, distinct=False):
    images = [
        {
            "rgb": key,
            "grid": str(i) * 64,
            "scores": [0.875] + [0.0] * 28,
            "cells": [0] * 29,
        }
        for i, key in enumerate(inputs.gallery([a]))
    ]
    if distinct:
        for r in images:
            if r["rgb"] == a["verified"]["rgb"]:
                r["scores"][13] = 1.0
    views = {r["rgb"]: downstream.view(r) for r in images}

    def fake(b, v, goal, kind):
        assert goal.tolist() == [0] and kind.tolist() == [1]
        assert b.shape == v.shape == (1, 29)
        idx = [0, 13, 25, 26, 27, 28]
        x = fake.net[0](
            torch.cat((b[:, idx], v[:, idx], torch.tensor([[0.0, 1.0, 0.0]])), 1)
        )
        z = torch.tensor([[np.log(18.0), 0.0, 0.0]], dtype=torch.float32)
        return z if not distinct or x[0, 7] else z.flip(1)

    fake.net = [torch.nn.Identity()]
    calls = [inference.decision(fake, views, a, *case) for case in inputs.cases(a)]
    assert not fake.net[0]._forward_pre_hooks
    return images, [{"identity": inputs.identity(a), "calls": calls}]


def test_verification_keeps_unique_inputs_and_repeated_calls():
    a = synthetic()
    images, results = series(a)
    summary = verification.check({}, [a], images, results, [])
    assert summary["reader"]["without_original"] == 3
    assert summary["effect"]["calls"] == 8 and summary["effect"]["unique_inputs"] == 5
    assert summary["effect"]["unique_affine_inputs"] == 1
    assert summary["effect"]["BX"] == 4
    assert summary["effect"]["softmax_max"] < 1e-6
    assert summary["effect"]["original_probability_max"] < 1e-6
    a["original_probabilities"] = [0.8, 0.1, 0.1]
    with pytest.raises(ValueError, match="online"):
        verification.check({}, [a], images, results, [])


@pytest.mark.parametrize(
    "mutation",
    [
        "identity",
        "seq",
        "role",
        "probability",
        "location",
        "extra",
        "feature",
        "negative_zero",
        "non_fp32",
        "nan",
        "verdict",
        "duplicate",
        "omission",
        "repeated_inputs",
    ],
)
def test_binding_of_offline_predictions(mutation):
    a = synthetic()
    images, results = series(a)
    r = results[0]
    c = r["calls"][1]
    if mutation == "identity":
        r["identity"][-1] = False
    elif mutation == "seq":
        c["seq"].reverse()
    elif mutation == "role":
        c["pair"] = "BV"
    elif mutation == "probability":
        c["probabilities"][0] = 0.75
    elif mutation == "location":
        c["locate"][1][0] = 17
    elif mutation == "extra":
        c["other"] = "unexpected"
    elif mutation == "feature":
        c["features"][7] = 1.0
    elif mutation == "negative_zero":
        c["features"][2] = -0.0
    elif mutation == "non_fp32":
        c["features"][0] += 1e-12
    elif mutation == "nan":
        c["logits"][1] = float("nan")
    elif mutation == "verdict":
        c["verdict"] = "retry"
    elif mutation == "duplicate":
        images[1] = deepcopy(images[0])
    elif mutation == "omission":
        r["calls"].pop()
    else:
        c["logits"] = [v + 1.0 for v in c["logits"]]
    with pytest.raises(ValueError):
        verification.check({}, [a], images, results, [])


def test_float64_pool_retains_background_first_site_and_channel_order():
    grid = np.zeros((1, 30, 18, 30), dtype=np.float32)
    grid[:, 0, 0, 0] = 200
    grid[:, 7, -1, -1] = 300
    scores, cells = numerics.pool(grid)
    assert cells[6] == 539 and scores[6] == 1.0
    assert cells[0] == 1 and scores[0] == 1 / 30


def test_independent_affine_order_and_goal_indices():
    weights = [
        (np.eye(15), np.zeros(15)),
        (np.eye(15), np.zeros(15)),
        (np.eye(15)[[1, 7, 12]], np.zeros(3)),
    ]
    before, after = [0.0] * 29, [0.0] * 29
    before[24] = 0.25
    after[24] = 0.65
    z, p = numerics.forward(weights, before, after, 11, "page")
    assert np.allclose(p.sum(), 1) and z[2] > z[1] > z[0] > 0
    z, p = numerics.forward(weights, before, after, 11, "open")
    assert z[1] > z[0] > z[2] == 0


def test_exclusive_storage_preserves_partial_run_and_refuses_reuse(tmp_path):
    a = synthetic()
    raw = b"synthetic"
    key = sha256(raw).hexdigest()

    def incomplete():
        yield {"grid": key}, raw
        raise RuntimeError("deliberate stop")

    with pytest.raises(RuntimeError, match="deliberate"):
        collect.save(tmp_path, [a], incomplete())
    assert collect.read_rows(tmp_path, "actions") == [a]
    assert (tmp_path / "grids" / f"{key}.f32").read_bytes() == raw
    assert not (tmp_path / "complete.json").exists()
    with pytest.raises(FileExistsError):
        collect.save(tmp_path, [a], [])


def test_interrupted_action_keeps_every_completed_call(tmp_path, monkeypatch):
    a = synthetic()
    _, records = series(a)
    first = records[0]["calls"][0]

    def interrupt(reader, judge, rows, on_call):
        yield from ()
        on_call(inputs.identity(a), first)
        raise RuntimeError("interrupted second call")

    monkeypatch.setattr(inference, "outputs", interrupt)
    with pytest.raises(RuntimeError, match="second call"):
        collect.infer(tmp_path, [a], None, None)
    assert collect.read_rows(tmp_path, "calls") == [[inputs.identity(a), first]]
    assert not collect.read_rows(tmp_path, "effect")
    with pytest.raises(ValueError):
        collect.check_journal(tmp_path, records)
    with pytest.raises(FileExistsError):
        collect.infer(tmp_path, [a], None, None)


def test_per_call_journal_is_byte_bound_to_grouped_actions(tmp_path):
    a = synthetic()
    _, records = series(a)
    lines = [collect.encoded(x) for x in collect.journal(records)]
    assert len(lines) == 8
    path = tmp_path / "calls.jsonl"
    path.write_bytes(b"".join(lines))
    collect.check_journal(tmp_path, records)
    path.write_bytes(b"".join(reversed(lines)))
    with pytest.raises(ValueError, match="reordered"):
        collect.check_journal(tmp_path, records)


def test_wrong_bytes_never_enter_grid_index(tmp_path):
    with pytest.raises(ValueError, match="grid key"):
        collect.save(tmp_path, [], [({"grid": "0" * 64}, b"not the expected grid")])
    assert not list((tmp_path / "grids").iterdir())


def test_preflight_never_enters_inference(monkeypatch):
    a = synthetic()
    monkeypatch.setattr(collect, "unused", lambda: None)
    monkeypatch.setattr(collect, "config", lambda: {"revision": "synthetic"})
    monkeypatch.setattr(inputs, "bind", lambda *, git: ({}, [a]))
    monkeypatch.setattr(inputs, "originals", lambda batches, rows: {"synthetic": 1})
    monkeypatch.setattr(inference, "models", lambda: pytest.fail("loaded weights"))
    pin = collect.preflight()
    assert len(pin) == 64 and pin == collect.preflight()
    a["verified"]["view"]["reader"].reverse()
    with pytest.raises(ValueError, match="monotone"):
        collect.preflight()


def test_mismatched_preflight_refuses_to_claim_an_id(tmp_path, monkeypatch):
    private = tmp_path / "evidence"
    monkeypatch.setattr(collect, "PRIVATE", private)
    monkeypatch.setattr(collect, "preflight", lambda: "expected")
    with pytest.raises(ValueError, match="wrong frozen"):
        collect.supervise("changed")
    assert not private.exists()


@pytest.mark.parametrize("rc", [0, 7, None])
def test_supervisor_preserves_partial_exit_even_when_child_reports_success(
    tmp_path, monkeypatch, rc
):
    private, folder = tmp_path / "supervision", tmp_path / "run"
    monkeypatch.setattr(collect, "PRIVATE", private)
    monkeypatch.setattr(collect, "FOLDER", folder)
    monkeypatch.setattr(collect, "head", lambda: "revision")

    def preflight():
        collect.unused()
        return "pin"

    monkeypatch.setattr(collect, "preflight", preflight)

    def child(command, **options):
        assert options["env"]["CUDA_VISIBLE_DEVICES"] == ""
        assert (
            options["env"]["OMP_NUM_THREADS"]
            == options["env"]["MKL_NUM_THREADS"]
            == "1"
        )
        assert command[-3:] == [collect.MODULE, "--child", "pin"]
        assert options["timeout"] == 300
        folder.mkdir()
        (folder / "reader.jsonl").write_bytes(b"partial")
        options["stdout"].write(b"interrupted")
        if rc is None:
            raise collect.subprocess.TimeoutExpired(command, 300)
        return collect.subprocess.CompletedProcess(command, rc)

    monkeypatch.setattr(collect.subprocess, "run", child)
    with pytest.raises(collect.subprocess.TimeoutExpired if rc is None else ValueError):
        collect.supervise("pin")
    receipt = collect.strict_json((private / "exit.json").read_bytes())
    assert receipt["status"] == rc
    assert receipt["console"] == sha256(b"interrupted").hexdigest()
    assert receipt["launch"] == collect.digest(private / "launch.json")
    assert receipt["files"] == {"reader.jsonl": sha256(b"partial").hexdigest()}
    with pytest.raises(ValueError, match="preserve prior"):
        collect.supervise("pin")


def test_child_records_failure_before_model_load(tmp_path, monkeypatch):
    private, folder = tmp_path / "supervision", tmp_path / "run"
    private.mkdir()
    collect.write(private / "launch.json", {"revision": "revision", "pin": "pin"})
    monkeypatch.setattr(collect, "PRIVATE", private)
    monkeypatch.setattr(collect, "head", lambda: "revision")

    def allocate(name):
        folder.mkdir()
        return folder

    monkeypatch.setattr(collect, "new_run", allocate)
    monkeypatch.setattr(collect, "prepare", lambda: ({}, {}, []))
    monkeypatch.setattr(inference, "models", lambda: pytest.fail("loaded weights"))
    with pytest.raises(ValueError, match="different preflight"):
        collect.run_child("pin")
    failure = collect.strict_json((folder / "failure.json").read_bytes())
    assert failure == {
        "stage": "input audit",
        "exception": "ValueError",
        "message": "different preflight",
    }
    with pytest.raises(FileExistsError):
        collect.run_child("pin")


def test_preflight_refuses_existing_launch_or_directory(tmp_path, monkeypatch):
    private = tmp_path / "launch"
    folder = tmp_path / "data"
    monkeypatch.setattr(collect, "PRIVATE", private)
    monkeypatch.setattr(collect, "FOLDER", folder)
    collect.unused()
    for path in (folder, private):
        path.mkdir()
        with pytest.raises(ValueError, match="preserve"):
            collect.preflight()
        path.rmdir()


def test_metrics_keep_elapsed_clocks_separate_from_offline_decisions():
    left = synthetic()
    right = deepcopy(left)
    right.update(arm="P4", batch="rpage02")
    result = metrics.report([left, right], [series(a)[1][0] for a in (left, right)])
    summary = result["pooled"]["open"]
    assert result["paired"]["page"] == {
        "n": 0,
        "counts_both_H_P4_neither": {},
        "paired_ms": {},
    }
    assert result["paired"]["open"]["n"] == 1
    assert result["H"]["open_foreground"] == {"n": 0}
    assert summary["n"] == 2 and summary["predictions"]["BV"]["unique_pairs"] == 1
    assert summary["accepted_together"] == {"BV+BB+VV+VB": 2}
    assert summary["first_after"] == {"verified": 2}
    assert summary["features"]["same_visual_features"] == 2
    assert summary["features"]["contrasts"]["BV_VV"]["distinct"]["n"] == 0
    assert summary["timing_ms"]["query_start"]["accept"]["under_30_ms"] == 0
    assert summary["timing_ms"]["query_start"]["read"]["under_30_ms"] == 0
    assert summary["timing_ms"]["issue"]["accept"]["p95"] == 23
    assert summary["timing_ms"]["sent"]["accept"]["p50"] == 13
    assert sum(metrics.durations(left).values()) == 23_000_000
    assert summary["groups"]["all_selected"]["frames"] == 8
    assert summary["groups"]["both_boundaries"]["represented"] == 0
    assert summary["groups"]["complete_during"]["frames"] == 2
    during = summary["groups"]["during"]
    assert (
        during["actions"] == 2
        and during["frames"] == 4
        and during["offline_accepted"] == 4
    )
    assert during["actions_with_offline_accept"] == 2
    assert during["actions_reaching_step"] == {
        "same_rgb": 2,
        "returned": 0,
        "published": 0,
        "current": 0,
        "same_source": 0,
        "verification_read": 0,
    }
    assert during["status"]["cache_other_rgb"] == 2
    assert during["status"]["skipped"] == during["status"]["old_at_signal"] == 2
    assert during["offsets_ms"]["from_sent"]["publish"] == {
        "total": 4,
        "measured": 2,
        "p50": -2,
        "p95": -2,
    }
    assert during["verdicts"]["verified_only"]["accept"] == 2
    assert summary["groups"]["cross_issue"]["frames"] == 2
    assert summary["groups"]["cross_sent"]["frames"] == 2


def test_steps_never_transfer_a_timestamp_between_equal_images():
    a = synthetic()
    x = a["images"][1]
    x["rgb"] = a["verified"]["rgb"]
    assert metrics.progress(a, x) == ["same_rgb", "returned", "published"]
    o = x["view"]
    o["generation"] = o["signal_generation"]
    assert metrics.progress(a, x) == ["same_rgb", "returned", "published", "current"]
    o["source_rgb"] = x["rgb"]
    assert metrics.progress(a, x)[-1] == "current"
    o["cached"] = False
    o["source"] = x["seq"]
    assert metrics.progress(a, x)[-1] == "same_source"
    o["published"] = a["sent"] + 1
    assert metrics.progress(a, x) == ["same_rgb", "returned"]
    x["end"] = a["sent"] + 1
    assert metrics.progress(a, x) == ["same_rgb"]


def test_paired_summary_never_drops_missing_arm_or_picks_duplicates():
    a = synthetic()
    with pytest.raises(ValueError, match="broken"):
        metrics.paired([a])
    with pytest.raises(ValueError, match="duplicate"):
        metrics.paired([a, a])


def test_exact_boundary_under_30_and_signed_deltas():
    assert metrics.signed([-1, None, 0, 1]) == {
        "total": 4,
        "measured": 3,
        "p50": 0,
        "p95": 0.0000009,
    }
    a = synthetic()
    a["accepted"] = a["issue"] + 30_000_000
    assert metrics.timing([a])["issue"]["accept"]["under_30_ms"] == 0
    a["accepted"] -= 1
    assert metrics.timing([a])["issue"]["accept"]["under_30_ms"] == 1


def test_single_endpoint_contrasts_compare_distinct_features():
    a = synthetic()
    images, results = series(a, distinct=True)
    verified = verification.check({}, [a], images, results, [])
    assert verified["effect"]["unique_inputs"] == 5
    assert verified["effect"]["unique_affine_inputs"] == 4
    row = {**a, "calls": results[0]["calls"]}
    f = features.report([row])
    assert f["distinct_visual_features"] == 1 and f["same_visual_features"] == 0
    assert list(f["contrasts"]) == ["BV_VV", "BB_VB", "BB_BV", "VB_VV"]
    for name, change in f["contrasts"].items():
        assert change["all"] == change["distinct"]
        assert change["all"]["identical_inputs"] == 0
        delta = change["all"]["delta_accept_probability"]
        if name in ("BV_VV", "BB_VB"):
            assert delta["equal"] == 1 and delta["p50"] == 0
        else:
            assert change["all"]["transitions"]["retry"]["accept"] == 1
            assert delta["higher"] == 1 and delta["p50"] == pytest.approx(0.85)


def test_classification_consistency_includes_distinct_images_with_matching_features():
    a = synthetic()
    images, results = series(a)
    r = results[0]["calls"][2]
    r["logits"] = [float(np.float32(v + 1.0)) for v in r["logits"]]
    with pytest.raises(ValueError, match="repeated inputs"):
        verification.check({}, [a], images, results, [])


@pytest.mark.parametrize(
    "mutate",
    [
        "boundary",
        "late_cpu",
        "early_cpu",
        "cached_generation",
        "read_after_close",
        "discard",
    ],
)
def test_extra_source_and_clock_constraints(mutate):
    data = history()
    if mutate == "boundary":
        data["reads"][0]["after"] = 1
    elif mutate == "late_cpu":
        data["timings"]["cpu_reader"][1]["end"] = 14
    elif mutate == "early_cpu":
        data["timings"]["cpu_reader"][2]["start"] = 25
    elif mutate == "cached_generation":
        data["readings"][2]["generation"] = 1
    elif mutate == "read_after_close":
        data["producer_end"]["closing_at"] = 29
    else:
        data["producer_end"]["unpublished"] = [2]
    with pytest.raises(ValueError):
        synthetic(data)
