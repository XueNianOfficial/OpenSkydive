"""A locked first proposal is distinct from a later fix and from dispatch."""

import gzip
import json
from dataclasses import replace
from pathlib import Path

import pytest

from openskydive.flow import source_report
from openskydive.flow import source_scene as scene
from openskydive.flow import source_study as study
from openskydive.flow.source_memory import Frame, Hit, Proposal

ARCHIVE = Path(__file__).resolve().parents[1] / "research/flow/source_study.json.gz"


@pytest.fixture(scope="module")
def report():
    with gzip.open(ARCHIVE, "rb") as f:
        return json.load(f)


def test_command_is_applied_on_a_tie_and_old_callback_is_not_a_new_view():
    c = (scene.Command(0, "bind", "A"), scene.Command(17, "revise", "B"))
    both = (Hit("A", 10, 20), Hit("B", 18, 50))
    old = scene.Callback(17, Frame(0, 16, "fast", both))
    new = scene.Callback(18, Frame(1, 17, "fast", both))
    assert study.infer(c, (old, new), "fresh") == [(1, Proposal("B", 18, 50, 1, 17))]
    assert not study.infer(c, (old, new), "slow")
    assert not study.infer(c, (old, new), "double")
    assert study.infer(c, (old,), "hold") == [(0, Proposal("B", 18, 50, 0, 16))]


@pytest.mark.parametrize("arm", study.ARMS)
def test_future_suffix_cannot_change_prefix_or_replay_identity(arm):
    case = scene.layouts()[-1]
    t = scene.clock(case.index)
    stream, _, _ = scene.stream(case, t, "disabled", "stress")
    full = study.infer(t.commands, stream, arm)
    for k in range(1, len(stream), 7):
        c = [cmd for cmd in t.commands if cmd.at <= stream[k - 1].at]
        assert study.infer(c, stream[:k], arm) == [(i, p) for i, p in full if i < k]
    for i, p in full:
        support = [e.frame for e in stream[: i + 1] if e.frame.source == p.source]
        assert any(
            f.start == p.start and f.unique(p.target) == Hit(p.target, p.x, p.y)
            for f in support
        )
    if arm != "hold":
        assert len({p.source for _, p in full}) == len(full)
        assert all(not stream[i].replay for i, _ in full)


def test_first_wrong_is_locked_and_simulated_motion_changes_dispatch():
    layout = scene.layouts()[0]
    t = scene.clock(0)
    disabled = study.run_episode(layout, t, "disabled", "normal")
    late = study.run_episode(layout, t, "late", "normal")
    a = disabled["windows"][0]["linked"]
    b = late["windows"][0]["linked"]
    assert a["count"] > 1 and a["first"] == a["dispatch"] == "wrong"
    assert (b["capture_ms"], b["first_ms"], b["dispatch_ms"]) == (5, 11, 19)
    assert b["source_right"] and b["first"] == "right" and b["dispatch"] == "wrong"
    assert not b["timely"]


def test_strict_deadline_and_cancel_boundaries():
    layout = scene.layouts()[0]
    timing = scene.clock(0)
    start = timing.commands[4].at
    stop = timing.commands[5].at
    goal = timing.restored[0]
    x, y = layout.centers[scene.TARGETS.index(goal)]

    def score(now):
        p = Proposal(goal, x, y, 10, now - 5)
        e = scene.Callback(now, Frame(10, p.start, "fast", (Hit(goal, x, y),)))
        return study.score_first(layout, timing, "steady", 0, [e], [(0, p)])

    assert score(start + 21)["timely"]
    assert not score(start + 22)["timely"]
    assert score(stop - 9)["dispatch"] == "right"
    assert score(stop - 8)["dispatch"] == "cancel"
    assert score(stop - 8)["dispatch_ms"] is None
    assert score(stop)["first"] == "none"


def test_unchanged_pixels_for_hidden_counterfactual_and_all_arms(report):
    episodes = report["episodes"]
    by_cell = {(e["split"], e["index"], e["link"], e["scene"]): e for e in episodes}
    assert len(by_cell) == len(episodes) == 1024
    for (split, i, link, name), ep in by_cell.items():
        if name == scene.CONTROL:
            stable = by_cell[split, i, link, "steady"]
            for field in ("callbacks", "rgb_sha256", "proposals"):
                assert ep[field] == stable[field]
            if link == "normal":
                for slot in (0, 1):
                    assert ep["windows"][slot]["linked"]["first"] == "wrong"
                    assert stable["windows"][slot]["linked"]["first"] == "right"
        if link == "stress":
            for w in ep["windows"]:
                assert w["linked"] == w["reset"]
                assert not any(w[arm]["timely"] for arm in study.ARMS if arm != "hold")


def test_archive_reconstruction_and_missing_rows_fail_closed(report, tmp_path):
    assert source_report.summarize(report["episodes"], study.ARMS) == report["summary"]
    assert not report["summary"]["passed"]
    for name, flags in report["summary"]["primary"].items():
        assert flags["timely_gain"] == name.endswith("/normal")
        assert flags["first_error"] == flags["dispatch_error"] == flags["retention"]
        assert flags["first_error"] == name.endswith("/stress")
        for arm, v in report["summary"]["table"][name]["arms"].items():
            assert v["n"] == v["first_right"] + v["first_wrong"] + v["none"] == 448
            assert v["n"] == v["sent_right"] + v["sent_wrong"] + v["none"] + v["cancel"]
            assert v["wrong_binding"] == 0
            if arm != "hold":
                assert v["pre_command"] == 0
    eps = report["episodes"]
    for bad in (eps[:-1], [eps[-1]] + eps[1:], [dict(eps[0], windows=[])] + eps[1:]):
        with pytest.raises(ValueError):
            source_report.summarize(bad, study.ARMS)
    path = tmp_path / "damaged.gz"
    path.write_bytes(gzip.compress(b'{"test":1}x'))
    with pytest.raises(ValueError):
        study.check(path, b'{"test":1}')


def test_observed_and_scheduled_tie_rules_are_not_conflated():
    layout = scene.layouts()[0]
    t = scene.clock(layout.index)
    start = t.commands[4].at
    before = replace(t, end=t.end + 1)
    assert (
        scene.state(layout, before, "late", start + 15)[1][t.restored[0]] != scene.SPARE
    )
    assert scene.state(layout, t, "late", start + 16)[1][t.restored[0]] == scene.SPARE


def test_gate_uses_counts_without_rounding_or_credit_for_future_correct():
    base = {
        "n": 200,
        "first_wrong": 5,
        "sent_wrong": 4,
        "sent_right": 101,
        "timely": 11,
    }
    assert not source_report.gate(base, base)["timely_gain"]
    trial = dict(base, sent_right=100, timely=12)
    assert all(source_report.gate(base, trial).values())
    assert not source_report.gate(base, dict(trial, sent_right=99))["retention"]
    assert not source_report.gate(base, dict(trial, first_wrong=6))["first_error"]
    assert not source_report.gate(base, dict(trial, sent_wrong=5))["dispatch_error"]
    with pytest.raises(ValueError):
        source_report.gate(base, dict(trial, n=201))
