"""Causal input boundaries and paired accounting under loss and interruption."""

import gzip
import json
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import pytest

from openskydive.flow import source_status as study
from openskydive.flow import source_status_scene as scene
from openskydive.flow.source_memory import Frame, Hit, Proposal
from openskydive.flow.source_scene import Callback
from openskydive.flow.source_status_report import comparison, summarize

ARCHIVE = Path(__file__).resolve().parents[1] / "research/flow/source_status.json.gz"
CHECK = "2fd79d968398105dc83dabffd7103fb2bcf059e50a951012c3f8c09c8a2975b9"
MATCH = Hit("A", 12, 19)
PICK = Proposal("A", 12, 19, 10, 100)


@pytest.fixture(scope="module")
def report():
    with gzip.open(ARCHIVE) as f:
        data = f.read()
    assert sha256(data).hexdigest() == CHECK
    return json.loads(data)


def packet(at, source=11, start=108, hits=(MATCH,), channel="fast", replay=False):
    return Callback(at, Frame(source, start, channel, hits), replay)


@pytest.mark.parametrize(
    ("suffix", "decision"),
    [
        ([], "missing"),
        ([packet(112)], "agree"),
        ([packet(120, channel="slow")], "agree"),
        ([packet(121)], "missing"),
        ([packet(115, hits=())], "conflict"),
        ([packet(118, hits=(MATCH, MATCH))], "conflict"),
        ([packet(120, hits=(Hit("A", 12, 20),))], "conflict"),
        ([packet(120, hits=(Hit("B", 12, 19),))], "conflict"),
        ([packet(116, source=10, start=100, channel="slow")], "missing"),
        ([packet(116, source=9, start=90, hits=())], "missing"),
        ([packet(116, start=100)], "missing"),
        ([packet(116, replay=True)], "agree"),
        ([packet(116, replay=True, hits=())], "conflict"),
        ([packet(116), packet(120, source=12, start=114, hits=())], "conflict"),
        ([packet(116, hits=()), packet(120, source=12, start=114)], "conflict"),
        ([packet(116), packet(121, source=12, start=114, hits=())], "agree"),
    ],
)
def test_newer_evidence_ties_duplicates_conflicts_and_deadline(suffix, decision):
    events = [packet(112, 10, 100), *suffix]
    assert study.inspect_newer(events, 0, PICK, 120) == decision
    assert study.lock(events, [(0, PICK)], 100, 121, True)[3] == decision
    assert study.lock(events, [(0, PICK)], 100, 120, True)[3] == "preempt"


def test_recheck_needs_no_replay_metadata_and_rejects_conflicting_duplicates():
    from types import SimpleNamespace

    def bare(at, source, hits=(MATCH,)):
        return SimpleNamespace(at=at, frame=Frame(source, 90 + source, "fast", hits))

    previous = bare(110, 11)
    current = bare(112, 10)
    prefix = [previous, current]
    assert study.inspect_newer(prefix + [bare(114, 11)], 1, PICK, 120) == "missing"
    assert study.inspect_newer(prefix + [bare(114, 11, ())], 1, PICK, 120) == "conflict"
    assert study.inspect_newer(prefix + [bare(114, 12)], 1, PICK, 120) == "agree"
    for flag in (False, True):
        suffix = [packet(114, 12), packet(120, 13, 114, hits=(), replay=flag)]
        assert study.inspect_newer(prefix + suffix, 1, PICK, 120) == "conflict"


@pytest.mark.parametrize("redated", [99, 100])
@pytest.mark.parametrize("old_first", [False, True])
def test_recheck_rejects_redated_packets_only_within_pending_dispatch(
    redated, old_first
):
    current = packet(112, 10, 100)
    original = packet(120 if old_first else 116)
    changed = packet(116 if old_first else 120, start=redated, hits=(), replay=True)
    events = [current, changed, original] if old_first else [current, original, changed]
    assert study.inspect_newer(events, 0, PICK, 119) == (
        "missing" if old_first else "agree"
    )
    assert study.inspect_newer(events, 0, PICK, 120) == "conflict"
    assert study.lock(events, [(0, PICK)], 100, 121, True)[3] == "conflict"
    assert study.lock(events, [(0, PICK)], 100, 120, True)[3] == "preempt"


def test_lock_never_switches_proposal_or_crosses_the_boundary():
    events = [packet(112, 10, 100), packet(118), packet(120, 12, 116)]
    later = replace(PICK, source=11, start=108)
    choices = [(0, PICK), (1, later)]
    assert study.lock(events, choices, 112, 121) == (112, PICK, 2, None)
    assert study.lock(events, choices, 113, 121) == (118, later, 1, "preempt")
    assert study.lock(events, choices, 100, 112) is None
    assert study.lock(events, choices, 119, 130) is None


@pytest.mark.parametrize(("delay", "timely"), [(21, True), (22, False)])
def test_separate_timeliness_cancellation_and_missing_vote(delay, timely):
    case = scene.design()[0]
    t = case.timing
    goal = t.restored[0]
    pos = case.layout.centers[scene.TARGETS.index(goal)]
    start = t.commands[4].at
    proposal = Proposal(goal, *pos, 30, start + 3)
    pick = (start + delay, proposal, 2, "missing")
    for arm in ("status", "veto", "require"):
        r = study.score(case, "steady", 0, pick, arm)
        assert r["first"] == "right"
        assert r["timely"] == (arm != "require" and timely)
        assert r["dispatch"] == ("cancel" if arm == "require" else "right")
        assert (r["dispatch_ms"] is None) == (arm == "require")


@pytest.mark.parametrize("arm", study.READERS)
def test_prefix_only_future_commands_and_labels_cannot_change_predictions(arm):
    case = scene.design()[7]
    t = case.timing
    frames = scene.frames(case, "disabled")
    plan = scene.schedule(t, 1, "both")
    events = scene.deliver(t, frames, plan, arm != "sham")
    mode = study.READERS[arm]
    full = study.infer(t.commands, events, mode)
    for count in range(1, len(events) + 1, 5):
        prefix = events[:count]
        available = [c for c in t.commands if c.at <= prefix[-1].at]
        assert study.infer(available, prefix, mode) == [
            (i, p) for i, p in full if i < count
        ]
    changed = replace(t, restored=tuple(reversed(t.restored)))
    assert study.decide(changed, frames, plan) == study.decide(t, frames, plan)
    assert all(not events[i].replay for i, _ in full)


def test_hidden_state_does_not_enter_decisions(report):
    design = report["design"]
    assert len(design) == 64
    for d in design:
        assert d["sources"]["twin"] == d["sources"]["steady"]
        assert len(d["plans"]) == 16
        for name, hashed in d["sources"].items():
            assert len(hashed) == len(d["captures"])
            assert set(hashed) <= set(d["rasters"])
    episodes = report["episodes"]
    cells = {
        (e["split"], e["index"], e["loss"], e["link"], e["scene"]): e for e in episodes
    }
    assert len(cells) == len(episodes) == 9216
    for (s, i, n, link, name), e in cells.items():
        if name == "twin":
            assert cells[s, i, n, link, "steady"]["streams"] == e["streams"]
        if link in ("replay", "both"):
            control = cells[s, i, n, "normal" if link == "replay" else "delay", name]
            assert control["streams"] == e["streams"]
            assert control["windows"] == e["windows"]
        for w in e["windows"]:
            for k in ("first", "first_ms", "source", "hit", "count", "capture_ms"):
                assert w["status"].get(k) == w["veto"].get(k) == w["require"].get(k)
                if n == 3:
                    assert w["reset"].get(k) == w["status"].get(k)
            if n == 3:
                assert not any(r["timely"] for r in w.values())
            if n >= 1:
                assert not w["reset"]["timely"]


def test_gates_and_counts_reconstruct_from_all_first_choices(report):
    summary = summarize(report["episodes"])
    assert summary == report["summary"]
    assert summary["passed"] == {"marker": False, "memory": False}
    for split in ("old", "new"):
        assert {k for k, v in summary["gates"]["marker"][split].items() if not v} == {
            "timely"
        }
        assert not any(summary["gates"]["memory"][split].values())
        for n, link in scene.PLANS:
            prefix = f"{split}/{n}/{link}"
            for suffix, count in (
                ("", 512),
                ("/stripe", 128),
                ("/twin", 64),
                ("/pop1", 256),
                ("/pop2", 256),
            ):
                cell = summary["table"][prefix + suffix]
                for r in cell["arms"].values():
                    assert (
                        count
                        == r["n"]
                        == r["first_right"] + r["first_wrong"] + r["none"]
                    )
                    assert (
                        count
                        == r["sent_right"] + r["sent_wrong"] + r["cancel"] + r["none"]
                    )
                    assert r["wrong_binding"] == r["pre_command"] == 0
                for comparisons in cell["pairs"].values():
                    assert all(
                        sum(categories.values()) == count
                        for categories in comparisons.values()
                    )


def test_missing_or_unpaired_cases_are_rejected(report):
    episodes = report["episodes"]
    for rows in (
        episodes[:-1],
        [episodes[0], episodes[0]],
        [dict(episodes[0], windows=[{}, {}])],
    ):
        with pytest.raises(ValueError):
            summarize(rows)


def test_retention_total_cannot_hide_paired_loss():
    base = {"n": 150, "sent_right": 100, "timely": 5, "sent_wrong": 5}
    candidate = dict(base, sent_wrong=4)
    cell = {
        "arms": {"instant": base, "status": candidate},
        "pairs": {"instant/status": {"dispatch/right": {"both": 98}}},
    }
    result = comparison("instant", cell)
    assert result["retain_total"] and not result["retain_paired"]
    cell["pairs"]["instant/status"]["dispatch/right"]["both"] = 99
    assert all(comparison("instant", cell).values())
    with pytest.raises(ValueError):
        comparison(
            "instant",
            dict(cell, arms={"instant": base, "status": dict(candidate, n=151)}),
        )


def test_rebuild_one_case_and_detect_pixel_or_plan_tampering(report, tmp_path):
    design, episodes = study.run_case(scene.design()[0])
    assert study.encode(design) == study.encode(report["design"][0])
    assert study.encode(episodes) == study.encode(report["episodes"][:144])
    damaged = tmp_path / "damaged.gz"
    expected = study.encode(design)
    design["sources"]["masked"][0] = "0" * 64
    damaged.write_bytes(gzip.compress(study.encode(design)))
    with pytest.raises(ValueError):
        study.check(damaged, expected)


def test_posthoc_loss_and_motion_diagnostics_do_not_replace_primary(report):
    from openskydive.flow.source_status_review import review

    cells = review(report)
    assert len(cells) == 32
    for group, r in cells.items():
        assert r["windows"] == 512
        assert r["veto_indistinguishable"] == r["veto_motion_errors"]
        if group.endswith("/0/normal"):
            assert r["timely_lost"] == r["lost_invalid_at_source"] == 28
            assert r["lost_invalid_at_proposal"] == 18
            assert (
                r["sham_timely_at_all_three"] == r["status_timely_at_all_three"] == 107
            )
            assert r["status_motion_errors"] == 22
            assert r["status_moved_in_queue"] == 14
            assert r["veto_indistinguishable"] == 18
            assert r["require_indistinguishable"] == 2


def test_counterfactual_preserves_pre_return_sources_and_includes_dispatch_tick():
    from openskydive.flow.source_status_review import identical_before_dispatch

    design = {
        "commands": [[0]] * 4 + [[100], [200]],
        "end": 310,
        "captures": [[198], [203], [214]],
        "plans": {
            "0/normal": [
                [205, 0, "slow", False],
                [210, 1, "fast", False],
                [220, 2, "fast", False],
            ]
        },
        "sources": {"steady": ["a", "a", "a"], "late": ["b", "a", "c"]},
    }
    ep = {"scene": "late", "link": "normal", "loss": 0}
    assert identical_before_dispatch(design, ep, 1, 19)
    assert not identical_before_dispatch(design, ep, 1, 20)
    with pytest.raises(ValueError):
        identical_before_dispatch(design, ep, 1, 110)
    with pytest.raises(ValueError):
        identical_before_dispatch(design, dict(ep, scene="twin"), 1, 20)
