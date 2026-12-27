"""Timer semantics and paired comparisons for offline pending actions."""

import gzip
from copy import deepcopy
from dataclasses import replace

import pytest

from openskydive.flow import dispatch_study as study
from openskydive.flow.dispatch_design import ARMS, PRIMARY, holdout
from openskydive.flow.dispatch_report import cell_stats, gates, summarize, validate
from openskydive.flow.instant_veto import arrivals
from openskydive.flow.instant_veto_design import design
from openskydive.flow.pending_action import PendingAction, replay
from openskydive.flow.source_memory import Frame, Hit
from openskydive.flow.source_scene import Callback, Command
from openskydive.flow.source_study import check, encode

H = Hit("C", 100, 50)
OTHER = Hit("C", 190, 55)
ROOT = Hit("A", 30, 44)
TASKS = (
    Command(0, "bind", "A"),
    Command(1, "push", "B"),
    Command(2, "revise", "C"),
    Command(3, "push", "D"),
    Command(10, "pop", None),
)


def read(when, source, start, *hits, channel="fast"):
    return Callback(when, Frame(source, start, channel, tuple(hits)))


FIRST = read(14, 1, 10, H)


def decide(*events, arm="refresh8", stop=65):
    (result,) = replay(TASKS, (FIRST, *events), stop, arm)
    return result


@pytest.mark.parametrize("arm", ARMS)
def test_no_retry_and_no_slide(arm):
    result = decide(read(16, 2, 12, OTHER), read(23, 3, 18, H), arm=arm)
    assert result.origin == 10 and result.first.at == 14
    assert result.due == 14 + int(arm[-1])
    assert result.proposal.target == "C"
    assert result.hit == (OTHER if arm.startswith("refresh") else H)


@pytest.mark.parametrize("at,hit", [(21, OTHER), (22, OTHER), (23, H)])
def test_callbacks_through_deadline_only(at, hit):
    result = decide(read(at, 2, 17, OTHER))
    assert result.kind == "issue" and result.hit == hit


@pytest.mark.parametrize("hits", [(), (ROOT,), (H, OTHER), (H, H)])
def test_latest_observation_can_abstain_and_recover(hits):
    change = read(17, 2, 13, *hits)
    blocked = decide(change)
    assert blocked.kind == "abstain" and blocked.selected.frame.source == 2
    assert blocked.hit is None and blocked.due == 22
    recovered = decide(change, read(22, 3, 16, OTHER))
    assert recovered.kind == "issue" and recovered.hit == OTHER
    assert recovered.due == blocked.due
    assert decide(change, arm="lock8").hit == H


def test_old_capture_and_new_slow_evidence_cannot_replace_fast():
    result = decide(
        read(19, 3, 16, OTHER), read(20, 2, 13, H), read(21, 4, 17, H, channel="slow")
    )
    assert result.selected.frame.source == 3 and result.hit == OTHER


def test_ties_use_source_order_then_dispatch():
    incoming = [read(14, 3, 13, OTHER), read(14, 2, 12, H)]
    for events in (incoming, list(reversed(incoming))):
        result = decide(*events)
        assert result.first.frame == FIRST.frame and result.hit == OTHER
        assert decide(*events, arm="lock0").hit == H


def test_newer_empty_source_rules_out_late_initial_read():
    (result,) = replay(
        TASKS,
        [
            read(12, 0, 8, H),
            read(14, 2, 12),
            read(15, 1, 11, H),
            read(23, 3, 18, OTHER),
        ],
        55,
        "refresh8",
    )
    assert result.first.frame.source == 3 and result.due == 31


def test_repeated_read_and_changed_replay():
    same = replace(FIRST, at=18, replay=True)
    assert decide(same) == decide()
    with pytest.raises(ValueError, match="conflicting replay"):
        decide(read(20, 1, 11, H))
    with pytest.raises(ValueError, match="conflicting replay"):
        decide(read(20, 1, 10, OTHER))


@pytest.mark.parametrize("when,kind", [(21, "preempt"), (22, "preempt"), (23, "issue")])
def test_session_and_command_win_at_deadline(when, kind):
    assert decide(stop=when).kind == kind
    commands = (*TASKS, Command(when, "pop", None))
    inner, outer = replay(
        commands,
        [FIRST, read(when, 2, when - 1, ROOT), read(when + 4, 3, when, ROOT)],
        65,
        "refresh8",
    )
    assert inner.kind == kind
    assert outer.first.at == when + 4 and outer.hit == ROOT
    if kind == "preempt":
        assert inner.hit is None and inner.selected is None and inner.due == 22


def test_command_tie_old_window_and_zero_lag_new_action():
    commands = (*TASKS, Command(14, "pop", None))
    old, new = replay(commands, [read(14, 1, 14, ROOT)], 30, "lock0")
    assert old.kind == "none"
    assert new.kind == "issue" and new.hit == ROOT and new.due == 14


def test_misses_and_old_capture_do_not_arm():
    (result,) = replay(
        TASKS,
        [
            read(11, 2, 9, H),
            read(12, 3, 10, ROOT),
            read(15, 4, 11, H, channel="slow"),
            read(18, 5, 13, H, OTHER),
        ],
        40,
        "lock2",
    )
    assert result.kind == "none" and result.due is None


def test_explicit_timer_and_terminal_session():
    policy = PendingAction("refresh8")
    for command in TASKS:
        assert not policy.tick(command.at, command=command)
    assert not policy.tick(14, frames=[FIRST.frame])
    assert policy.due == 22
    with pytest.raises(ValueError, match="missed"):
        policy.tick(23)
    (result,) = policy.tick(22)
    assert result.hit == H and policy.due is None
    assert not policy.tick(23, end=True)
    with pytest.raises(ValueError, match="open"):
        policy.tick(24)


def test_strict_event_contract():
    with pytest.raises(ValueError, match="unknown"):
        PendingAction("lock9")
    policy = PendingAction("refresh2")
    for t in (False, 1.0, -2):
        with pytest.raises(ValueError):
            policy.tick(t)
    with pytest.raises(ValueError, match="undelivered"):
        policy.tick(3, frames=[FIRST.frame])
    with pytest.raises(ValueError, match="command"):
        policy.tick(3, command=TASKS[0])
    with pytest.raises(ValueError, match="empty"):
        policy.tick(14, frames=[FIRST.frame], end=True)
    with pytest.raises(ValueError, match="repeated"):
        replay(TASKS + TASKS, [], 58, "lock8")
    with pytest.raises(ValueError, match="late event"):
        replay(TASKS, [FIRST], 14, "refresh8")


def test_frozen_geometry_and_clocks_are_separate():
    old = {case.layout.centers for case in design()}
    new = list(holdout())
    assert len(new) == 128
    assert len({c.layout.centers for c in new} - old) == 128
    for c in new:
        assert 24 <= c.layout.centers[0][0] <= 28
        t = c.timing
        assert t.restored == (t.commands[2].target, t.commands[0].target)
        assert 18 <= t.commands[5].at - t.commands[4].at <= 62
        assert 18 <= t.end - t.commands[5].at <= 62
        assert all(3 <= fast <= 12 for _, fast, _ in t.captures)


def test_holdout_observations_are_rgb_and_marker_checked(monkeypatch):
    case = next(holdout())
    plan = {"images": {}, "readings": {}}
    steady = study.observe(case, "steady", plan)
    assert steady == study.observe(case, "twin", plan)
    assert any(
        x[0] != y[0]
        for x, y in zip(steady, study.observe(case, "move", plan), strict=True)
    )
    original = study.StripeReader.read
    monkeypatch.setattr(
        study.StripeReader, "read", lambda self, rgb: original(self, rgb)[:-1]
    )
    with pytest.raises(ValueError, match="disagrees"):
        study.observe(case, "steady", plan)


def test_loss_discards_the_whole_first_source():
    case = next(holdout())
    t = case.timing
    samples = study.observe(case, "steady", {"images": {}, "readings": {}})
    drop = {
        next(i for i, c in enumerate(t.captures) if c[0] >= cmd.at)
        for cmd in t.commands[4:]
    }
    assert len(drop) == 2
    assert [
        e for e in arrivals(t, samples, 0) if e.frame.source not in drop
    ] == arrivals(t, samples, 1)


@pytest.fixture(scope="module")
def archived_case():
    plans, prior = study.verify_plan()
    case = next(design())
    plan = {"images": {}, "readings": {}}
    rows = list(study.run_case(case, "old", plan, prior))
    old = plans[case.layout.split, case.layout.index]
    assert len(rows) == 36
    assert plan["images"] == old["images"] and plan["readings"] == old["readings"]
    for row in rows:
        validate(row)
    return rows


def test_transient_return_lost_after_earlier_issue(archived_case):
    (w,) = (
        r
        for r in archived_case
        if (r["scene"], r["slot"], r["loss"]) == ("bounce", 0, 0)
    )
    assert w["initial"]["first_ms"] == 9 and w["initial"]["first"] == "wrong"
    assert w["arms"]["lock8"]["dispatch_ms"] == 17
    assert w["arms"]["lock8"]["outcome"] == "right"
    for arm in ("lock0", "lock2", "lock4"):
        assert w["arms"][arm]["outcome"] == "wrong"
        c = cell_stats([w], arm)
        assert c["layouts"] == {"new_wrong": 1, "lost_right": 1, "lost_timely": 1}


def test_exact_first_proposal_and_schedule(archived_case):
    w = archived_case[0]
    old = {
        **w["initial"],
        "scheduled_ms": w["arms"]["lock8"]["scheduled_ms"],
        "instant": w["arms"]["lock8"]["outcome"],
    }
    study.compare_prior(w, old)
    for k in ("scheduled_ms", "source", "row", "capture_ms", "first_ms"):
        with pytest.raises(ValueError):
            study.compare_prior(w, {**old, k: old[k] + 1})


@pytest.mark.parametrize(
    "field,value",
    [
        ("timely", 1),
        ("scheduled_ms", 17.0),
        ("scheduled_ms", 16),
        ("dispatch_ms", None),
        ("source", -1),
        ("source", None),
        ("source", 999),
        ("capture_ms", True),
        ("arrival_ms", 1000),
        ("arrival_ms", 0),
        ("hit", None),
        ("hit", ["Z", 4, 1]),
        ("outcome", "preempt"),
        ("outcome", "none"),
        ("outcome", "unknown"),
    ],
)
def test_reject_false_terminal_record(archived_case, field, value):
    w = deepcopy(archived_case[0])
    w["arms"]["lock8"][field] = value
    with pytest.raises(ValueError):
        validate(w)


def test_missing_duplicate_and_noninteger_membership(archived_case):
    w = archived_case[0]
    for rows in ([], [w], [w, w], [{**w, "slot": True}], [{**w, "loss": 2}]):
        with pytest.raises(ValueError):
            summarize(rows)


def test_strict_timely_boundary_and_rejected_rewrite(archived_case):
    w = deepcopy(archived_case[0])
    row = w["initial"]
    row["first_ms"] = 22
    for arm, r in w["arms"].items():
        due = 22 + int(arm[-1])
        r.update(
            outcome="right",
            scheduled_ms=due,
            dispatch_ms=due,
            timely=due < 30,
            hit=row["hit"],
            source=row["source"],
            capture_ms=row["capture_ms"],
            arrival_ms=22,
        )
    validate(w)
    w["arms"]["refresh8"]["timely"] = True
    with pytest.raises(ValueError):
        validate(w)


def test_primary_checks_are_paired_not_just_net():
    pair = {"lost_right": 1, "lost_timely": 0, "new_wrong": 0}
    table = {
        "lock8": {"right": 100, "wrong": 10},
        **{a: {"paired": pair, "wrong": 9} for a in PRIMARY},
    }
    assert all(all(flags.values()) for flags in gates(table).values())
    for key, value in pair.items():
        alt = {**table, "lock2": {"paired": {**pair, key: value + 1}, "wrong": 9}}
        assert not all(gates(alt)["lock2"].values())
    assert not gates({**table, "lock8": {"right": 100, "wrong": 0}})["lock2"]["errors"]


def test_protocol_and_exact_archive_bytes(tmp_path, monkeypatch):
    path = tmp_path / "drift.gz"
    path.write_bytes(gzip.compress(encode({"timely": 1})))
    with pytest.raises(ValueError):
        check(path, encode({"timely": True}))
    monkeypatch.setattr(study, "PINS", {path: "changed"})
    with pytest.raises(ValueError, match="protocol"):
        study.verify_plan()
    monkeypatch.setattr(study, "PINS", {})
    monkeypatch.setattr(study, "PRIOR", path)
    with pytest.raises(ValueError, match="prior"):
        study.verify_plan()
