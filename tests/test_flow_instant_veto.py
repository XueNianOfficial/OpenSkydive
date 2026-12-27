"""Adversarial checks on the offline instant-reader veto experiment."""

from dataclasses import replace
from itertools import pairwise

import pytest

from openskydive.flow import instant_veto as study
from openskydive.flow.instant_veto_design import CADENCES, SCENES, SIZE, design
from openskydive.flow.instant_veto_report import gate, summarize, timely
from openskydive.flow.source_scene import Clock, Command, render
from openskydive.flow.source_status_scene import design as previous_design


def _case():
    # Pop to C at 100 ms. First hit at +8, conflict at +13, dispatch at +16.
    commands = (
        Command(0, "bind", "A"),
        Command(20, "push", "B"),
        Command(40, "revise", "C"),
        Command(60, "push", "D"),
        Command(100, "pop", None),
        Command(200, "pop", None),
    )
    captures = ((100, 8, None), (108, 5, 15), (116, 5, None), (200, 5, None))
    clock = Clock(commands, 300, ("C", "A"), captures)
    return replace(next(design()), timing=clock, effects=((8, 8), (8, 8)))


def _read(case, scene):
    events = study.arrivals(case.timing, study.observe(case, scene), 0)
    return study.decide(case.timing.commands, case.timing.end, events)


def test_new_draws_have_new_coordinates_and_unlabelled_returns():
    previous = {case.layout.centers for case in previous_design()}
    cases = list(design())
    unique = {c.layout.centers for c in cases}
    assert len(cases) == len(unique) == 2 * SIZE
    assert not unique.intersection(previous)
    for c in cases:
        a, b = c.timing.commands[4:]
        assert a.target is b.target is None
        assert c.spare not in c.layout.centers
        assert c.timing.restored == (
            c.timing.commands[2].target,
            c.timing.commands[0].target,
        )
        assert all(
            later[0] - earlier[0] in CADENCES[c.layout.split]
            for earlier, later in pairwise(c.timing.captures)
        )


@pytest.mark.parametrize(
    ("scene", "correct", "veto"),
    [
        ("steady", True, "right"),
        ("move", False, "blocked"),
        ("bounce", True, "blocked"),
        ("disable", False, "blocked"),
        ("blink", True, "blocked"),
        ("hide", False, "blocked"),
        ("return", True, "blocked"),
        ("twin", False, "wrong"),
    ],
)
def test_last_observed_change_can_reverse_before_dispatch(scene, correct, veto):
    case = _case()
    pick = _read(case, scene)[0]
    r = study.score(case, scene, 0, pick)
    assert r["scheduled_ms"] == 16 and r["first_ms"] == 8
    assert r["source_right"]
    assert r["instant"] == ("right" if correct else "wrong")
    assert r["veto"] == veto
    assert timely(r, "instant") == correct


def test_missing_target_cannot_reuse_old_binding():
    case = _case()
    assert _read(case, "absent") == [None, None]
    assert study.score(case, "absent", 0, None)["veto"] == "none"


def test_hidden_disable_has_no_observable_hint():
    case = _case()
    assert study.observe(case, "twin") == study.observe(case, "steady")
    assert _read(case, "twin") == _read(case, "steady")
    assert study.world(case, "twin", 116)[1] != study.world(case, "steady", 116)[1]


def test_empty_and_disabled_signals_are_distinct_in_rgb_only():
    case = _case()
    before = study.world(case, "blink", 107)[0]
    off = study.world(case, "blink", 108)[0]
    gone = study.world(case, "hide", 108)[0]
    assert before == study.world(case, "blink", 116)[0]
    assert len({render(x).tobytes() for x in (before, off, gone)}) == 3
    blank = study.observe(case, "hide")[1]
    negative = study.observe(case, "blink")[1]
    assert blank[0] != negative[0] and blank[1:] == negative[1:]


def test_dropped_source_skips_both_channels_without_renumbering():
    c = _case()
    clock = replace(
        c.timing,
        captures=((100, 8, 16), (108, 5, 15), (116, 5, None), (200, 5, 20)),
    )
    case = replace(c, timing=clock)
    samples = study.observe(case, "steady")
    rows = study.arrivals(clock, samples, 1)
    assert [e.frame.source for e in rows] == [1, 2, 1]
    with pytest.raises(ValueError):
        study.arrivals(clock, samples, True)
    with pytest.raises(ValueError):
        study.arrivals(clock, samples[:-1], 0)


def test_late_movement_is_indistinguishable_until_a_new_frame_arrives():
    c = _case()
    case = replace(c, effects=((12, 8), (12, 8)))
    pick = _read(case, "move")[0]
    assert pick == _read(case, "steady")[0]
    assert study.score(case, "move", 0, pick)["veto"] == "wrong"


@pytest.mark.parametrize(("delay", "vote"), [(8, "conflict"), (9, "missing")])
def test_deadline_includes_tie_but_never_future_data(delay, vote):
    c = _case()
    t = replace(c.timing, captures=((100, 8, None), (108, delay, None)))
    case = replace(c, timing=t)
    pick = _read(case, "move")[0]
    assert pick[3] == vote
    tied = (*t.commands[:5], Command(116, "pop", None))
    events = study.arrivals(t, study.observe(case, "move"), 0)
    assert study.decide(tied, t.end, events)[0][3] == "preempt"


def test_slow_same_capture_cannot_supply_second_source():
    c = _case()
    t = replace(c.timing, captures=((100, 8, 15),))
    assert _read(replace(c, timing=t), "steady")[0][3] == "missing"


def test_strict_clock_and_integer_gates():
    assert timely({"instant": "right", "scheduled_ms": 29}, "instant")
    assert not timely({"instant": "right", "scheduled_ms": 30}, "instant")
    base = {"instant": {"right": 100, "wrong": 10}, "veto": {"wrong": 9}}
    pairs = {"blocked_right": 1, "lost_timely": 0, "new_wrong": 0}
    assert all(gate({**base, "paired": pairs}).values())
    for key in pairs:
        invalid = {**pairs, key: pairs[key] + 1}
        assert not all(gate({**base, "paired": invalid}).values())
    assert not gate({**base, "veto": {"wrong": 10}, "paired": pairs})["reduce_wrong"]


@pytest.fixture(scope="module")
def report():
    return study.run()


def test_complete_paired_counts_and_no_cherry_picking(report):
    episodes = report["episodes"]
    assert len(episodes) == 2 * SIZE * len(SCENES) * 2
    summary = report["summary"]
    assert summary["passed"] == all(
        all(g.values()) for g in summary["checks"].values()
    )
    assert len(summary["checks"]) == 4
    for name in summary["checks"]:
        data = summary["table"][name]
        assert data["n"] == 1024
        assert summary["table"][name + "/twin"]["n"] == 128
        assert data["no_proposal"] >= 128
        delta, pairs = data["delta"], data["paired"]
        assert delta["timely"] == -pairs["lost_timely"]
        assert delta["right"] == -pairs["blocked_right"]
        assert delta["wrong"] == -pairs["blocked_wrong"]
        assert delta["abstain"] == pairs["blocked_right"] + pairs["blocked_wrong"]
        for arm in ("instant", "veto"):
            assert sum(data[arm][k] for k in ("right", "wrong", "abstain")) == 1024
    with pytest.raises(ValueError, match="missing"):
        summarize(episodes[:-1])
    with pytest.raises(ValueError, match="duplicate"):
        summarize([*episodes[1:], episodes[1]])


def test_reconstruct_fresh_votes_from_archive_without_decision_code(report):
    # Reconstruct each vote from the delivered reads. Do not ask decide(),
    # inspect_newer() or the emulator whether a packet had conflicted.
    designs = {
        (d["layout"]["split"], d["layout"]["index"]): d for d in report["design"]
    }
    # Post-hoc: preserve all earlier history, varying only this return's
    # transient effect to make it permanent. Compare delivered RGB digests.
    permanent = {"bounce": "move", "blink": "disable", "return": "hide"}
    blocked = {k: [0, 0] for k in report["summary"]["checks"]}
    for e in report["episodes"]:
        d = designs[e["cadence"], e["index"]]
        t = d["timing"]
        cap = t["captures"]
        rows = []
        lost = set()
        if e["loss"]:
            for cmd in t["commands"][4:]:
                lost.add(next(s for s, item in enumerate(cap) if item[0] >= cmd["at"]))
        for j, (start, fast, slow) in enumerate(cap):
            if j in lost:
                continue
            image = d["images"][e["scene"]][j]
            for channel, delay in enumerate((fast, slow)):
                if delay is not None and start + delay < t["end"]:
                    hits = d["readings"][image][channel]
                    rows.append((start + delay, j, channel, hits))
        rows.sort()
        for slot, window in enumerate(e["windows"]):
            start = t["commands"][slot + 4]["at"]
            end = t["end"] if slot else t["commands"][5]["at"]
            goal = t["commands"][2 if not slot else 0]["target"]
            # A target can be present at the command and become unavailable
            # before even the first unlost source. Check delivered hits directly.
            eligible = [
                i
                for i, (at, sid, ch, hits) in enumerate(rows)
                if ch == 0
                and start <= cap[sid][0] <= at < end
                and sum(h[0] == goal for h in hits) == 1
            ]
            if window["first"] == "none":
                assert not eligible
                continue
            assert window["row"] == eligible[0]
            when, source, channel, values = rows[window["row"]]
            target = window["hit"][0]
            assert channel == 0 and source == window["source"]
            assert window["hit"] in values and when - start == window["first_ms"]
            assert start <= cap[source][0] <= when
            assert target == goal
            expiry = start + window["scheduled_ms"]
            if expiry >= end:
                assert window["followup"] == "preempt"
                continue
            votes = [
                [h for h in hits if h[0] == target] == [window["hit"]]
                for at, sid, _, hits in rows[window["row"] + 1 :]
                if at <= expiry and sid > source
            ]
            expected = "conflict" if False in votes else "agree" if votes else "missing"
            assert window["followup"] == expected
            if window["instant"] == "right" and window["veto"] == "blocked":
                cell = f"{e['cadence']}/{e['loss']}"
                alt = permanent[e["scene"]]
                same = all(
                    d["images"][e["scene"]][j] == d["images"][alt][j]
                    for at, j, _, _ in rows
                    if at <= expiry and cap[j][0] >= start
                )
                blocked[cell][0] += 1
                blocked[cell][1] += int(same)
    assert blocked == {
        "dense/0": [72, 69],
        "dense/1": [84, 81],
        "sparse/0": [18, 18],
        "sparse/1": [18, 18],
    }


def test_summary_rejects_replacement_or_clock_change(report):
    first, *rest = report["episodes"]
    one, two = first["windows"]
    assert one["instant"] == "right"
    for change in ({"veto": "wrong"}, {"scheduled_ms": one["scheduled_ms"] + 1}):
        altered = {**first, "windows": [{**one, **change}, two]}
        with pytest.raises(ValueError):
            summarize([altered, *rest])
