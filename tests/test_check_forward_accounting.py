"""Artificial assignments, effects and clocks. No observations or wall-clock measurements."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from openskydive.check_forward import MS
from openskydive.check_forward.audit import lost, summarize
from openskydive.check_forward.cost import cpu, intervals, paints, segments
from openskydive.check_forward.outcome import (
    endpoints_by_clock,
    navigation,
    revision,
    save,
)
from openskydive.check_forward.paired import (
    compare,
    completion,
    distribution,
    missing,
    paired_times,
    sensitivity,
)
from openskydive.check_forward.plan import plan, population, schedule, sessions
from openskydive.check_forward.recount import assignments, ranks, verify
from openskydive.check_forward.timeline import empty, harm
from openskydive.check_forward.truth import buttons, check_delivery, prefix, trusted


@pytest.mark.parametrize("index", range(24))
def test_preallocated_positions(index):
    spec = plan()
    session = tuple(sessions(spec))[index]
    agenda, tasks = schedule(spec, session)
    expected = [
        r
        for r in assignments(spec)
        if (r["pair"], r["arm"]) == (session[0], session[3])
    ]
    assert len(agenda) == 41 and agenda[-1].kind == "end"
    assert [v.due for v in agenda] == sorted({v.due for v in agenda})
    assert len(tasks) == len(expected) == 20
    for task, claim in zip(tasks, expected, strict=True):
        assert all(getattr(task, k) == v for k, v in claim.items())
    assert sum(t.page_change is True for t in tasks) == 6
    assert sum(t.page_change is False for t in tasks) == 6
    assert sum(t.page_change is None for t in tasks) == 8


@pytest.mark.parametrize("layout", range(6))
@pytest.mark.parametrize("side", [0, 1])
def test_column_order_uses_the_empty_centre_cell(layout, side, monkeypatch):
    """Use the renderer's coordinate loop with inert drawing; no image or font is opened."""
    from openskydive.relay import desk

    class Canvas:
        def copy(self):
            return self

        def __getattr__(self, name):
            if name in {"paste", "text", "ellipse", "rounded_rectangle"}:
                return lambda *a, **k: None
            raise AttributeError(name)

    scene = {"seed": 416332 + layout, "flipped": bool(layout % 2), "page": side}
    monkeypatch.setattr(desk, "wallpaper", lambda value: Canvas())
    monkeypatch.setattr(desk.ImageDraw, "Draw", lambda im: im)
    monkeypatch.setattr(desk, "mask", lambda *args: None)
    monkeypatch.setattr(desk, "font", lambda *args: None)
    _, hit, _ = desk.render(desk.Scene(**scene))
    assert buttons(scene) == {k: list(v) for k, v in hit.items()}


@pytest.mark.parametrize(
    "change,expected",
    [
        ({}, True),
        ({"ordinal": 1}, False),
        ({"trusted": False}, False),
        ({"focused": False}, False),
        ({"field": False}, False),
        ({"value": "x"}, False),
        ({"type": "keyup"}, False),
    ],
)
def test_enter_identity(change, expected):
    event = {
        "ordinal": 0,
        "trusted": True,
        "type": "keydown",
        "value": "note",
        "focused": True,
        "field": True,
        **change,
    }
    assert trusted(event, "note", 0) is expected


@pytest.mark.parametrize(
    "start,end,labels",
    [
        (120, 145, []),
        (120, 148, []),
        (120, 149, ["unknown_order"]),
        (120, 151, ["unknown_order"]),
        (150, 155, ["expired_queued"]),
        (165, 168, ["expired_registered"]),
        (200, 210, ["expired_closed"]),
    ],
)
def test_queue_brackets(start, end, labels):
    row = {
        "harm": {},
        "times": {
            "arrival": 100,
            "planned_until": 149,
            "until": 150,
            "invalidated": 160,
            "close": 200,
        },
    }
    event = {
        "ordinal": 0,
        "trusted": True,
        "type": "click",
        "field": False,
        "button": 0,
        "x": 48,
        "y": 16,
    }
    call = {"start": start, "end": start + 1}
    take = {"at": end - 1, "end": end, "value": [48, 16]}
    evidence = check_delivery(row, "input:0", call, take, event, 0)
    assert evidence["trusted"] and evidence["interval"] == [start, end]
    assert row["harm"].get("input:0", []) == labels
    if labels:
        harm(row, "input:0", labels[0])
        assert len(row["harm"]) == len(row["harm"]["input:0"]) == 1


@pytest.mark.parametrize(
    "new,expected",
    [
        ([], False),
        ([{"event": "save", "window": "A", "outcome": "applied"}], True),
        ([{"event": "save", "window": "B", "outcome": "applied"}], False),
        ([{"event": "save", "window": "A", "outcome": "ignored"}], False),
        ([{"event": "save", "window": "A", "extra": 0}], False),
    ],
)
def test_pending_log_only_gains_terminal_outcome(new, expected):
    pending = [{"event": "save", "window": "A"}]
    assert prefix(pending, new) is expected
    if expected:
        assert not prefix(new, pending)
        assert not prefix(new, [{**new[0], "outcome": "refused"}])


def timed():
    return {
        "code": "X",
        "request": 2,
        "status": "handled",
        "deadline": 100,
        "harm": {},
        "times": {
            "arrival": 110,
            "d": 100,
            "planned_until": 201,
            "until": 215,
            "issue": 130,
        },
    }


@pytest.mark.parametrize(
    "end,y,actual,planned",
    [
        (None, 0, 0, 0),
        (109, 0, 0, 0),
        (110, 1, 1, 1),
        (199, 1, 1, 1),
        (200, 1, 1, 0),
        (203, 1, 1, 0),
        (209, 1, 1, 0),
        (210, 1, 0, 0),
        (213, 1, 0, 0),
        (214, 0, 0, 0),
        (215, 0, 0, 0),
    ],
)
def test_two_origins_and_strict_boundaries(end, y, actual, planned):
    row = timed()
    endpoints_by_clock(row, end)
    assert (row["Y"], row["T_a"], row["T_d"]) == (y, actual, planned)


@pytest.mark.parametrize(
    "offset,under", [(30 * MS - 1, 1), (30 * MS, 0), (30 * MS + 1, 0)]
)
def test_first_issue_uses_external_arrival(offset, under):
    row = timed()
    row["times"].update(until=100 * MS, planned_until=100 * MS, issue=110 + offset)
    endpoints_by_clock(row, 70 * MS)
    assert row["Y"] == 1 and row["first30_a"] == under
    assert row["T_a"] == 0 and row["first30_d"] == 0


@pytest.mark.parametrize(
    "late,commit,wrong",
    [
        (True, False, False),
        (False, True, False),
        (False, False, False),
        (True, False, True),
    ],
)
def test_save_accept_does_not_substitute_for_visit_or_commit(late, commit, wrong):
    row = timed()
    text = "项目进度01完成"
    mutation = 223 if late else 165
    row.update(
        target="A",
        prefix_complete=True,
        committed=commit,
        checks=[{"valid": True}],
        effects=[
            {
                "action": 0,
                "write": ["B" if wrong else "A", text],
                "open": None,
                "flip": False,
                "key": "save",
                "blocked": False,
                "before": {"window": "A"},
                "after": {"status": "saved"},
                "delivery": {"order": ["live", "live"], "trusted": True},
                "applied": mutation + 2,
                "mutation": mutation,
                "mutation_start": mutation - 1,
            }
        ],
    )
    row["times"].update(
        apply=mutation + 2, accept_raw=mutation + 4, consumer_end=mutation + 6
    )
    if commit:
        row["times"]["commit"] = mutation + 5
    actions = [
        {
            "goal": "A",
            "input": text,
            "guards": [[135, True], [145, True]],
            "checks": [{"verdict": "accept", "mismatch": 0.03}],
        }
    ]
    endpoints_by_clock(row, save(row, actions))
    assert row["Y"] == int(commit and not late and not wrong)
    assert row["in_flight"] is (late and not wrong)
    assert bool(row["harm"]) is wrong


def test_authorized_extra_O_visit_vetoes_V():
    scene = {"seed": 416332, "flipped": False, "page": 0}
    old = timed()
    old.update(
        request=16,
        code="O",
        before=scene,
        target="L",
        version=28,
        Y=0,
        effects=[
            {
                "action": 0,
                "key": "L",
                "delivery": {"interval": [125, 130], "trusted": True},
                "write": None,
                "open": "L",
                "flip": False,
                "inputs": [0],
            }
        ],
    )
    old["times"]["invalidated"] = 216
    actions = [{"sent": 135}]
    assert navigation(old, actions) is None
    assert old["harm"] == {"application:0": ["extra_visit"], "input:0": ["extra_click"]}
    tl = SimpleNamespace(
        j={"actions": actions, "transactions": []}, clock=int, group=lambda *args: []
    )
    new = timed()
    new.update(code="V", request=17)
    new["times"].update(arrival=215, d=201, issue=217, until=400, planned_until=400)
    status = revision(old, new, tl)
    assert not status["before_input"] and new["group_veto"]
    assert status["interruption"] == "delivered" and not status["intercepted"]
    endpoints_by_clock(new, 270)
    assert new["Y"] == 0


@pytest.mark.parametrize(
    "size,full50,full95",
    [
        (0, None, None),
        (119, None, None),
        (120, 119, None),
        (204, 119, None),
        (227, 119, None),
        (228, 119, 227),
        (240, 119, 227),
    ],
)
def test_full_quantile_keeps_missing(size, full50, full95):
    rows = [
        {"completion_a": x if x < size else None, "T_a": int(x < size)}
        for x in range(240)
    ]
    report = completion(rows, "a")
    assert (report["full_p50"], report["full_p95"]) == (full50, full95)
    assert report["available"]["observed"] == size
    assert report["available"]["missing"] == 240 - size


def test_missing_clocks_are_never_zero_imputed():
    x = paired_times([(None, None), (10, None), (None, 10), (30, 31), (20, 4)])
    assert x["C_only"] == x["F_only"] == x["neither"] == 1
    assert x["delta"]["p50"] == -7.5 and x["delta"]["observed"] == 2
    assert distribution([])["p95"] is None


@pytest.mark.parametrize(
    "layouts",
    [
        [0] * 6,
        [1] * 6,
        [-40, 0, 0, 0, 0, 40],
        [-1, 3, 3, -2, 5, 0],
        [4, 0, 0, 0, 0, 0],
        [3, 4, 3, 3, 3, 2],
    ],
)
def test_two_resampling_methods(layouts):
    values = sensitivity(layouts)
    assert values["interval"] == ranks(layouts)
    assert values["delete"] == [sum(layouts[:k] + layouts[k + 1 :]) for k in range(6)]


def test_missing_series_stays_480(tmp_path):
    spec = plan()
    results = {}
    for session in sessions(spec):
        name = session[0] + session[3]
        rows = lost(
            schedule(spec, session)[1], "series", tmp_path / name, absent_proven=True
        )
        results[name] = {"rows": rows, "verified": False, "stage": "series"}
    report = summarize(spec, results)
    assert report["independent"]["requests"] == 480
    assert report["cells"]["Y"]["neither"] == 240 and report["costs"] is None
    assert not report["eligible_for_review"] and report["no_extra_work"] is None
    assert report["arms"]["C"]["status"] == {"not_launched": 240}
    for arm in "CF":
        assert report["arms"][arm]["completion"]["d"]["full_p50"] is None
        assert report["arms"][arm]["unobserved"] == 240


def artificial_comparison():
    """Construct a positive control with exactly four D gains per wave and no model fields."""
    spec = plan()
    info = {}
    rows = []
    for r in population(spec):
        s = r.pair + r.arm
        info[s] = {
            "verified": True,
            "supervision": True,
            "initialization": {"correct": True},
            "cost": {
                "endpoints_ok": True,
                "reader": 100,
                "capture": 100,
                "cpu": 100,
                "lifetime_cpu": 120,
                "uncovered": 0,
                "unpublished": 0,
            },
        }
        row = empty(r, "handled")
        row.update(
            setup=None,
            actions=[],
            eligible=int(r.code == "D"),
            forced=int(r.arm == "F" and r.code == "D"),
        )
        row["times"].update(
            d=r.due,
            arrival=r.due,
            until=r.close,
            planned_until=r.close,
            issue=r.due + 21 * MS,
        )
        delay = (
            r.deadline
            if r.code == "D" and r.arm == "C" and r.layout < 4 and r.request == 0
            else 50 * MS
        )
        ok = r.code not in ("X", "O")
        endpoints_by_clock(row, r.due + delay if ok else None)
        rows.append(row)
    return spec, info, rows


def test_two_recounts_on_control_and_changed_decision():
    spec, info, rows = artificial_comparison()
    # Four of six layouts improve. The two zero-gain layouts may both be redrawn.
    report = compare(spec, rows, info)
    assert report["eligible_for_review"]
    assert report["cells"]["T_a"]["net"] == report["cells"]["T_d"]["net"] == 8
    assert verify(spec, rows, info, report)["pairs"] == 240
    bad = deepcopy(report)
    bad["gates"]["T_d_lower"] = False
    with pytest.raises(ValueError):
        verify(spec, rows, info, bad)


@pytest.mark.parametrize(
    "field,value,passed",
    [
        ("reader", 125, True),
        ("reader", 126, False),
        ("cpu", 110, True),
        ("cpu", 111, False),
        ("lifetime_cpu", 132, True),
        ("lifetime_cpu", 133, False),
        ("capture", 95, True),
        ("capture", 94, False),
        ("uncovered", 1, False),
        ("unpublished", 1, False),
    ],
)
def test_exact_ratios_are_computed_on_arm_totals(field, value, passed):
    spec, info, rows = artificial_comparison()
    for name in info:
        if name.endswith("F"):
            info[name]["cost"][field] = value
    result = compare(spec, rows, info)
    assert result["gates"]["cost_" + field] is passed
    assert result["no_extra_work"] is (field not in ("reader", "cpu", "lifetime_cpu"))
    assert verify(spec, rows, info, result)["requests"] == 480


def test_reject_dropped_and_reassigned_rows():
    spec, info, rows = artificial_comparison()
    with pytest.raises(ValueError):
        compare(spec, rows[:-1], info)
    rows[0] = missing(next(iter(population(spec))), "unknown")
    rows[0]["target"] = "?"
    with pytest.raises(ValueError):
        compare(spec, rows, info)


def test_segments_keep_crossing_work_and_exclude_right_edge():
    t = 2 * MS
    end = t + 10**10
    rows = [{"times": {"d": t + i * MS}} for i in range(1, 21)]
    periods = [
        (0, t),
        (t, t + 8),
        (t + MS, t + 2 * MS),
        (end - 1, end + 9),
        (end, end + 100),
        (t + 10 * MS, None),
    ]
    item = segments(t, rows, periods)
    assert len(item["segments"]) == 21
    assert item["count"] == 3 and item["all"] == 6
    assert item["segments"][0] == item["segments"][1] == item["segments"][-1] == 1
    assert item["unreturned"] == item["cross_in"] == item["cross_out"] == 1
    assert intervals([(3, 9), (5, 8), (7, 11), (14, 15)]) == {"sum": 14, "union": 9}


@pytest.mark.parametrize("end,covered", [(199, True), (200, False), (201, False)])
def test_environment_coverage_requires_completion_before_stop(end, covered):
    timeline = SimpleNamespace(rows=[{"times": {"close": 300}}])
    evidence = {
        "captures": [{"seq": 1, "start_ns": 140, "end_ns": end}],
        "draws": [
            {"id": 0, "action": None},
            {"id": 1, "slot": 0, "action": 0, "ack": 140},
            {"id": 2, "action": 1, "slot": 0, "start": 200, "ack": 310},
        ],
    }
    a, b = paints(timeline, evidence, {"draw_changes": [1, 2]})
    assert bool(a["frames"]) is covered
    assert b["nonpositive"] and b["cross_slot"] and not b["frames"]


@pytest.mark.parametrize(
    "delta,valid", [(-5 * MS, True), (0, True), (5 * MS, True), (5 * MS + 1, False)]
)
def test_cpu_endpoints_account_for_whole_job(delta, valid):
    def point(t, user, kernel, active):
        return {
            "before": t,
            "after": t,
            "user": user,
            "kernel": kernel,
            "active": active,
            "total": 4,
            "terminated": 0,
        }

    t0 = 10**9
    end = t0 + 10**10
    receipt = {
        "status": 0,
        "member": True,
        "limits": 0x2000,
        "forced_exit": False,
        "closed": True,
        "created": 0,
        "assigned": 1,
        "resumed": 2,
        "exited": end + 100 * MS,
        "samples": [point(t0 + delta, 6, 3, 4), point(end, 30, 8, 4)],
        "final": point(end + 101 * MS, 33, 12, 0),
    }
    summary = cpu(receipt, t0)
    assert summary["endpoints_ok"] is valid
    assert summary["cpu"] == 2900 and summary["lifetime_cpu"] == 4500
    receipt["final"]["active"] = 1
    with pytest.raises(ValueError):
        cpu(receipt, t0)
