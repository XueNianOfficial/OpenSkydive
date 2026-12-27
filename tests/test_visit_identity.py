"""Synthetic visit tests: no browser, rendering, checkpoint, device sample or live model."""

import asyncio
from base64 import b64encode
from contextlib import asynccontextmanager
from copy import deepcopy
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from io import BytesIO
from types import SimpleNamespace

import numpy as np
import pytest

from openskydive.overlap.disclosure import fingerprint
from openskydive.relay.environment import Desktop
from openskydive.visit_study import (
    admission,
    collect,
    contrasts,
    driver,
    events,
    journal,
    local,
    metrics,
    plan,
    timing,
    validation,
    vision,
)

S = plan.SECOND
P = float(np.float32(1 / 3))
POINTS = {"B": (48, 80), "C": (208, 80), ">": (368, 80)}


def artificial_order():
    """Different seeds and order from the live design, with identical factor counts."""
    return [
        {
            "wave": wave,
            "episode": (wave - 1) * 48 + index * 8 + target * 4 + k + 1,
            "flipped": bool(index % 2),
            "seed": index,
            "goal": goal,
            "word": word,
        }
        for wave in (1, 2)
        for index in range(6)
        for target, goal in enumerate("BC")
        for k, word in enumerate(("AA", "AI", "II", "IA"))
    ]


class Clock:
    def __init__(self):
        self.t = 31 * S

    def now(self):
        self.t += 10_000
        return self.t


class MockPage:
    """Only the small JS surface that the simulator and passive probe use."""

    def __init__(self):
        self.clicks = []
        self.queue = []
        self.mouse = self
        self.paints = 0
        self.url = "about:blank"
        self.installed = False
        self.context = SimpleNamespace(
            browser=SimpleNamespace(version="123.0.0.0"), pages=[self]
        )

    async def click(self, x, y):
        self.clicks.append([x, y, 0, True])
        self.queue.append([x, y])

    async def evaluate(self, script):
        if script == driver.INSTALL:
            assert not self.installed
            self.installed = True
            return [960, 576, 1]
        if script == driver.READ:
            return deepcopy(self.clicks)
        if script == driver.CLEAR:
            self.clicks.clear()
            return []
        if script == driver.PAINT:
            self.paints += 1
            return True
        if script == "window.reset()":
            self.queue.clear()
            return None
        assert script == "window.take()"
        return self.queue.pop(0)


class MockDesk(Desktop):
    """Exercise the original pop, dispatch, log and opens logic with no rendering."""

    async def draw(self):
        self.buttons = dict(POINTS)


def fake_frame(key, role, goal, now, omit=False):
    scores = [0.0] * 29
    cells = [0] * 29
    scores[1] = scores[2] = 0.0 if omit else 0.75
    cells[1], cells[2] = 61, 66
    tag = "d" if omit else "a"
    return {
        "key": [*key, role],
        "seq": 4 * (key[0] - 1) + 2 * key[1] - int(role == "B"),
        "times": [now() for _ in range(8)],
        "jpeg": "1" + tag * 63,
        "rgb": "2" + tag * 63,
        "grid": "3" + tag * 63,
        "scores": scores,
        "cells": cells,
        "prediction": None if omit else ["open", list(POINTS[goal])],
    }


class Synthetic:
    """Coordinates depend on the requested goal. All four paths share the same input."""

    def __init__(self, clock, store, omit=()):
        self.now = clock.now
        self.store = store
        self.omit = omit
        self.calls = []

    async def acquire(self, cdp, key, role, goal):
        assert cdp is None
        frame = fake_frame(
            key, role, goal, self.now, role == "B" and key[1] in self.omit
        )
        self.store.event("frame", frame)
        return frame, frame["seq"]

    def judge_open(self, key, before, after, goal):
        self.calls.append([before, after, goal])
        call = {
            "key": [*key, "open"],
            "seq": [before, after],
            "times": [self.now(), self.now()],
            "features": ([0.75] + [0.0] * 5) * 2 + [0.0, 1.0, 0.0],
            "logits": [0.0] * 3,
            "probabilities": [P] * 3,
            "verdict": "accept",
        }
        self.store.event("effect", call)
        return call


def one(tmp_path, word="AI", *, omit=(), goal="B", desk=None):
    clock = Clock()
    store = journal.Store(tmp_path, BytesIO())
    observer = Synthetic(clock, store, omit)
    desk = desk or MockDesk(MockPage())
    spec = {**artificial_order()[0], "word": word, "goal": goal}
    row = asyncio.run(driver.episode(desk, None, observer, spec))
    assert store.stream.getvalue() == b"".join(
        map(journal.encoded, journal.events([row]))
    )
    validation.episode(row, spec)
    return row, observer, desk


def cold_readings():
    flags = [[i * S, True, True, True] for i in range(1, 32)]
    checks = [
        {
            "phase": "cold",
            "index": i,
            "at": i * S,
            "cursor": i,
            "cpu": [S, 65, 100],
        }
        for i in range(1, 32)
    ]
    return flags, checks


class SyntheticMonitor(Clock):
    def __init__(self):
        super().__init__()
        self.flags, self.checks = cold_readings()

    def check(self, phase, index):
        at = self.now()
        self.checks.append(
            {
                "phase": phase,
                "index": index,
                "at": at,
                "cursor": 31,
                "cpu": [at - 31 * S, 80, 100] if phase == "finish" else None,
            }
        )


@pytest.fixture
def batch(tmp_path, monkeypatch):
    pages = []

    @asynccontextmanager
    async def stub(*, show):
        assert show is False
        page = MockPage()
        pages.append(page)
        yield MockDesk(page), None

    monkeypatch.setattr(driver, "desktop", stub)
    monkeypatch.setattr(plan, "order", artificial_order)
    monitor = SyntheticMonitor()
    with (
        (tmp_path / "episodes.jsonl").open("xb") as episodes,
        (tmp_path / "lifecycle.jsonl").open("xb") as life,
        (tmp_path / "journal.jsonl").open("xb") as stream,
    ):
        observer = Synthetic(monitor, journal.Store(tmp_path, stream))
        monitor.check("load", 0)
        asyncio.run(driver.collect(observer, monitor, episodes, life))
        monitor.check("finish", 0)
    with (
        (tmp_path / "board.jsonl").open("xb") as board,
        (tmp_path / "resources.jsonl").open("xb") as resources,
    ):
        for at, *_ in monitor.flags:
            journal.emit(board, [at, 15.0, 1000.0, 20480.0, 60.0, 40.0])
        for row in monitor.checks:
            journal.emit(resources, row)
    assert len(pages) == 2 and all(p.installed and p.paints == 144 for p in pages)
    assert len(observer.calls) == 192 and observer.calls[-1] == [383, 384, "C"]
    return (
        journal.rows(tmp_path / "episodes.jsonl"),
        journal.rows(tmp_path / "lifecycle.jsonl"),
        admission.evidence(tmp_path),
    )


def test_schedule_metadata_only():
    rows = plan.order()
    assert len(rows) == 96 and fingerprint(rows) == plan.ORDER
    assert [r["episode"] for r in rows] == list(range(1, 97))
    keys = [(r["seed"], r["flipped"], r["goal"], r["word"]) for r in rows]
    assert keys[:48] == keys[48:][::-1] and len(set(keys)) == 48
    assert all(r["wave"] == 1 + i // 48 for i, r in enumerate(rows))
    for n, seed in enumerate(plan.SEEDS):
        for j, goal in enumerate("CB" if n % 2 else "BC"):
            for k in range(4):
                assert keys[n * 8 + j * 4 + k] == (
                    seed,
                    bool(n % 2),
                    goal,
                    ("AA", "AI", "II", "IA")[(2 * n + j + k) % 4],
                )


@pytest.mark.parametrize(
    "args",
    [
        (False, 1, "B"),
        (0, 1, "V"),
        (97, 2, "V"),
        (1, True, "B"),
        (1, 3, "B"),
        (1, 1, "X"),
    ],
)
def test_invalid_frame_key(args):
    with pytest.raises(ValueError):
        plan.frame_seq(*args)


@pytest.mark.parametrize("word", ("AA", "AI", "II", "IA"))
@pytest.mark.parametrize("goal", ("B", "C"))
def test_independent_faults_each_request(tmp_path, word, goal):
    row, observer, desk = one(tmp_path, word, goal=goal)
    observed = events.label(row)
    assert all(t["complete"] for t in observed)
    assert [t["target_visit"] for t in observed] == [c == "A" for c in word]
    assert desk.opens == [goal] * word.count("A")
    assert observer.calls == [[1, 2, goal], [3, 4, goal]]
    assert desk.scene.tick == 2 and desk.page.paints == 3
    first, second = row["requests"]
    assert first["post"] == second["pre"] and first["post"] is not second["pre"]
    assert first["post"]["opens"] == [goal] * word[:1].count("A")
    assert second["post"]["opens"] == desk.opens
    for i, q in enumerate(row["requests"]):
        assert q["armed"] == ({"open": "silent"} if word[i] == "I" else {})
        assert q["post"]["faults"] == {}
        assert q["post"]["clicks"][-1] == [*POINTS[goal], 0, True]
        assert q["point"] == list(POINTS[goal])
        assert q["sent"] < q["settle"][0] < q["settle"][1] < q["V"]["times"][0]
    assert observed[0]["ready_before"] is (goal == "B")
    assert observed[1]["ready_before"] is (goal == "B" or word[0] == "A")


@pytest.mark.parametrize("word", ("IA", "AI", "II"))
def test_omitted_first_does_not_consume_next_letter(tmp_path, word):
    row, observer, desk = one(tmp_path, word, omit=(1,))
    a, b = row["requests"]
    t, u = events.label(row)
    assert t["issues"] == ["omitted"] and t["target_visit"] is False
    assert a["pre"] == a["post"] and a["armed"] is a["effect"] is a["issue"] is None
    assert a["V"]["seq"] == 2 and b["B"]["seq"] == 3
    assert u["complete"] and u["target_visit"] is (word[1] == "A")
    assert desk.scene.tick == 1 and observer.calls == [[3, 4, "B"]]
    spans = timing.intervals(a)
    assert spans["query_to_issue"] is spans["query_to_accept"] is None
    assert spans["part_omitted_to_V"] > 0
    assert all(v is None for v in metrics.decisions(a, "B").values())


def test_wrong_target_is_retained(tmp_path):
    class Wrong(MockDesk):
        async def draw(self):
            self.buttons = {"D": POINTS["B"]}

    row, _, desk = one(tmp_path, "AI", desk=Wrong(MockPage()))
    a, b = events.label(row)
    assert a["visits"] == ["D"] and b["visits"] == []
    assert desk.opens == ["D"]
    assert all(
        not x["target_visit"] and x["issues"] == ["wrong_target"] for x in (a, b)
    )
    assert (
        metrics.series([metrics.detail(row, [a, b])])["requests"]["wrong_visits"] == 1
    )


def test_miss_leaves_unused_fault_until_next_choice(tmp_path):
    class Miss(MockDesk):
        async def draw(self):
            self.buttons = {}

    row, _, desk = one(tmp_path, "IA", desk=Miss(MockPage()))
    a, b = row["requests"]
    assert a["post"]["faults"] == b["pre"]["faults"] == {"open": "silent"}
    assert b["armed"] == desk.faults == {}
    assert all(t["issues"] == ["wrong_target"] for t in events.label(row))


def test_truth_never_read_from_control(tmp_path):
    row, _, _ = one(tmp_path, "IA")
    row["spec"]["word"] = "AI"
    a, b = events.label(row)
    assert a["target_visit"] is False and b["target_visit"] is True
    assert a["issues"] == b["issues"] == ["deviated_from_control"]


@pytest.mark.parametrize(
    "path,value",
    [
        (("clicks",), []),
        (("clicks", 0, 3), False),
        (("clicks", 0, 2), 1),
        (("clicks", 0, 1), 42),
        (("clicks",), [[48, 80, 0, True]] * 2),
        (("opens",), []),
        (("opens",), ["B", "B"]),
        (("opens",), ["C"]),
        (("log",), []),
        (("log", 0, "window"), "C"),
        (("log", 0, "outcome"), "ignored"),
        (("log", 0, "outcome"), "busy_drop"),
        (("log", 0, "event"), "D"),
        (("scene", "tick"), 2),
        (("scene", "flipped"), True),
        (("scene", "page"), 1),
        (("scene", "window"), "D"),
        (("faults",), {"open": "silent"}),
    ],
)
def test_inconsistent_evidence_is_unknown(tmp_path, path, value):
    row, _, _ = one(tmp_path)
    first = row["requests"][0]
    replace(first["post"], path, value)
    validation.episode(row, row["spec"])
    labels = events.label(row)
    assert all(t["target_visit"] is None and not t["complete"] for t in labels)
    summary = metrics.series([metrics.detail(row, labels)])
    assert summary["requests"]["rules"]["original"]["missing"] == 2
    assert summary["sequences"]["original"]["missing"] == 1


@pytest.mark.parametrize("field", ("clicks", "log", "opens"))
def test_mutated_prefix_is_not_an_increment(tmp_path, field):
    row, _, _ = one(tmp_path, "AA")
    post = row["requests"][1]["post"]
    post[field][0] = {
        "clicks": [48, 80, 0, False],
        "opens": "D",
        "log": {**post["log"][0], "window": "C"},
    }[field]
    first, second = events.label(row)
    assert first["complete"] and second["target_visit"] is None
    assert "broken_prefix_" + field in second["issues"]


def test_ignore_with_extra_visit_and_omission_with_event(tmp_path):
    row, _, _ = one(tmp_path, "II", omit=(1,))
    for q in row["requests"]:
        q["post"]["opens"].append("B")
    first, second = events.label(row)
    assert "change_without_dispatch" in first["issues"]
    assert "inconsistent_visit_increments" in second["issues"]
    assert first["target_visit"] is second["target_visit"] is None


def replace(obj, path, value):
    for k in path[:-1]:
        obj = obj[k]
    obj[path[-1]] = value


@pytest.mark.parametrize(
    "path,value",
    [
        (("index",), True),
        (("B", "seq"), True),
        (("B", "key", 0), True),
        (("V", "key", 2), "B"),
        (("V", "seq"), 3),
        (("B", "times", 4), 1),
        (("B", "scores", 1), 1),
        (("B", "scores", 0), 1e-7),
        (("B", "scores", 2), float("nan")),
        (("B", "scores", 3), float("inf")),
        (("B", "cells", 2), 540),
        (("B", "cells", 0), False),
        (("B", "cells", 1), 2),
        (("B", "prediction", 0), "page"),
        (("V", "prediction"), None),
        (("V", "grid"), "Z" * 64),
        (("V", "rgb"), "deadbeef"),
        (("B", "jpeg"), "1" * 65),
        (("B", "extra"), 0),
        (("point", 0), 32),
        (("issue",), 1.0),
        (("sent",), 0),
        (("settle",), [0, 0]),
        (("armed",), {"open": "silent"}),
        (("snapshot_start",), -1),
        (("post", "log", 0, "extra"), "x"),
        (("post", "scene", "tick"), True),
        (("post", "clicks", 0, 3), 1),
        (("post", "clicks", 0, 2), False),
        (("pre", "scene", "page"), False),
        (("pre", "scene", "flipped"), 0),
        (("post", "notes"), {"B": "unexpected"}),
        (("post", "saves"), [["B", "unexpected"]]),
        (("effect", "times", 0), 1),
        (("effect", "key", 1), True),
        (("effect", "seq"), [2, 1]),
        (("effect", "features", 0), 0.0),
        (("effect", "features", 12), -0.0),
        (("effect", "logits", 0), 1.0),
        (("effect", "probabilities", 1), 0.25),
        (("effect", "verdict"), "wait"),
        (("end",), None),
    ],
)
def test_reject_unbound_or_mistyped_evidence(tmp_path, path, value):
    row, _, _ = one(tmp_path)
    replace(row["requests"][0], path, value)
    with pytest.raises(ValueError):
        validation.episode(row, row["spec"])


def test_wrong_second_request_frame_even_when_pixels_equal(tmp_path):
    row, _, _ = one(tmp_path)
    a, b = row["requests"]
    assert a["V"]["rgb"] == b["B"]["rgb"]
    b["B"] = a["V"]
    with pytest.raises(ValueError):
        validation.episode(row, row["spec"])


def test_all_equal_visual_observations_have_conditional_limits(batch, tmp_path):
    rows, life, resources = batch
    manifest = collect.inspect(tmp_path)
    verified = validation.verify(rows, life, resources)
    assert verified == manifest["verified"]
    assert verified["reader"] == 384 and verified["effect"] == 192
    assert verified["distinct"] == {"jpeg": 1, "rgb": 1, "grid": 1, "effect_inputs": 1}
    report = metrics.report(rows)
    assert fingerprint(report) == manifest["metrics"]
    assert report["primary"] == {"goal": "B", "groups": 12, "matched": 12}
    assert report["evidence_complete"]
    for target in ("B", "C"):
        summary = report["comparisons"]["targets"][target]
        assert summary["complete_episodes"] == 48
        assert summary["pairs"]["n"] == 72
        for level in contrasts.LEVELS:
            counts = summary["levels"][level]
            assert counts == {
                "all_equal": 12,
                "classes": 12,
                "sequence_max": 12,
                "count_max": 24,
            }
            pairs = summary["pairs"]["levels"][level]
            assert pairs == {
                "same": 72,
                "sequence_conflicts": 72,
                "count_conflicts": 60,
            }
        for word in plan.WORDS:
            assert summary["across_waves"][word]["different_sequences"] == 0
            assert summary["across_waves"][word]["levels"]["rgb"]["same"] == 6
    all_requests = report["overall"]["requests"]
    assert all_requests["accepted_after_ignore"] == 96
    assert all_requests["accepted_without_target_visit"] == 96
    assert all_requests["target_visits"] == 96
    assert all_requests["rules"]["original"] == {
        "tp": 96,
        "fp": 96,
        "tn": 0,
        "fn": 0,
        "missing": 0,
    }
    for key in metrics.RULES[1:]:
        assert all_requests["rules"][key] == {
            "tp": 0,
            "fp": 0,
            "tn": 96,
            "fn": 96,
            "missing": 0,
        }
    assert report["overall"]["sequences"]["original"]["over"] == 72
    assert report["overall"]["verdict_pairs"]["accept"]["accept"] == 96
    assert report["targets"]["C"]["by_initial_state"]["ready"]["n"] == 24
    assert report["targets"]["B"]["by_initial_state"]["other"]["n"] == 0


def test_final_image_cannot_replace_ordered_four(batch):
    rows, _, _ = batch
    altered = rows[0]["requests"][1]["B"]
    altered["rgb"] = "4" * 64
    altered["jpeg"] = "5" * 64
    report = metrics.report(rows)
    assert report["primary"]["matched"] == 11
    level = report["comparisons"]["targets"]["B"]["levels"]
    assert level["final_rgb"]["all_equal"] == 12 and level["rgb"]["all_equal"] == 11
    assert level["full"]["all_equal"] == 11 and level["grid"]["all_equal"] == 12
    assert report["overall"]["middle_equal"]["rgb"] == 95


def test_one_incomplete_path_never_extrapolated(batch):
    rows, _, _ = batch
    rows[0]["requests"][1]["post"]["clicks"].pop()
    report = metrics.report(rows)
    assert report["primary"]["matched"] == 11
    assert not report["evidence_complete"]
    assert report["overall"]["requests"]["unknown_visits"] == 1
    assert report["comparisons"]["targets"]["B"]["complete_episodes"] == 47
    assert report["matched_only"]["B"]["episodes"] == 44
    assert report["comparisons"]["groups"][0]["complete"] == 3


def test_distinct_dispatch_coordinates_split_every_class(batch):
    rows, _, _ = batch
    rows[0]["requests"][0]["point"] = [1, 2]
    rows[0]["requests"][0]["post"]["clicks"][0][:2] = [1, 2]
    rows[0]["requests"][1]["pre"]["clicks"][0][:2] = [1, 2]
    rows[0]["requests"][1]["post"]["clicks"][0][:2] = [1, 2]
    report = metrics.report(rows)
    assert all(
        v["all_equal"] == 11
        for v in report["comparisons"]["targets"]["B"]["levels"].values()
    )
    with pytest.raises(ValueError):
        validation.episode(rows[0], artificial_order()[0])


def test_frozen_feature_rule_and_threshold(tmp_path):
    row, _, _ = one(tmp_path)
    q = row["requests"][0]
    assert metrics.decisions(q, "B") == {k: k == "original" for k in metrics.RULES}
    q["V"]["scores"][14] = 0.5
    q["effect"]["features"][7] = 0.5
    assert metrics.decisions(q, "B") == {
        "original": True,
        "rgb": False,
        "grid": False,
        "pooled": True,
        "features": True,
        "became_active": True,
    }
    q["effect"]["verdict"] = "retry"
    assert not any(metrics.decisions(q, "B").values())


def test_count_match_and_order_error(tmp_path):
    row, _, _ = one(tmp_path)
    record = metrics.detail(row, events.label(row))
    record["requests"][0]["rules"]["original"] = False
    total = metrics.sequences([record], "original")
    assert total["exact"] == 0 and total["wrong_order"] == 1
    assert total["actual_predicted"] == {"10/01": 1}


def test_lost_clock_not_accepted_as_timely(tmp_path):
    row, _, _ = one(tmp_path)
    q = row["requests"][1]
    q["effect"]["verdict"] = "wait"
    t = timing.intervals(q)
    assert t["issue_to_accept"] is t["sent_to_accept"] is t["query_to_accept"] is None
    assert t["query_to_effect_return"] > t["query_to_issue"] > 0
    assert (
        sum(v for k, v in t.items() if k.startswith("part_") and v is not None)
        == t["query_to_end"]
    )
    result = timing.distribution([29_999_999, 30_000_000, 31_000_000, None])
    assert (result["under_30_ms"], result["n"], result["measured"]) == (1, 4, 3)
    assert result["p50"] == 30.0 and result["p95"] == 30.9
    assert timing.distribution([None])["p95"] is None


@pytest.mark.parametrize(
    "raw",
    [
        None,
        ["page", [0, 0]],
        ["open", [-1, 0]],
        ["open", [960, 0]],
        ["open", [0, 576]],
        ["open", [True, 0]],
    ],
)
def test_forbid_wrong_kind_or_out_of_bounds(raw):
    assert vision.allowed(raw) is None


def test_boundary_and_no_fallback():
    assert vision.allowed(["open", [959, 575]]) == [959, 575]
    with pytest.raises(ValueError):
        driver.forbidden()
    scores, cells = [0.0] * 29, [0] * 29
    assert validation.locate(scores, cells, "B") is None
    scores[12] = 0.5
    assert validation.locate(scores, cells, "B") == ["page", [16, 16]]
    scores[1] = 0.5
    cells[1] = 539
    assert validation.locate(scores, cells, "B") == ["open", [944, 560]]


def test_journal_cannot_drop_first_event_or_reorder(batch, tmp_path):
    rows, _, _ = batch
    journal.verify(tmp_path, rows)
    file = tmp_path / "journal.jsonl"
    data = file.read_bytes().splitlines(keepends=True)
    for edited in (data[1:], [data[1], data[0], *data[2:]], [*data, data[-1]]):
        file.write_bytes(b"".join(edited))
        with pytest.raises(ValueError):
            journal.verify(tmp_path, rows)


def test_store_no_overwrite_and_recheck(tmp_path):
    store = journal.Store(tmp_path, BytesIO())
    key = store.keep("rgb", b"pixels")
    assert key == sha256(b"pixels").hexdigest()
    assert store.keep("rgb", b"pixels") == key
    file = journal.path(tmp_path, "rgb", key)
    file.write_bytes(b"changed")
    with pytest.raises(ValueError):
        store.keep("rgb", b"pixels")
    with pytest.raises(ValueError):
        local.read(tmp_path, "rgb", key)
    with pytest.raises(ValueError):
        journal.path(tmp_path, "rgb", "../other")
    with pytest.raises(FileExistsError):
        journal.Store(tmp_path, BytesIO())


def test_reject_repeated_pixels_with_inconsistent_deterministic_output(tmp_path):
    row, _, _ = one(tmp_path)
    a, b = row["requests"]
    assert a["B"]["rgb"] == b["V"]["rgb"]
    b["V"]["grid"] = "4" * 64
    with pytest.raises(ValueError):
        validation.consistency([row])
    b["V"]["grid"] = a["B"]["grid"]
    b["effect"]["logits"][0] = -0.0
    with pytest.raises(ValueError):
        validation.consistency([row])


def test_synthetic_fp64_grid_and_threshold():
    f = {"scores": [P / 10] * 29, "cells": [0] * 29, "prediction": None}
    grid = b"\0" * 64800
    assert local.pool(grid, f, "B") < 1e-6
    f["cells"][3] = 14
    with pytest.raises(ValueError):
        local.pool(grid, f, "B")
    with pytest.raises(ValueError):
        local.pool(grid[:-1], f, "B")
    with pytest.raises(ValueError):
        local.compare_scores([0.49999999], [0.5])


def test_admission_requires_simultaneous_cpu_and_board():
    flags, checks = cold_readings()
    assert admission.eligible(flags, checks)
    assert not admission.eligible(flags, checks[:-1])
    checks[-15]["cpu"][1] = 64
    assert not admission.eligible(flags, checks)
    checks[-15]["cpu"][1] = 65
    flags[-2][1] = False
    assert admission.tail(flags, 31) == 30
    assert not admission.eligible(flags, checks)


def test_admission_discard_gap_endpoint():
    flags = [[s * S, True, True, True] for s in (0, 3, 7, 8, 9)]
    assert admission.tail(flags, 2) == 0
    assert admission.tail(flags, 3) is None
    assert admission.tail(flags, 5) == 3
    assert admission.project([0, 15.0, 0.0, 20480.0, 84.0, 1.0]) == [
        0,
        True,
        True,
        True,
    ]
    assert admission.project([1, 16.0, 0.0, 12288.0, 85.0, 1.0]) == [
        1,
        False,
        False,
        False,
    ]


@pytest.mark.parametrize(
    "path,value",
    [
        (("samples", 2, 0), 0),
        (("samples", 3, 1), 1),
        (("samples", 30, 2), False),
        (("samples", 30, 3), False),
        (("checks", 4, "cursor"), 4),
        (("checks", 17, "cpu", 0), 1_250_000_001),
        (("checks", 19, "cpu", 0), 899_999_999),
        (("checks", 25, "cpu", 1), 64),
        (("checks", 32, "phase"), "episode"),
        (("checks", 33, "index"), True),
        (("checks", 34, "cpu"), [1, 1, 1]),
        (("checks", -1, "at"), 34 * S + 1),
    ],
)
def test_invalid_admission_ledger(path, value, monkeypatch):
    monkeypatch.setattr(plan, "order", artificial_order)
    monitor = SyntheticMonitor()
    for phase, index in admission.expected_phases():
        monitor.check(phase, index)
    assert admission.verify(monitor.flags, monitor.checks) == 31
    ledger = {"samples": monitor.flags, "checks": monitor.checks}
    replace(ledger, path, value)
    with pytest.raises(ValueError):
        admission.verify(monitor.flags, monitor.checks)


def test_cannot_select_later_success(monkeypatch):
    monkeypatch.setattr(plan, "order", artificial_order)
    monitor = SyntheticMonitor()
    extra = {**monitor.checks[-1], "index": 32, "at": 32 * S}
    monitor.t += S
    monitor.checks.append(extra)
    for phase, index in admission.expected_phases():
        monitor.check(phase, index)
    with pytest.raises(ValueError):
        admission.verify(monitor.flags, monitor.checks)


def test_lifecycle_binds_both_waves(batch):
    rows, life, evidence = batch
    validation.timeline(rows, life, evidence)
    replaced = deepcopy(life)
    replaced[5][3] = "unverified browser"
    with pytest.raises(ValueError):
        validation.timeline(rows, replaced, evidence)
    life[3][2] = life[4][2] + 1
    with pytest.raises(ValueError):
        validation.timeline(rows, life, evidence)
    rows[0], rows[1] = rows[1], rows[0]
    with pytest.raises(ValueError):
        validation.verify(rows, life, evidence)


def test_exclusive_name_and_guard_checks(tmp_path, monkeypatch):
    for name in ("FOLDER", "PRIVATE"):
        monkeypatch.setattr(collect, name, tmp_path / name)
    collect.unused()
    collect.PRIVATE.mkdir()
    with pytest.raises(ValueError):
        collect.unused()
    with pytest.raises(ValueError):
        collect.arguments("../x")
    now = datetime(2026, 1, 1, tzinfo=UTC)
    guard = {
        "stage": "formal",
        "issue": "0123456789",
        "revision": "r",
        "start": now.isoformat(),
        "cutoff": (now + timedelta(seconds=420)).isoformat(),
        "args": ["example"],
    }
    collect.check_guard(guard, "formal", "r", ["example"], now, 420)
    for field, value in (
        ("stage", "preflight"),
        ("revision", "s"),
        ("issue", ""),
        ("args", []),
        ("start", now.replace(tzinfo=None).isoformat()),
        ("cutoff", (now + timedelta(seconds=419)).isoformat()),
    ):
        with pytest.raises(ValueError):
            collect.check_guard(
                {**guard, field: value}, "formal", "r", ["example"], now, 420
            )


def test_preserve_dispatch_failure_and_stop(tmp_path):
    class Failure(MockDesk):
        async def dispatch(self, action, point, valid, preview):
            assert action == "open" and point == POINTS["B"]
            raise ArithmeticError("sentinel")

    stream = BytesIO()
    observer = Synthetic(Clock(), journal.Store(tmp_path, stream))
    with pytest.raises(ArithmeticError, match="sentinel"):
        asyncio.run(
            driver.episode(Failure(MockPage()), None, observer, artificial_order()[0])
        )
    records = [journal.strict_json(s) for s in stream.getvalue().splitlines()]
    assert records[-1][:2] == ["dispatch_failed", [1, 1]]
    assert records[-1][2] < records[-1][3]
    assert len([row for row in records if row[0] == "choice"]) == 1
    assert observer.calls == []


class FakeCapture:
    def __init__(self):
        self.calls = 0

    async def send(self, method, options):
        assert method == "Page.captureScreenshot"
        assert options == {"format": "jpeg", "quality": 92, "optimizeForSpeed": True}
        self.calls += 1
        return {"data": b64encode(b"fake frame").decode("ascii")}


def test_equal_pixels_do_not_skip_calls(tmp_path, monkeypatch):
    invocations = []

    def process(_reader, pixels, goal, now):
        assert _reader is None and goal == "B" and pixels.tobytes() == b"\x05"
        invocations.append(goal)
        return (
            len(invocations),
            b"fake grid",
            {"prediction": ["open", [48, 80]]},
            [now() for _ in range(5)],
        )

    monkeypatch.setattr(vision, "process", process)
    monkeypatch.setattr(vision, "decode", lambda _: np.array([5], dtype=np.uint8))
    monkeypatch.setattr(
        vision, "compare", lambda _judge, x, y, goal: {"values": [x, y, goal]}
    )
    observer = vision.Observer(
        None, None, journal.Store(tmp_path, BytesIO()), Clock().now
    )
    cdp = FakeCapture()
    frames = []
    for i in (1, 2):
        key = [1, i]
        b, left = asyncio.run(observer.acquire(cdp, key, "B", "B"))
        v, right = asyncio.run(observer.acquire(cdp, key, "V", "B"))
        frames.extend((b, v))
        call = observer.judge_open(key, left, right, "B")
        assert call["seq"] == [left, right] == [b["seq"], v["seq"]]
        assert call["values"] == [left, right, "B"]
    assert cdp.calls == len(invocations) == 4
    assert [f["seq"] for f in frames] == [1, 2, 3, 4]
    assert len({f["rgb"] for f in frames}) == 1
    assert len(observer.store.seen) == 3


def test_preserve_partial_capture_and_effect_failure(tmp_path, monkeypatch):
    def fail(*args):
        raise ArithmeticError("injected")

    monkeypatch.setattr(vision, "decode", lambda _: np.array([1, 2], dtype=np.uint8))
    monkeypatch.setattr(vision, "process", fail)
    monkeypatch.setattr(vision, "compare", fail)
    observer = vision.Observer(
        None, None, journal.Store(tmp_path, BytesIO()), Clock().now
    )
    with pytest.raises(ArithmeticError, match="injected"):
        asyncio.run(observer.acquire(FakeCapture(), [1, 1], "B", "B"))
    assert {name for name, _ in observer.store.seen} == {"rgb", "jpeg"}
    with pytest.raises(ArithmeticError, match="injected"):
        observer.judge_open([1, 1], None, None, "B")
    records = [
        journal.strict_json(s) for s in observer.store.stream.getvalue().splitlines()
    ]
    assert [r[0] for r in records] == ["frame_failed", "effect_failed"]


def test_local_decode_requires_identical_bytes(tmp_path, monkeypatch):
    store = journal.Store(tmp_path, BytesIO())
    fake = np.zeros((576, 960, 3), dtype=np.uint8)
    monkeypatch.setattr(local, "decode", lambda _: fake)
    f = {
        "rgb": store.keep("rgb", fake.tobytes()),
        "jpeg": store.keep("jpeg", b"\xff\xd8sentinel\xff\xd9"),
    }
    assert local.pixels(tmp_path, f) is fake
    fake[0, 1, 2] = 1
    with pytest.raises(ValueError):
        local.pixels(tmp_path, f)


@pytest.mark.parametrize("source", [b'{"a":1,"a":2}', b'{"a":NaN}', b'{"b":Infinity}'])
def test_ambiguous_partial_record(source):
    with pytest.raises(ValueError):
        journal.strict_json(source)


def test_mixed_missing_and_unknown_kept_out_of_equivalence_classes(tmp_path):
    row, _, _ = one(tmp_path, "AI", omit=(1,))
    observed = events.label(row)
    item = contrasts.entry(row, observed)
    assert item["inputs"] is None
    assert contrasts.partition([item], "rgb") == {
        "classes": [],
        "sequence_max": 0,
        "count_max": 0,
        "all_equal": False,
    }
    observed[1]["target_visit"] = None
    other = contrasts.entry(row, observed)
    pair = contrasts.pair(item, other)
    assert pair["same_sequence"] is pair["same_count"] is None
    counts = contrasts.pair_counts([pair])
    assert counts["unknown_visit"] == counts["missing_inputs"] == 1
    assert counts["complete"] == 0
