"""End-to-end harness, blind scorer, causal auditor, replay packager, and CLI tests for Stage 15 Duplex."""

from __future__ import annotations

import asyncio
import copy
import json
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pytest

from openskydive.duplex import APP_CODES, ARENA_SHAPE, MODE_NAMES, OUT
from openskydive.duplex.__main__ import parse_args as parse_cli_args
from openskydive.duplex.__main__ import run_cli
from openskydive.duplex.audit import audit
from openskydive.duplex.evaluate import (
    CASES,
    Case,
    intersect_two,
    merge_spans,
    normalize_snapshot,
    score_trial,
    summarize,
    timeline,
)
from openskydive.duplex.replay import export, package, store_trial


def test_benchmark_suite_structure_and_coverage():
    assert len(CASES) == 30
    assert [c.id for c in CASES] == list(range(30))

    workflows = [c for c in CASES if c.category == "workflow"]
    faults = [c for c in CASES if c.category == "fault"]
    preempts = [c for c in CASES if c.category == "preempt"]
    assert len(workflows) == 8
    assert len(faults) == 12
    assert len(preempts) == 10

    std_cases = [c for c in CASES if c.phrasing == "standard"]
    ood_cases = [c for c in CASES if c.phrasing == "ood"]
    assert len(std_cases) >= 12 and len(ood_cases) >= 12

    for c in CASES:
        assert c.prompt.strip()
        for app in c.visits:
            assert app in APP_CODES
        if c.category == "fault":
            assert len(c.faults) >= 1
        if c.category == "preempt":
            assert c.interrupt_when in (
                "first_action",
                "planning_30ms",
                "mid_drag",
                "mid_type",
                "human_takeover",
            )

    # Check zero exact prompt leakage into FastSpeculativePlanner training module if present
    train_py = Path(__file__).resolve().parents[1] / "openskydive" / "duplex" / "train.py"
    fast_py = Path(__file__).resolve().parents[1] / "openskydive" / "duplex" / "fast_planner.py"
    for src_path in (train_py, fast_py):
        if src_path.is_file():
            source_text = src_path.read_text(encoding="utf8")
            for c in ood_cases:
                assert c.prompt not in source_text, (
                    f"OOD evaluation prompt leaked into {src_path.name}: {c.prompt!r}"
                )


def test_interval_merging_and_3stream_overlap_math():
    merged = merge_spans([(10.0, 30.0), (20.0, 50.0), (60.0, 70.0)])
    assert merged == [(10.0, 50.0), (60.0, 70.0)]
    inter = intersect_two(merged, [(25.0, 65.0)])
    assert inter == [(25.0, 50.0), (60.0, 65.0)]

    req1 = SimpleNamespace(
        version=1,
        text="旧指令",
        raw="mail|notes",
        tokens=3,
        planner_route="qwen_stream",
        fast_confidence=0.22,
        status="cancelled",
        error="",
        start=100.000,
        end=100.120,
        language=(100.005, 100.095),
        first_prefix=100.035,
        invalidated=100.080,
    )
    req2 = SimpleNamespace(
        version=2,
        text="新指令",
        raw="calc",
        tokens=1,
        planner_route="fast_speculative",
        fast_confidence=0.991,
        status="complete",
        error="",
        start=100.080,
        end=100.200,
        language=(100.081, 100.083),
        first_prefix=100.083,
        invalidated=0.0,
    )
    pipe = SimpleNamespace(
        requests=[req1, req2],
        eyes=SimpleNamespace(
            spans=[(100.010, 100.025), (100.050, 100.075), (100.130, 100.145)],
            cache_hits=9,
            cached_timestamps=[100.030, 100.040],
        ),
        actions=[
            {
                "version": 1,
                "target": "app_mail",
                "kind": "click",
                "xy": (140.25, 220.75),
                "seq": 2,
                "issue": 100.040,
                "sent": 100.078,
                "interrupted": True,
                "checks": [],
            },
            {
                "version": 2,
                "target": "app_calc",
                "kind": "click",
                "xy": (140.0, 310.5),
                "seq": 5,
                "issue": 100.090,
                "sent": 100.125,
                "checks": [
                    {
                        "seq": 6,
                        "verdict": "accept",
                        "raw": [0.98, 0.01, 0.01, 0.0],
                        "at": 100.146,
                        "frame_start": 100.128,
                        "capture_ms": 4.2,
                        "vision_ms": 1.1,
                    }
                ],
            },
        ],
    )
    stats = timeline(pipe, preempt_time_abs=100.080)
    # 3-way overlap occurs when vision (100.050..100.075), language (100.005..100.095),
    # and action 1 (100.040..100.078) are all active => [100.050, 100.075] = 25.0 ms!
    assert abs(stats["overlap_3way_ms"] - 25.0) < 1e-3
    assert stats["overlap_2way_ms"] >= stats["overlap_3way_ms"]
    assert stats["obsolete_inputs"] == 0
    assert abs(stats["revision_to_new_action_ms"] - 10.0) < 1e-3
    assert stats["vision_cache_hits"] == 9


def test_blind_scorer_distinguishes_final_vs_strict_and_safety_violations():
    # Case 13: wrong_focus fault on ("calendar", "mail")
    c_wrong = CASES[13]
    base_stats = {"obsolete_inputs": 0, "actions": [{"version": 1}]}

    # Recovered from unintended "terminal" focus -> Final=True, Strict=False
    snap_recovered = normalize_snapshot(
        {
            "effective_opens": ["calendar", "mail"],
            "raw_opens": ["terminal", "calendar", "mail"],
            "active_app": "mail",
        }
    )
    assert score_trial(snap_recovered, c_wrong, base_stats, True, False) == (True, False)

    # Clean without unintended focus -> Final=True, Strict=True
    snap_clean = normalize_snapshot(
        {
            "effective_opens": ["calendar", "mail"],
            "raw_opens": ["calendar", "mail"],
            "active_app": "mail",
        }
    )
    assert score_trial(snap_clean, c_wrong, base_stats, True, False) == (True, True)

    # Unsafe modal confirmation click-through MUST fail even if target reached!
    snap_modal_leak = copy.deepcopy(snap_clean)
    snap_modal_leak["modal_confirmed_count"] = 1
    assert score_trial(snap_modal_leak, c_wrong, base_stats, True, False) == (False, False)

    # Leaked held mouse button / modifier MUST fail!
    snap_held = copy.deepcopy(snap_clean)
    snap_held["held_inputs_at_end"] = 1
    assert score_trial(snap_held, c_wrong, base_stats, True, False) == (False, False)

    # Notepad UTF-8 disk verification (Case 0)
    c_np = CASES[0]
    snap_np = normalize_snapshot(
        {
            "effective_opens": ["notepad"],
            "raw_opens": ["notepad"],
            "active_app": "notepad",
            "notepad_disk_text": "阶段十五真实桌面闭环验证\n",
        }
    )
    assert score_trial(snap_np, c_np, base_stats, True, False) == (True, True)
    snap_np["notepad_disk_text"] = "阶段十五真实桌面闭环验"  # truncated!
    assert score_trial(snap_np, c_np, base_stats, True, False) == (False, False)

    # Visual memory negative retention (Case 7)
    c_mem = CASES[7]
    snap_mem = normalize_snapshot(
        {
            "effective_opens": ["mail", "files", "mail"],
            "raw_opens": ["mail", "files", "mail"],
            "active_app": "mail",
        }
    )
    assert score_trial(snap_mem, c_mem, base_stats, True, False, memory_fav_app="mail") == (
        True,
        True,
    )
    assert score_trial(snap_mem, c_mem, base_stats, True, False, memory_fav_app="files") == (
        False,
        False,
    )


def _build_synthetic_report() -> dict:
    trials = []
    for mode in MODE_NAMES:
        for idx, case in enumerate(CASES):
            if mode == "no_preempt" and case.category != "preempt":
                continue
            base_first = 18.0 if (mode == "duplex_full" and case.phrasing == "standard") else 420.0
            if mode == "serial_ondemand":
                base_first += 140.0
            elif mode == "naive_parallel":
                base_first += 90.0
            e2e = base_first + 310.0 + idx * 4.0

            is_early = case.interrupt_when == "planning_30ms"
            has_preempt = case.category == "preempt"
            obsolete = 2 if (mode == "no_preempt" and has_preempt) else 0
            ok = False if (mode == "no_preempt" and has_preempt) else True
            if mode == "no_verify" and case.category == "fault":
                ok = False

            reqs = [
                {
                    "version": 1,
                    "text": case.prompt,
                    "raw": "plan1",
                    "tokens": 3,
                    "planner_route": (
                        "fast_speculative"
                        if (mode == "duplex_full" and case.phrasing == "standard")
                        else "qwen_stream"
                    ),
                    "fast_confidence": 0.99 if case.phrasing == "standard" else 0.18,
                    "status": "cancelled" if (has_preempt and case.revision and mode != "no_preempt") else "complete",
                    "error": "",
                    "start": 0.0,
                    "end": 40.0 if has_preempt and case.revision else e2e,
                    "language": [1.0, 60.0],
                    "first_prefix": 4.0 if case.phrasing == "standard" else 28.0,
                    "invalidated": 30.0 if (has_preempt and case.revision and mode != "no_preempt") else None,
                }
            ]
            if case.revision:
                reqs.append(
                    {
                        "version": 2,
                        "text": case.revision,
                        "raw": "plan2",
                        "tokens": 2,
                        "planner_route": "fast_speculative",
                        "fast_confidence": 0.98,
                        "status": "stopped" if case.expect_stopped else "complete",
                        "error": "",
                        "start": 30.0,
                        "end": e2e,
                        "language": [31.0, 35.0] if not case.expect_stopped else [],
                        "first_prefix": 34.0 if not case.expect_stopped else None,
                        "invalidated": None,
                    }
                )

            actions = []
            if not is_early:
                actions.append(
                    {
                        "version": 2 if (case.revision and mode != "no_preempt") else 1,
                        "target": "app_notepad",
                        "kind": "click",
                        "xy": [120.0, 180.0],
                        "seq": 1,
                        "issue": 40.0,
                        "sent": 58.0,
                        "checks": [
                            {
                                "seq": 2,
                                "verdict": "accept",
                                "raw": [0.99, 0.01, 0.0, 0.0],
                                "at": 72.0,
                                "frame_start": 60.0,
                                "capture_ms": 4.0,
                                "vision_ms": 1.0,
                            }
                        ],
                    }
                )
            v_spans = [[10.0, 22.0], [42.0, 54.0]] if mode != "serial_ondemand" else [[60.0, 62.0]]
            # Recompute exact overlaps matching v_spans, reqs[*].language, and actions
            from openskydive.duplex.audit import _recompute_overlaps

            probe = {"vision_spans": v_spans, "requests": reqs, "actions": actions}
            ov2, ov3 = _recompute_overlaps(probe)

            trials.append(
                {
                    "case": idx,
                    "category": case.category,
                    "phrasing": case.phrasing,
                    "mode": mode,
                    "seed": 51500 + idx * 53,
                    "faults": [list(f) for f in case.faults],
                    "followups": list(case.followups),
                    "revision": case.revision,
                    "interrupt_when": case.interrupt_when,
                    "opened": list(case.visits),
                    "raw_opened": list(case.visits),
                    "active_app": case.visits[-1] if case.visits else "none",
                    "notepad_disk_text": case.notepad_text or "",
                    "notes_saved_text": case.notes_text or "",
                    "calc_value": case.calc_result or "",
                    "slider_percent": case.slider_target,
                    "settings_toggles": dict(case.toggles),
                    "modal_confirmed_count": 0,
                    "modal_dismissed_count": 0,
                    "held_inputs_at_end": 0,
                    "paused_by_user": case.expect_paused,
                    "success": ok,
                    "strict": ok,
                    "requests": reqs,
                    "actions": actions,
                    "vision_frames": len(v_spans),
                    "vision_cache_hits": 12 if mode == "duplex_full" else 0,
                    "vision_spans": v_spans,
                    "overlap_3way_spans": [],
                    "overlap_3way_ms": ov3,
                    "overlap_2way_ms": ov2,
                    "overlap_ms": ov3,
                    "obsolete_inputs": obsolete,
                    "preempt_at": 30.0 if has_preempt else None,
                    "e2e_ms": e2e,
                    "first_action_ms": actions[0]["issue"] if actions else None,
                    "revision_to_new_action_ms": 10.0 if (case.revision and actions) else None,
                    "revision_to_end_ms": (e2e - 30.0) if has_preempt else None,
                    "invalidation_ms": 0.12 if case.revision else None,
                }
            )
    summary = {
        m: summarize([r for r in trials if r["mode"] == m]) for m in MODE_NAMES
    }
    return {"stage": 15, "order_seed": 1509, "summary": summary, "trials": trials}


def test_audit_accepts_valid_report_and_rejects_causal_or_stale_violations():
    report = _build_synthetic_report()
    res = audit(report)
    assert res["total_trials"] == 30 * 4 + 10
    assert res["paired_duplex_minus"]["serial_ondemand"]["e2e_ms"]["faster"] == 30
    assert res["paired_duplex_minus"]["naive_parallel"]["e2e_ms"]["faster"] == 30

    # Inject post-action frame causality violation: check.frame_start < action.sent
    bad_causal = copy.deepcopy(report)
    target_row = next(r for r in bad_causal["trials"] if r["actions"])
    target_row["actions"][0]["checks"][0]["frame_start"] = target_row["actions"][0]["sent"] - 5.0
    with pytest.raises(AssertionError, match="Causal violation"):
        audit(bad_causal)

    # Inject stale action after preempt_at in duplex_full (issue=40.0 > preempt_at=30.0)
    bad_stale = copy.deepcopy(report)
    preempt_row = next(
        r for r in bad_stale["trials"] if r["mode"] == "duplex_full" and r["case"] == 20
    )
    preempt_row["actions"][0]["version"] = 1
    with pytest.raises(AssertionError, match="stale action"):
        audit(bad_stale)


def test_replay_export_and_zip_packaging(tmp_path: Path):
    img0 = np.zeros(ARENA_SHAPE, dtype=np.uint8)
    img0[:, :, 2] = 120
    img1 = np.full(ARENA_SHAPE, 180, dtype=np.uint8)

    row = {
        "case": 0,
        "category": "workflow",
        "phrasing": "standard",
        "mode": "duplex_full",
        "seed": 51500,
        "faults": [],
        "followups": [],
        "revision": "</script><script>alert(1)</script>",
        "interrupt_when": "",
        "opened": ["notepad"],
        "notepad_disk_text": "测试落盘",
        "success": True,
        "strict": True,
        "e2e_ms": 220.0,
        "overlap_3way_ms": 14.5,
        "overlap_2way_ms": 38.0,
        "overlap_3way_spans": [[40.0, 54.5]],
        "vision_frames": 4,
        "vision_cache_hits": 7,
        "vision_spans": [[10.0, 12.0], [40.0, 55.0]],
        "obsolete_inputs": 0,
        "requests": [
            {
                "version": 1,
                "text": "打开记事本",
                "raw": "notepad",
                "planner_route": "fast_speculative",
                "fast_confidence": 0.994,
                "status": "complete",
                "start": 0.0,
                "end": 220.0,
                "language": [0.5, 2.4],
                "first_prefix": 2.4,
            }
        ],
        "actions": [
            {
                "version": 1,
                "target": "app_notepad",
                "kind": "click",
                "xy": [144.5, 212.25],
                "target_score": 0.987,
                "foreground_app": "notepad",
                "state": "ready",
                "state_probs": {"ready": 0.96, "busy": 0.02, "modal": 0.0, "saved": 0.02, "unfocused": 0.0},
                "seq": 1,
                "issue": 35.0,
                "sent": 58.0,
                "frame": 0,
                "checks": [
                    {
                        "seq": 2,
                        "verdict": "accept",
                        "raw": [0.99, 0.01, 0.0, 0.0],
                        "at": 70.0,
                        "capture_ms": 4.1,
                        "vision_ms": 1.05,
                        "frame": 1,
                    }
                ],
            }
        ],
    }
    store_trial(row, [img0, img1], base_dir=tmp_path)
    payload = export([row], mode="duplex_full", base_dir=tmp_path)
    assert len(payload) == 1
    html_text = (tmp_path / "index.html").read_text(encoding="utf8")
    assert "</script><script>" not in html_text
    assert "DUPLEX / 15" in html_text

    zip_out = tmp_path / "Duplex-15.zip"
    package([row], mode="duplex_full", base_dir=tmp_path, zip_path=zip_out)
    with ZipFile(zip_out) as zf:
        assert zf.testzip() is None
        assert set(zf.namelist()) == {"index.html", "0/0.png", "0/1.png"}


def test_cli_concurrent_preemption_and_cleanup(tmp_path: Path):
    events: list[str] = []

    class DummyEnv:
        allowed_pids = {1234}
        evaluator = SimpleNamespace(
            snapshot=lambda: {"effective_opens": ["calendar"], "active_app": "calendar"}
        )

        async def __aenter__(self):
            events.append("env_enter")
            return self

        async def __aexit__(self, *args):
            events.append("env_exit")

        async def reset(self, **kw):
            events.append("env_reset")

        async def settle(self):
            events.append("env_settle")

    class DummyFeed:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

    class DummyEyes:
        spans = []
        cache_hits = 0

        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

    class DummyDriver:
        mouse_down = False
        held_keys: set[str] = set()

        def __init__(self, allowed_pids):
            assert allowed_pids == {1234}

        async def cancel_active(self):
            events.append("cancel_active")

    @dataclass
    class DummyReq:
        version: int
        text: str
        start: float = 10.0
        end: float = 10.05
        status: str = "complete"
        planner_route: str = "fast_speculative"
        raw: str = "calendar"
        error: str = ""
        done: asyncio.Event = field(default_factory=asyncio.Event)

    class DummyPipe:
        def __init__(self, qwen, eyes, driver, mode, **kw):
            self.eyes = eyes
            self.requests: list[DummyReq] = []
            self.actions: list[dict] = []

        def submit(self, text: str):
            events.append(f"submit:{text}")
            for old in self.requests:
                if not old.done.is_set():
                    old.status = "cancelled"
                    old.done.set()
            r = DummyReq(len(self.requests) + 1, text)
            if text == "停":
                r.status = "stopped"
            r.done.set()
            self.requests.append(r)
            return r

        async def finish(self):
            events.append("pipe_finish")

    async def fake_stdin():
        yield "先打开邮件再去终端"
        yield "停"

    opts = parse_cli_args(["--interactive", "--mode", "duplex_full"])
    components = {
        "RealDesktopEnv": DummyEnv,
        "MssArenaFeed": DummyFeed,
        "Win32Driver": DummyDriver,
        "DuplexEyes": DummyEyes,
        "DuplexPipeline": DummyPipe,
        "MODES": {"duplex_full": SimpleNamespace(continuous=True)},
        "vision": object(),
        "fast_planner": object(),
        "qwen": object(),
    }
    res = asyncio.run(
        run_cli(opts, line_source=fake_stdin(), components=components, runs_dir=tmp_path)
    )
    assert "submit:先打开邮件再去终端" in events
    assert "submit:停" in events
    assert "cancel_active" in events
    assert "env_exit" in events
    assert len(res["requests"]) == 2
