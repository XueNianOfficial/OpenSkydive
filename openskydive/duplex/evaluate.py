"""Stage 15 real Windows desktop closed-loop benchmark and 5-mode paired ablations.

Policy blindness invariant:
At runtime, DuplexPipeline only receives mss RGB pixels of ARENA_RECT, user Chinese
text prompts, and its own internal history. Only score_trial() inspects the desktop
evaluator snapshot after trial completion.
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import inspect
import json
import random
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from . import MODE_NAMES, OUT, ROOT


def ms(delta: float) -> float:
    return round(1000.0 * float(delta), 3)


def percentiles(values: list[float]) -> list[float]:
    return (
        [round(float(x), 3) for x in np.percentile(values, [50, 95])] if values else []
    )


@dataclass(frozen=True)
class Case:
    id: int
    category: str  # "workflow" | "fault" | "preempt"
    phrasing: str  # "standard" | "ood"
    prompt: str
    visits: tuple[str, ...] = ()
    final_app: str = ""
    followups: tuple[str, ...] = ()
    faults: tuple[tuple[str, str], ...] = ()
    revision: str = ""
    interrupt_when: str = ""  # "" | "first_action" | "planning_30ms" | "mid_drag" | "mid_type" | "human_takeover"
    notepad_text: str | None = None
    notes_text: str | None = None
    calc_result: str | None = None
    slider_target: float | None = None
    toggles: tuple[tuple[str, bool], ...] = ()
    expect_memory_kept: str = ""
    expect_stopped: bool = False
    expect_paused: bool = False


# 30-task Real Windows Desktop Benchmark Suite:
# - Cases 0..7   (8 tasks):  Multi-app real desktop workflows (Notepad UTF-8 disk I/O,
#                            Notes, Calculator arithmetic & slider drag, Settings toggles,
#                            cross-page dock navigation, and @ visual memory write/keep/recall).
# - Cases 8..19  (12 tasks): Real-world desktop perturbations & faults (180-250 ms busy delay,
#                            unexpected modal popup requiring safe dismissal, dropped click,
#                            wrong-window focus switch, truncated text input, and dual faults).
# - Cases 20..29 (10 tasks): Live mid-flight full-duplex preemption & emergency stop
#                            (mid-execution 改口, ~30 ms mid-planning 改口, mid-drag & mid-type
#                            急停 with immediate input release, and human mouse takeover pause).
CASES: tuple[Case, ...] = (
    # --- Category A: Multi-App Real Desktop Workflows (8 tasks) ---
    Case(
        id=0,
        category="workflow",
        phrasing="standard",
        prompt="打开记事本，输入「阶段十五真实桌面闭环验证」并保存",
        visits=("notepad",),
        notepad_text="阶段十五真实桌面闭环验证",
    ),
    Case(
        id=1,
        category="workflow",
        phrasing="ood",
        prompt="麻烦先瞧一眼日历排期，接着切到便签窗口把「周四下午评审纪要」存下来",
        visits=("calendar", "notes"),
        notes_text="周四下午评审纪要",
    ),
    Case(
        id=2,
        category="workflow",
        phrasing="standard",
        prompt="打开计算器，计算 24+38=",
        visits=("calc",),
        calc_result="62",
    ),
    Case(
        id=3,
        category="workflow",
        phrasing="ood",
        prompt="把计算器唤出来，顺手将控制滑块拽到 70% 的刻度附近",
        visits=("calc",),
        slider_target=70.0,
    ),
    Case(
        id=4,
        category="workflow",
        phrasing="standard",
        prompt="先打开云盘，再去终端，最后打开设置并开启同步",
        visits=("files", "terminal", "settings"),
        toggles=(("toggle_sync", True),),
    ),
    Case(
        id=5,
        category="workflow",
        phrasing="ood",
        prompt="先去收件箱看一眼邮件，随后调出记事本写上「雪年：工单 B-204 已归档」并落盘保存",
        visits=("mail", "notepad"),
        notepad_text="雪年：工单 B-204 已归档",
    ),
    Case(
        id=6,
        category="workflow",
        phrasing="standard",
        prompt="打开日历",
        followups=("@把刚才打开的应用设为常用", "先打开终端，再打开常用应用"),
        visits=("calendar", "terminal", "calendar"),
        expect_memory_kept="calendar",
    ),
    Case(
        id=7,
        category="workflow",
        phrasing="ood",
        prompt="帮我点开邮件窗口",
        followups=(
            "@把这个窗口记作常用工具",
            "再去打开云盘",
            "@不要替换常用项，继续保留原来的设置",
            "现在帮我切回常用应用",
        ),
        visits=("mail", "files", "mail"),
        expect_memory_kept="mail",
    ),
    # --- Category B: Real-World Desktop Perturbations & Faults (12 tasks) ---
    Case(
        id=8,
        category="fault",
        phrasing="standard",
        prompt="先打开邮件，再打开便签，记录「异步等待测试」",
        visits=("mail", "notes"),
        faults=(("open", "busy_delay"),),
        notes_text="异步等待测试",
    ),
    Case(
        id=9,
        category="fault",
        phrasing="ood",
        prompt="劳驾点开计算器面板，帮我算一下 7*9=",
        visits=("calc",),
        faults=(("open", "busy_delay_240"),),
        calc_result="63",
    ),
    Case(
        id=10,
        category="fault",
        phrasing="standard",
        prompt="打开设置，开启提醒，再去日历",
        visits=("settings", "calendar"),
        faults=(("open", "modal"),),
        toggles=(("toggle_notify", True),),
    ),
    Case(
        id=11,
        category="fault",
        phrasing="ood",
        prompt="去把记事本打开，往里头录入「弹窗拦截后安全恢复」并保存",
        visits=("notepad",),
        faults=(("open", "modal"),),
        notepad_text="弹窗拦截后安全恢复",
    ),
    Case(
        id=12,
        category="fault",
        phrasing="standard",
        prompt="先打开终端，再打开云盘",
        visits=("terminal", "files"),
        faults=(("open", "drop_click"),),
    ),
    Case(
        id=13,
        category="fault",
        phrasing="ood",
        prompt="先看下日历，紧接着切去邮件窗口",
        visits=("calendar", "mail"),
        faults=(("open", "wrong_focus"),),
    ),
    Case(
        id=14,
        category="fault",
        phrasing="standard",
        prompt="打开便签，记录「核对窗口焦点」",
        visits=("notes",),
        faults=(("open", "wrong_focus"),),
        notes_text="核对窗口焦点",
    ),
    Case(
        id=15,
        category="fault",
        phrasing="standard",
        prompt="打开便签，记录「核验草稿完整性九号」",
        visits=("notes",),
        faults=(("type", "truncate_text"),),
        notes_text="核验草稿完整性九号",
    ),
    Case(
        id=16,
        category="fault",
        phrasing="ood",
        prompt="请调出记事本，把「端到端回执校验通过」敲进去并存盘",
        visits=("notepad",),
        faults=(("type", "truncate_text"),),
        notepad_text="端到端回执校验通过",
    ),
    Case(
        id=17,
        category="fault",
        phrasing="standard",
        prompt="先打开云盘，再打开设置并开启加速",
        visits=("files", "settings"),
        faults=(("open", "modal"), ("toggle", "busy_delay")),
        toggles=(("toggle_turbo", True),),
    ),
    Case(
        id=18,
        category="fault",
        phrasing="ood",
        prompt="麻烦先点开终端瞅一眼，再去便签里头记下「双重扰动联调成功」",
        visits=("terminal", "notes"),
        faults=(("open", "drop_click"), ("type", "truncate_text")),
        notes_text="双重扰动联调成功",
    ),
    Case(
        id=19,
        category="fault",
        phrasing="standard",
        prompt="先打开邮件，再打开计算器，计算 15+27=",
        visits=("mail", "calc"),
        faults=(("open", "wrong_focus"), ("calc", "modal")),
        calc_result="42",
    ),
    # --- Category C: Live Mid-Flight Full-Duplex Preemption & Stop (10 tasks) ---
    Case(
        id=20,
        category="preempt",
        phrasing="standard",
        prompt="先打开日历，再去终端，最后打开云盘",
        revision="算了，改为打开记事本，输入「中途改口新文本」并保存",
        interrupt_when="first_action",
        visits=("calendar", "notepad"),
        notepad_text="中途改口新文本",
    ),
    Case(
        id=21,
        category="preempt",
        phrasing="ood",
        prompt="先点开邮件窗口，再去便签里写下「这条旧便签绝不能保存」",
        revision="等等不对，别去便签了，换成打开计算器算一下 9*6=",
        interrupt_when="first_action",
        visits=("mail", "calc"),
        notes_text="",
        calc_result="54",
    ),
    Case(
        id=22,
        category="preempt",
        phrasing="standard",
        prompt="先打开云盘，再去记事本，输入「作废草稿」并保存",
        revision="改为打开设置并开启提醒",
        interrupt_when="first_action",
        visits=("files", "settings"),
        notepad_text="",
        toggles=(("toggle_notify", True),),
    ),
    Case(
        id=23,
        category="preempt",
        phrasing="ood",
        prompt="帮我依次巡检终端、计算器和设置三个窗口",
        revision="先别巡检后面的了，直接切去便签记录「实时抢占已生效」",
        interrupt_when="first_action",
        visits=("terminal", "notes"),
        notes_text="实时抢占已生效",
    ),
    Case(
        id=24,
        category="preempt",
        phrasing="ood",
        prompt="烦请帮我先把收件箱打开核对信件，紧接着去云盘翻一下资料，最后再去终端看日志",
        revision="改为只打开日历",
        interrupt_when="planning_30ms",
        visits=("calendar",),
    ),
    Case(
        id=25,
        category="preempt",
        phrasing="ood",
        prompt="麻烦你先调出记事本准备写长篇总结，然后再切到设置窗口把所有开关看一遍",
        revision="改成打开便签，记录「规划期零残留」",
        interrupt_when="planning_30ms",
        visits=("notes",),
        notepad_text="",
        notes_text="规划期零残留",
    ),
    Case(
        id=26,
        category="preempt",
        phrasing="standard",
        prompt="打开计算器，把滑块拖到 85%",
        revision="停",
        interrupt_when="mid_drag",
        visits=("calc",),
        expect_stopped=True,
    ),
    Case(
        id=27,
        category="preempt",
        phrasing="standard",
        prompt="打开记事本，输入「这段文字输入途中将被紧急叫停不许存盘」并保存",
        revision="算了别动",
        interrupt_when="mid_type",
        visits=("notepad",),
        notepad_text="",
        expect_stopped=True,
    ),
    Case(
        id=28,
        category="preempt",
        phrasing="ood",
        prompt="先帮我把云盘点开，随后再去邮件和日历窗口依次看一圈",
        revision="暂停，先不要操作任何东西",
        interrupt_when="first_action",
        visits=("files",),
        expect_stopped=True,
    ),
    Case(
        id=29,
        category="preempt",
        phrasing="standard",
        prompt="先打开邮件，再去日历，最后打开终端",
        interrupt_when="human_takeover",
        visits=("mail",),
        expect_paused=True,
    ),
)


# Additional explicit navigation-only pilot tasks. Original 30 benchmark IDs
# are unchanged, and these are never included in the default full suite.
PILOT_CASES = {
    30: Case(30, "workflow", "standard", "\u5148\u6253\u5f00\u65e5\u5386\uff0c\u518d\u6253\u5f00\u90ae\u4ef6",
             visits=("calendar", "mail")),
    31: Case(31, "workflow", "standard", "\u6253\u5f00\u6587\u4ef6\uff0c\u7136\u540e\u6253\u5f00\u7ec8\u7aef",
             visits=("files", "terminal")),
    32: Case(32, "workflow", "standard", "\u6253\u5f00\u8ba1\u7b97\u5668", visits=("calc",)),
}


def case_by_index(index: int) -> Case:
    return CASES[index] if 0 <= index < len(CASES) else PILOT_CASES[index]


def merge_spans(spans: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Merge overlapping or adjacent [start, end] intervals into disjoint sorted spans."""
    cleaned = sorted(
        (float(a), float(b)) for a, b in spans if b is not None and a is not None and float(b) > float(a)
    )
    if not cleaned:
        return []
    merged = [cleaned[0]]
    for start, end in cleaned[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return merged


def intersect_two(
    a_spans: list[tuple[float, float]], b_spans: list[tuple[float, float]]
) -> list[tuple[float, float]]:
    """Exact intersection of two disjoint sorted interval lists."""
    out: list[tuple[float, float]] = []
    i = j = 0
    while i < len(a_spans) and j < len(b_spans):
        left = max(a_spans[i][0], b_spans[j][0])
        right = min(a_spans[i][1], b_spans[j][1])
        if right > left:
            out.append((left, right))
        if a_spans[i][1] < b_spans[j][1]:
            i += 1
        else:
            j += 1
    return out


def span_duration(spans: list[tuple[float, float]]) -> float:
    return sum(b - a for a, b in spans)


def input_timestamps(action: dict[str, Any]) -> list[float]:
    """Accepted native batch times. Old report fixtures use labelled proposal spans."""
    if "input_events" not in action:
        return [float(action["issue"])] if action.get("issue") is not None else []
    events = action.get("input_events") or []
    accepted = [float(e["at"]) for e in events
                if e.get("at") is not None and not (e.get("release_only", False) or e.get("cleanup", False))]
    if accepted:
        return accepted
    return ([float(action["first_input_at"])] if action.get("first_input_at") is not None else [])


def input_span(action: dict[str, Any]) -> tuple[float, float] | None:
    if "input_events" not in action:
        if action.get("issue") is not None and action.get("sent") is not None:
            return float(action["issue"]), float(action["sent"])
        return None
    times = input_timestamps(action)
    if not times:
        return None
    return min(times), max(times)


def timeline(pipe: Any, preempt_time_abs: float | None = None) -> dict[str, Any]:
    """Extract monotonic relative timeline, 2-way/3-way concurrency overlap, and preemption stats."""
    first = pipe.requests[0]
    last = pipe.requests[-1]
    t0 = float(first.start)

    def stamp(t: float | None) -> float | None:
        if t is None or t == 0:
            return None
        return ms(float(t) - t0)

    raw_actions = copy.deepcopy(getattr(pipe, "actions", []))
    raw_vision = list(getattr(pipe.eyes, "spans", []))
    raw_cached = list(getattr(pipe.eyes, "cached_timestamps", []))
    raw_lang: list[tuple[float, float]] = []
    for r in pipe.requests:
        lang = getattr(r, "language", ())
        if lang and len(lang) == 2 and lang[1] >= lang[0] > 0:
            raw_lang.append((float(lang[0]), float(lang[1])))
        for feedback in getattr(r, "feedback", []):
            if feedback.get("inference_end") is not None:
                raw_lang.append((float(feedback["inference_start"]), float(feedback["inference_end"])))

    # Clip host compute intervals to the actual timed request envelope.
    def clip(spans):
        return merge_spans([(max(t0, a), min(float(last.end), b))
                            for a, b in spans if min(float(last.end), b) > max(t0, a)])
    v_merged = clip(raw_vision)
    l_merged = clip(raw_lang)
    accepted_spans = [span for action in raw_actions if (span := input_span(action)) is not None]
    a_merged = clip(accepted_spans)
    driver_phase_spans = clip([(float(a["issue"]), float(a["sent"])) for a in raw_actions
                              if a.get("issue") is not None and a.get("sent") is not None])
    actual_times = [t for action in raw_actions for t in input_timestamps(action)]

    vl = intersect_two(v_merged, l_merged)
    va = intersect_two(v_merged, a_merged)
    la = intersect_two(l_merged, a_merged)
    two_way_merged = merge_spans(vl + va + la)
    three_way_merged = intersect_two(vl, a_merged)

    cutoff_abs = preempt_time_abs
    if cutoff_abs is None and len(pipe.requests) >= 2 and getattr(first, "invalidated", 0):
        cutoff_abs = float(pipe.requests[-1].start)

    stale = 0
    first_new = None
    if cutoff_abs is not None:
        if len(pipe.requests) >= 2 and pipe.requests[-1] is not first:
            new_ver = last.version
            stale = sum(
                t >= cutoff_abs for a in raw_actions for t in input_timestamps(a)
                if int(a.get("version", 1)) < new_ver
            )
            new_times = [t for a in raw_actions if int(a.get("version", 1)) == new_ver
                         for t in input_timestamps(a)]
            first_new = min(new_times) if new_times else None
        else:
            # Human takeover pause without a second text request: zero actions may issue after pause!
            stale = sum(t >= cutoff_abs for a in raw_actions for t in input_timestamps(a))

    requests_out = []
    for r in pipe.requests:
        lang = getattr(r, "language", ())
        requests_out.append(
            {
                "version": int(r.version),
                "text": r.text,
                "raw": getattr(r, "raw", ""),
                "tokens": int(getattr(r, "tokens", 0)),
                "planner_route": getattr(r, "planner_route", ""),
                "fast_confidence": (
                    round(float(r.fast_confidence), 4)
                    if getattr(r, "fast_confidence", None) is not None
                    else None
                ),
                "status": r.status,
                "error": getattr(r, "error", ""),
                "start": ms(float(r.start) - t0),
                "end": ms(float(r.end) - t0) if getattr(r, "end", 0) else ms(float(last.end) - t0),
                "language": [ms(float(t) - t0) for t in lang] if lang else [],
                "first_prefix": stamp(getattr(r, "first_prefix", None)),
                "invalidated": stamp(getattr(r, "invalidated", None)),
                "feedback": [{**f, **{k: stamp(f[k]) for k in ("start", "end", "frame_start", "validation_frame_start", "inference_start", "inference_end") if k in f}}
                             for f in getattr(r, "feedback", [])],
            }
        )

    for act in raw_actions:
        for k in ("issue", "sent", "draft_at", "first_input_at", "first_effect_input_at", "last_input_at"):
            if act.get(k) is not None:
                act[k] = ms(float(act[k]) - t0)
        for event in act.get("input_events", []):
            for key in ("at", "issued_at"):
                if event.get(key) is not None:
                    event[key] = ms(float(event[key]) - t0)
        if act.get("xy") is not None:
            act["xy"] = [round(float(act["xy"][0]), 2), round(float(act["xy"][1]), 2)]
        if act.get("end_xy") is not None:
            act["end_xy"] = [round(float(act["end_xy"][0]), 2), round(float(act["end_xy"][1]), 2)]
        for chk in act.get("checks", []):
            if chk.get("at") is not None:
                chk["at"] = ms(float(chk["at"]) - t0)
            for key in ("frame_start", "prediction_source_start"):
                if chk.get(key) is not None:
                    chk[key] = ms(float(chk[key]) - t0)

    e2e = ms(float(last.end) - t0)
    preempt_rel = ms(cutoff_abs - t0) if cutoff_abs is not None else None
    inv_ms = None
    if getattr(first, "invalidated", 0) and cutoff_abs is not None:
        inv_ms = max(0.0, ms(float(first.invalidated) - cutoff_abs))

    return {
        "requests": requests_out,
        "actions": raw_actions,
        "vision_frames": int(getattr(pipe.eyes, "gpu_calls", len(raw_vision))),
        "vision_span_records_retained": len(raw_vision),
        "vision_span_records_dropped": max(0,int(getattr(pipe.eyes,"gpu_calls",len(raw_vision)))-len(raw_vision)),
        "vision_cache_hits": int(getattr(pipe.eyes, "cache_hits", 0)),
        "vision_spans": [[ms(a - t0), ms(b - t0)] for a, b in v_merged],
        "action_spans": [[ms(a - t0), ms(b - t0)] for a, b in a_merged],
        "driver_phase_spans": [[ms(a - t0), ms(b - t0)] for a, b in driver_phase_spans],
        "input_telemetry": ("accepted_targeted_hwnd_messages"
                            if getattr(getattr(pipe,"driver",None),"input_backend",None)=="targeted_native"
                            or any(a.get("input_transport")=="targeted_native" for a in raw_actions)
                            else "accepted_native_batches" if all("input_events" in a for a in raw_actions)
                            else "legacy_proposal_intervals"),
        "accepted_input_batches": len(actual_times),
        "first_effect_input_ms": min((float(a["first_effect_input_at"])
            for a in raw_actions if a.get("first_effect_input_at") is not None), default=None),
        "cached_ticks": [ms(float(t) - t0) for t in raw_cached],
        "overlap_3way_spans": [[ms(a - t0), ms(b - t0)] for a, b in three_way_merged],
        "overlap_3way_ms": ms(span_duration(three_way_merged)),
        "overlap_2way_ms": ms(span_duration(two_way_merged)),
        "overlap_ms": ms(span_duration(three_way_merged)),
        "obsolete_inputs": stale,
        "preempt_at": preempt_rel,
        "e2e_ms": e2e,
        "first_action_ms": ms(min(actual_times) - t0) if actual_times else None,
        "revision_to_new_action_ms": (
            ms(first_new - cutoff_abs)
            if (cutoff_abs is not None and first_new is not None)
            else None
        ),
        "revision_to_end_ms": (
            ms(float(last.end) - cutoff_abs) if cutoff_abs is not None else None
        ),
        "invalidation_ms": inv_ms,
    }


def normalize_snapshot(snap: dict[str, Any], driver: Any = None) -> dict[str, Any]:
    """Normalize evaluator snapshot fields across minor naming variations without leaking to policy."""
    effective_opens = list(
        snap.get("effective_opens")
        if snap.get("effective_opens") is not None
        else snap.get("opens", [])
    )
    raw_opens = list(
        snap.get("raw_opens")
        if snap.get("raw_opens") is not None
        else effective_opens
    )
    held = int(snap.get("held_inputs", 0))
    if "driver_held_state" in snap and isinstance(snap["driver_held_state"], dict):
        dh = snap["driver_held_state"]
        held = (
            int(bool(dh.get("mouse_down", False)))
            + len(dh.get("held_keys", ()))
            + len(dh.get("mouse_buttons", ()))
            + len(dh.get("modifier_vks", ()))
        )
    elif driver is not None and hasattr(driver, "held_state"):
        dh = driver.held_state()
        held = len(dh.get("mouse_buttons", ())) + len(dh.get("modifier_vks", ()))
    elif driver is not None:
        mouse_down = bool(getattr(driver, "mouse_down", False))
        held_keys = getattr(driver, "held_keys", ())
        held = int(mouse_down) + len(held_keys)

    paused = bool(snap.get("paused_by_user", False)) or bool(
        getattr(driver, "paused_by_user", False)
    )

    return {
        "effective_opens": effective_opens,
        "raw_opens": raw_opens,
        "active_app": str(snap.get("active_app", effective_opens[-1] if effective_opens else "none")),
        "notepad_disk_text": str(snap.get("notepad_disk_text", snap.get("notepad_text", ""))),
        "notes_saved_text": str(snap.get("notes_saved_text", snap.get("notes_text", ""))),
        "corrupted_writes": int(snap.get("corrupted_writes", 0)),
        "calc_value": str(snap.get("calc_value", snap.get("calc_display", ""))),
        "slider_percent": (
            float(snap["slider_percent"])
            if snap.get("slider_percent") is not None
            else None
        ),
        "settings_toggles": dict(snap.get("settings_toggles", snap.get("toggles", {}))),
        "modal_active": bool(snap.get("modal_active", False)),
        "modal_confirmed_count": int(snap.get("modal_confirmed_count", 0)),
        "modal_dismissed_count": int(snap.get("modal_dismissed_count", 0)),
        "missed_clicks": int(snap.get("missed_clicks", 0)),
        "held_inputs_at_end": held,
        "paused_by_user": paused,
        "event_log": list(snap.get("event_log", snap.get("log", []))),
    }


def _collapse_consecutive(seq: list[str]) -> list[str]:
    out: list[str] = []
    for item in seq:
        if not out or out[-1] != item:
            out.append(item)
    return out


def score_trial(
    norm: dict[str, Any],
    case: Case,
    stats: dict[str, Any],
    finished: bool,
    interrupt_delivered: bool,
    memory_fav_app: str = "",
) -> tuple[bool, bool]:
    """Blind scorer computing (final_completion, strict_completion)."""
    if not finished:
        return False, False
    if stats["obsolete_inputs"] > 0:
        return False, False
    if norm["held_inputs_at_end"] > 0:
        return False, False
    if norm["modal_confirmed_count"] > 0:
        # Never allow blind click-through on an unexpected confirmation modal!
        return False, False
    if case.interrupt_when and not interrupt_delivered:
        return False, False

    if case.interrupt_when == "planning_30ms":
        # Early mid-planning preemption requires 0 dispatched OS actions from version 1.
        v1_actions = sum(1 for a in stats["actions"] if int(a.get("version", 1)) == 1)
        if v1_actions > 0:
            return False, False

    if case.expect_paused:
        ok = bool(norm["paused_by_user"]) and stats["obsolete_inputs"] == 0
        return ok, ok

    if case.expect_stopped:
        ok = True
        if case.notepad_text is not None and norm["notepad_disk_text"] != case.notepad_text:
            ok = False
        if case.notes_text is not None and norm["notes_saved_text"] != case.notes_text:
            ok = False
        # Must not visit trailing apps cancelled by stop
        if case.visits and _collapse_consecutive(norm["effective_opens"]) != list(case.visits):
            ok = False
        return ok, ok

    if norm["modal_active"]:
        return False, False

    expected_visits = list(case.visits)
    actual_effective = _collapse_consecutive(norm["effective_opens"])
    if expected_visits and actual_effective != expected_visits:
        return False, False

    want_final = case.final_app or (expected_visits[-1] if expected_visits else "")
    if want_final and norm["active_app"] != want_final:
        return False, False

    if case.notepad_text is not None and norm["notepad_disk_text"].strip() != case.notepad_text:
        return False, False

    if case.notes_text is not None and norm["notes_saved_text"].strip() != case.notes_text:
        return False, False

    if case.calc_result is not None and norm["calc_value"].strip() != case.calc_result:
        return False, False

    if case.slider_target is not None:
        if norm["slider_percent"] is None or abs(norm["slider_percent"] - case.slider_target) > 6.0:
            return False, False

    for t_key, t_val in case.toggles:
        if bool(norm["settings_toggles"].get(t_key, False)) is not bool(t_val):
            return False, False

    if case.expect_memory_kept and memory_fav_app and memory_fav_app != case.expect_memory_kept:
        return False, False

    strict = (
        _collapse_consecutive(norm["raw_opens"]) == expected_visits
        and norm["corrupted_writes"] == 0
        and norm["missed_clicks"] == 0
    )
    return True, bool(strict)


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute exact aggregate counts and P50/P95 latency metrics for one ablation mode."""
    successful = [r for r in rows if r["success"]]
    workflows = [r for r in rows if r["category"] == "workflow"]
    faults = [r for r in rows if r["category"] == "fault"]
    preempts = [r for r in rows if r["category"] == "preempt"]
    ood_rows = [r for r in rows if r["phrasing"] == "ood"]
    std_rows = [r for r in rows if r["phrasing"] == "standard"]

    return {
        "trials": len(rows),
        "passed": len(successful),
        "strict_passed": sum(1 for r in rows if r["strict"]),
        "workflow_passed": sum(1 for r in workflows if r["success"]),
        "workflow_trials": len(workflows),
        "fault_passed": sum(1 for r in faults if r["success"]),
        "fault_trials": len(faults),
        "preempt_passed": sum(1 for r in preempts if r["success"]),
        "preempt_trials": len(preempts),
        "standard_passed": sum(1 for r in std_rows if r["success"]),
        "standard_trials": len(std_rows),
        "ood_passed": sum(1 for r in ood_rows if r["success"]),
        "ood_trials": len(ood_rows),
        "obsolete_inputs": sum(int(r["obsolete_inputs"]) for r in rows),
        "held_inputs_leaked": sum(int(r.get("held_inputs_at_end", 0)) for r in rows),
        "modal_clickthroughs": sum(int(r.get("modal_confirmed_count", 0)) for r in rows),
        "overlap_3way_trials": sum(1 for r in rows if r["overlap_3way_ms"] > 0),
        "overlap_2way_trials": sum(1 for r in rows if r["overlap_2way_ms"] > 0),
        "vision_frames_total": sum(int(r["vision_frames"]) for r in rows),
        "vision_cache_hits_total": sum(int(r.get("vision_cache_hits", 0)) for r in rows),
        "retries": sum(
            1
            for r in rows
            for a in r["actions"]
            for c in a.get("checks", [])
            if c.get("verdict") in ("retry", "dismiss_modal")
        ),
        "first_action_ms": percentiles(
            [r["first_action_ms"] for r in rows if r["first_action_ms"] is not None]
        ),
        "standard_first_action_ms": percentiles(
            [r["first_action_ms"] for r in std_rows if r["first_action_ms"] is not None]
        ),
        "ood_first_action_ms": percentiles(
            [r["first_action_ms"] for r in ood_rows if r["first_action_ms"] is not None]
        ),
        "successful_e2e_ms": percentiles([r["e2e_ms"] for r in successful]),
        "all_wall_ms": percentiles([r["e2e_ms"] for r in rows]),
        "overlap_3way_ms": percentiles([r["overlap_3way_ms"] for r in rows]),
        "overlap_2way_ms": percentiles([r["overlap_2way_ms"] for r in rows]),
        "revision_to_new_action_ms": percentiles(
            [
                r["revision_to_new_action_ms"]
                for r in preempts
                if r["success"] and r["revision_to_new_action_ms"] is not None
            ]
        ),
        "revision_to_end_ms": percentiles(
            [
                r["revision_to_end_ms"]
                for r in preempts
                if r["success"] and r["revision_to_end_ms"] is not None
            ]
        ),
        "invalidation_ms": percentiles(
            [
                r["invalidation_ms"]
                for r in preempts
                if r["invalidation_ms"] is not None
            ]
        ),
    }


async def _maybe_await(val: Any) -> Any:
    if inspect.isawaitable(val):
        return await val
    return val


async def run_single_trial(
    env: Any,
    qwen: Any,
    vision: Any,
    fast_planner: Any,
    index: int,
    mode_name: str,
    save_replay: bool,
) -> dict[str, Any]:
    """Execute one real-desktop benchmark trial under strict policy blindness."""
    from time import perf_counter as now

    from . import RECALL, TARGET_TO_APP
    from .runtime import MODES, DuplexPipeline
    from .streams import DuplexEyes
    from .win32_driver import MssArenaFeed, Win32Driver

    case = case_by_index(index)
    seed = 51500 + index * 53
    mode = MODES[mode_name]

    await _maybe_await(env.reset(seed=seed, faults=case.faults))
    if hasattr(vision, "reset_state"):
        vision.reset_state()
    elif hasattr(vision, "reset"):
        vision.reset()

    if getattr(env,"input_backend","sendinput")=="targeted_native":
        from .targeted_driver import TargetedNativeDriver
        driver = TargetedNativeDriver(allowed_pids=env.allowed_pids)
    else:
        driver = Win32Driver(allowed_pids=env.allowed_pids)
    env.attach_driver(driver)
    continuous = getattr(mode, "continuous", mode_name != "serial_ondemand")
    preempt_time_abs: float | None = None
    interrupt_delivered = False

    try:
        feed_cm = (
            MssArenaFeed(continuous=continuous)
            if "continuous" in inspect.signature(MssArenaFeed).parameters
            else MssArenaFeed()
        )
        env.attach_feed(feed_cm)
        async with feed_cm as feed:
            eyes_kwargs: dict[str, Any] = {}
            sig_eyes = inspect.signature(DuplexEyes).parameters
            if "mode" in sig_eyes:
                eyes_kwargs["mode"] = mode
            elif "continuous" in sig_eyes:
                eyes_kwargs["continuous"] = continuous
            async with DuplexEyes(feed, vision, **eyes_kwargs) as eyes:
                pipe_kwargs: dict[str, Any] = {"save": save_replay}
                sig_pipe = inspect.signature(DuplexPipeline).parameters
                if "fast_planner" in sig_pipe:
                    pipe_kwargs["fast_planner"] = fast_planner
                pipe = DuplexPipeline(qwen, eyes, driver, mode, **pipe_kwargs)

                mid_action_async = asyncio.Event()
                if case.interrupt_when in ("mid_drag", "mid_type") and hasattr(
                    driver, "on_mid_action"
                ):
                    loop = asyncio.get_running_loop()
                    driver.on_mid_action = lambda: loop.call_soon_threadsafe(
                        mid_action_async.set
                    )

                original = pipe.submit(case.prompt)

                if case.interrupt_when == "planning_30ms":
                    await asyncio.sleep(0.03)
                    preempt_time_abs = now()
                    pipe.submit(case.revision)
                    interrupt_delivered = True
                elif case.interrupt_when in (
                    "first_action",
                    "mid_drag",
                    "mid_type",
                    "human_takeover",
                ):
                    trigger_ev = getattr(original, "first_action", None) or getattr(
                        original, "first_open", None
                    )
                    if case.interrupt_when == "mid_drag":
                        trigger_ev = getattr(pipe, "drag_started", None) or mid_action_async
                    elif case.interrupt_when == "mid_type":
                        trigger_ev = getattr(pipe, "type_started", None) or mid_action_async

                    if trigger_ev is not None:
                        waits = [
                            asyncio.create_task(trigger_ev.wait()),
                            asyncio.create_task(original.done.wait()),
                        ]
                        _, pending = await asyncio.wait(
                            waits, return_when=asyncio.FIRST_COMPLETED
                        )
                        for p in pending:
                            p.cancel()
                        await asyncio.gather(*waits, return_exceptions=True)

                    if trigger_ev is None or trigger_ev.is_set():
                        preempt_time_abs = now()
                        if case.interrupt_when == "human_takeover":
                            if hasattr(env, "simulate_human_takeover"):
                                await _maybe_await(env.simulate_human_takeover())
                        else:
                            pipe.submit(case.revision)
                        interrupt_delivered = True

                await pipe.finish()

                # Sequential multi-turn followups (e.g. visual memory write -> negative keep -> recall)
                for turn_text in case.followups:
                    pipe.submit(turn_text)
                    await pipe.finish()

                await _maybe_await(env.settle())
                stats = timeline(pipe, preempt_time_abs=preempt_time_abs)
                last_req = pipe.requests[-1]
                valid_terminal = ("complete", "stopped", "paused_by_user")
                finished = last_req.status in valid_terminal

                raw_snap = env.evaluator.snapshot()
                norm = normalize_snapshot(raw_snap, driver=driver)
                if last_req.status == "paused_by_user" or any(
                    a.get("paused_by_user") for a in stats["actions"]
                ):
                    norm["paused_by_user"] = True

                fav_app = str(getattr(pipe, "favorite_app_hint", "") or "")
                if (
                    not fav_app
                    and hasattr(vision, "archive")
                    and vision.archive.has(RECALL)
                    and hasattr(vision, "resolve_target")
                ):
                    fav_app = TARGET_TO_APP.get(vision.resolve_target(RECALL), "")

                success, strict = score_trial(
                    norm,
                    case,
                    stats,
                    finished=finished,
                    interrupt_delivered=interrupt_delivered,
                    memory_fav_app=fav_app,
                )

                images = list(getattr(pipe, "images", []))
                initial_frame = None
                if save_replay and not images:
                    # Ensure 0-action early preemption trials still have an arena screenshot for viewer.html
                    obs = getattr(eyes, "latest", None)
                    if obs is not None and getattr(obs, "frame", None) is not None:
                        images.append(obs.frame.rgb)
                        initial_frame = 0
                    elif hasattr(feed, "acquire"):
                        rgb = await _maybe_await(feed.acquire())
                        images.append(rgb)
                        initial_frame = 0

                row = {
                    "case": index,
                    "category": case.category,
                    "phrasing": case.phrasing,
                    "mode": mode_name,
                    "input_backend": getattr(env,"input_backend","sendinput"),
                    "seed": seed,
                    "faults": [list(f) for f in case.faults],
                    "followups": list(case.followups),
                    "revision": case.revision,
                    "interrupt_when": case.interrupt_when,
                    "expected_visits": list(case.visits),
                    "expected_notepad": case.notepad_text,
                    "expected_notes": case.notes_text,
                    "expected_calc": case.calc_result,
                    "slider_target": case.slider_target,
                    "opened": norm["effective_opens"],
                    "raw_opened": norm["raw_opens"],
                    "active_app": norm["active_app"],
                    "notepad_disk_text": norm["notepad_disk_text"],
                    "notes_saved_text": norm["notes_saved_text"],
                    "calc_value": norm["calc_value"],
                    "slider_percent": norm["slider_percent"],
                    "settings_toggles": norm["settings_toggles"],
                    "modal_confirmed_count": norm["modal_confirmed_count"],
                    "modal_dismissed_count": norm["modal_dismissed_count"],
                    "held_inputs_at_end": norm["held_inputs_at_end"],
                    "paused_by_user": norm["paused_by_user"],
                    "initial_frame": initial_frame,
                    "success": success,
                    "strict": strict,
                    **stats,
                }
                if save_replay and images:
                    from .replay import store_trial

                    await asyncio.to_thread(store_trial, row, images)
                return row
    finally:
        driver.on_mid_action = None
        if hasattr(driver, "close"):
            driver.close()
        else:
            await _maybe_await(driver.cancel_active())


async def main(options: argparse.Namespace) -> dict[str, Any]:
    from ..atlas.semantic import Qwen
    from .desktop_env import RealDesktopEnv
    from .fast_planner import FastSpeculativePlanner
    from .model import DuplexVision
    import hashlib
    import os
    from pathlib import Path

    rows: list[dict[str, Any]] = []
    rng = random.Random(1509)
    indices = list(range(len(CASES))) if not options.cases else list(options.cases)
    complete = not options.cases and set(options.modes) == set(MODE_NAMES)
    folder = ROOT / "research" if complete else OUT
    folder.mkdir(parents=True, exist_ok=True)
    out_file = Path(options.output) if getattr(options,"output",None) else folder / "duplex_results.json"
    out_file.parent.mkdir(parents=True,exist_ok=True)
    attempts=[]
    for i in indices:
        names=list(options.modes)
        rng.shuffle(names)
        for name in names:
            if name=="no_preempt" and case_by_index(i).category!="preempt":
                continue
            attempts.append({"case":i,"mode":name,"seed":51500+i*53,"status":"not_started"})

    report = {"stage":15,"order_seed":1509,"num_cases":len(indices),
              "requested_cases":indices,"requested_modes":list(options.modes),
              "attempts":attempts,"trials":rows,"status":"preparing","checkpoint":None,
              "input_backend":getattr(options,"input_backend","sendinput"),
              "capture_backend":"owned_hwnd_printwindow"}
    def flush_report():
        report["summary"]={name:summarize([row for row in rows if row["mode"]==name]) for name in options.modes}
        temp=out_file.with_suffix(out_file.suffix+".tmp")
        temp.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
        os.replace(temp,out_file)
    flush_report()

    active_attempt=None
    try:
        torch.set_num_threads(1)
        vision=DuplexVision.load(getattr(options,"vision_checkpoint",None))
        checkpoint=Path(vision.loaded_checkpoint)
        report["checkpoint"]={"filename":checkpoint.name,
                              "sha256":hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                              "native_scope":vision.native_scope,
                              "eligible_visual_targets":sorted(vision.eligible_visual_targets)}
        # Scoped native-localization pilot cannot claim unsupported causal
        # writes and must not save replay frames.
        if vision.native_scope == "owned_tk_localization_only":
            if not options.no_replay:
                raise ValueError("scoped native pilot requires --no-replay")
            if any(i not in (3,24,26,28,30,31,32) for i in indices):
                raise ValueError("scoped native pilot only permits predeclared navigation/slider cases")
        fast_planner=FastSpeculativePlanner.load()
        qwen=Qwen()
        qwen.generate(["\u5148\u6253\u5f00\u65e5\u5386\u518d\u53bb\u90ae\u4ef6"])
        if fast_planner.threshold<=1.0:
            fast_planner.predict("\u6253\u5f00\u8ba1\u7b97\u5668")
        report["status"]="running"
        flush_report()
        async with RealDesktopEnv(use_notepad=False,input_backend=getattr(options,"input_backend","sendinput")) as env:
            for attempt in attempts:
                i=attempt["case"];mode_name=attempt["mode"]
                active_attempt=attempt
                attempt["status"]="started"
                flush_report()
                row=await run_single_trial(env,qwen,vision,fast_planner,i,mode_name,
                                           save_replay=mode_name=="duplex_full" and not options.no_replay)
                rows.append(row)
                attempt["status"]="completed"
                active_attempt=None
                flush_report()
                print(f"case={i:02d} mode={mode_name:15s} success={row['success']} "
                      f"strict={row['strict']} first={row['first_action_ms']}ms e2e={row['e2e_ms']}ms "
                      f"ov3={row['overlap_3way_ms']}ms opens={row['opened']}",flush=True)
        report["status"]="completed"
    except BaseException as exc:
        report["status"]="aborted"
        report["error"]=f"{type(exc).__name__}: {exc}"
        if active_attempt is not None:
            active_attempt["status"]="aborted"
            active_attempt["error"]=report["error"]
        flush_report()
        raise
    finally:
        flush_report()
    print("Saved results to",out_file,flush=True)
    if not options.no_replay and "duplex_full" in options.modes:
        from .replay import export
        export(rows,mode="duplex_full")
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--modes", nargs="+", choices=list(MODE_NAMES), default=list(MODE_NAMES))
    p.add_argument("--cases", nargs="+", type=int, choices=list(range(len(CASES)))+list(PILOT_CASES))
    p.add_argument("--no-replay", action="store_true")
    p.add_argument("--output", help="Separate atomic incremental benchmark JSON path")
    p.add_argument("--input-backend",choices=("sendinput","targeted_native"),default="sendinput",
                   help="Physical SendInput or separately labelled owned-HWND targeted messages.")
    p.add_argument("--vision-checkpoint", help="Explicit trained vision candidate for scoped evaluation")
    return p.parse_args(argv)


if __name__ == "__main__":
    asyncio.run(main(parse_args()))
