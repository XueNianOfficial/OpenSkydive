"""Offline Duplex timing and input receipt analysis."""

from __future__ import annotations

import copy
from typing import Any


def ms(delta: float) -> float:
    return round(1000.0 * float(delta), 3)


def merge_spans(spans: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Merge overlapping or adjacent [start, end] intervals into disjoint sorted spans."""
    cleaned = sorted(
        (float(a), float(b))
        for a, b in spans
        if b is not None and a is not None and float(b) > float(a)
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
    accepted = [
        float(e["at"])
        for e in events
        if e.get("at") is not None
        and not (e.get("release_only", False) or e.get("cleanup", False))
    ]
    if accepted:
        return accepted
    return (
        [float(action["first_input_at"])]
        if action.get("first_input_at") is not None
        else []
    )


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
                raw_lang.append(
                    (
                        float(feedback["inference_start"]),
                        float(feedback["inference_end"]),
                    )
                )

    # Clip host compute intervals to the actual timed request envelope.
    def clip(spans):
        return merge_spans(
            [
                (max(t0, a), min(float(last.end), b))
                for a, b in spans
                if min(float(last.end), b) > max(t0, a)
            ]
        )

    v_merged = clip(raw_vision)
    l_merged = clip(raw_lang)
    accepted_spans = [
        span for action in raw_actions if (span := input_span(action)) is not None
    ]
    a_merged = clip(accepted_spans)
    driver_phase_spans = clip(
        [
            (float(a["issue"]), float(a["sent"]))
            for a in raw_actions
            if a.get("issue") is not None and a.get("sent") is not None
        ]
    )
    actual_times = [t for action in raw_actions for t in input_timestamps(action)]

    vl = intersect_two(v_merged, l_merged)
    va = intersect_two(v_merged, a_merged)
    la = intersect_two(l_merged, a_merged)
    two_way_merged = merge_spans(vl + va + la)
    three_way_merged = intersect_two(vl, a_merged)

    cutoff_abs = preempt_time_abs
    if (
        cutoff_abs is None
        and len(pipe.requests) >= 2
        and getattr(first, "invalidated", 0)
    ):
        cutoff_abs = float(pipe.requests[-1].start)

    stale = 0
    first_new = None
    if cutoff_abs is not None:
        if len(pipe.requests) >= 2 and pipe.requests[-1] is not first:
            new_ver = last.version
            stale = sum(
                t >= cutoff_abs
                for a in raw_actions
                for t in input_timestamps(a)
                if int(a.get("version", 1)) < new_ver
            )
            new_times = [
                t
                for a in raw_actions
                if int(a.get("version", 1)) == new_ver
                for t in input_timestamps(a)
            ]
            first_new = min(new_times) if new_times else None
        else:
            # Human takeover pause without a second text request: zero actions may issue after pause!
            stale = sum(
                t >= cutoff_abs for a in raw_actions for t in input_timestamps(a)
            )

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
                "end": ms(float(r.end) - t0)
                if getattr(r, "end", 0)
                else ms(float(last.end) - t0),
                "language": [ms(float(t) - t0) for t in lang] if lang else [],
                "first_prefix": stamp(getattr(r, "first_prefix", None)),
                "invalidated": stamp(getattr(r, "invalidated", None)),
                "feedback": [
                    {
                        **f,
                        **{
                            k: stamp(f[k])
                            for k in (
                                "start",
                                "end",
                                "frame_start",
                                "validation_frame_start",
                                "inference_start",
                                "inference_end",
                            )
                            if k in f
                        },
                    }
                    for f in getattr(r, "feedback", [])
                ],
            }
        )

    for act in raw_actions:
        for k in (
            "issue",
            "sent",
            "draft_at",
            "first_input_at",
            "first_effect_input_at",
            "last_input_at",
        ):
            if act.get(k) is not None:
                act[k] = ms(float(act[k]) - t0)
        for event in act.get("input_events", []):
            for key in ("at", "issued_at"):
                if event.get(key) is not None:
                    event[key] = ms(float(event[key]) - t0)
        if act.get("xy") is not None:
            act["xy"] = [round(float(act["xy"][0]), 2), round(float(act["xy"][1]), 2)]
        if act.get("end_xy") is not None:
            act["end_xy"] = [
                round(float(act["end_xy"][0]), 2),
                round(float(act["end_xy"][1]), 2),
            ]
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
        "vision_span_records_dropped": max(
            0, int(getattr(pipe.eyes, "gpu_calls", len(raw_vision))) - len(raw_vision)
        ),
        "vision_cache_hits": int(getattr(pipe.eyes, "cache_hits", 0)),
        "vision_spans": [[ms(a - t0), ms(b - t0)] for a, b in v_merged],
        "action_spans": [[ms(a - t0), ms(b - t0)] for a, b in a_merged],
        "driver_phase_spans": [[ms(a - t0), ms(b - t0)] for a, b in driver_phase_spans],
        "input_telemetry": (
            "accepted_targeted_hwnd_messages"
            if getattr(getattr(pipe, "driver", None), "input_backend", None)
            == "targeted_native"
            or any(a.get("input_transport") == "targeted_native" for a in raw_actions)
            else "accepted_native_batches"
            if all("input_events" in a for a in raw_actions)
            else "legacy_proposal_intervals"
        ),
        "accepted_input_batches": len(actual_times),
        "first_effect_input_ms": min(
            (
                float(a["first_effect_input_at"])
                for a in raw_actions
                if a.get("first_effect_input_at") is not None
            ),
            default=None,
        ),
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
