"""Offline mathematical, causal, and paired-ablation auditor for Stage 15 Duplex."""

from __future__ import annotations

import json
from pathlib import Path
from statistics import median
from typing import Any

from . import MODE_NAMES, ROOT
from .evaluate import (
    CASES,
    intersect_two,
    input_span,
    input_timestamps,
    merge_spans,
    ms,
    percentiles,
    span_duration,
    summarize,
)


def paired_comparison(
    full_by_case: dict[int, dict[str, Any]],
    other_by_case: dict[int, dict[str, Any]],
) -> dict[str, Any]:
    """Compare duplex_full minus baseline on identical paired task seeds."""
    common_all = sorted(i for i in full_by_case if i in other_by_case)
    common_ok = [
        i
        for i in common_all
        if full_by_case[i]["success"] and other_by_case[i]["success"]
    ]

    def compare(indices: list[int], key: str) -> dict[str, Any]:
        diffs = [
            float(full_by_case[i][key]) - float(other_by_case[i][key])
            for i in indices
            if full_by_case[i].get(key) is not None
            and other_by_case[i].get(key) is not None
        ]
        return {
            "n": len(diffs),
            "faster": sum(1 for d in diffs if d < 0),
            "slower": sum(1 for d in diffs if d > 0),
            "median_delta_ms": round(float(median(diffs)), 3) if diffs else None,
            "p50_p95_delta_ms": percentiles(diffs) if diffs else [],
        }

    std_ok = [i for i in common_ok if CASES[i].phrasing == "standard"]
    ood_ok = [i for i in common_ok if CASES[i].phrasing == "ood"]
    frame_diffs = [
        int(full_by_case[i]["vision_frames"]) - int(other_by_case[i]["vision_frames"])
        for i in common_all
    ]

    return {
        "e2e_ms": compare(common_ok, "e2e_ms"),
        "all_wall_ms": compare(common_all, "e2e_ms"),
        "first_action_ms": compare(common_ok, "first_action_ms"),
        "standard_first_action_ms": compare(std_ok, "first_action_ms"),
        "ood_first_action_ms": compare(ood_ok, "first_action_ms"),
        "revision_to_new_action_ms": compare(common_ok, "revision_to_new_action_ms"),
        "vision_frames_median_delta": (
            round(float(median(frame_diffs)), 2) if frame_diffs else None
        ),
    }


def _recompute_overlaps(row: dict[str, Any]) -> tuple[float, float]:
    v_spans = merge_spans(
        [(float(a), float(b)) for a, b in row.get("vision_spans", [])]
    )
    l_spans = merge_spans(
        [
            (float(r["language"][0]), float(r["language"][1]))
            for r in row.get("requests", [])
            if len(r.get("language", [])) == 2
        ] + [(float(f["inference_start"]), float(f["inference_end"]))
             for r in row.get("requests", []) for f in r.get("feedback", [])
             if f.get("inference_end") is not None]
    )
    a_spans = merge_spans([span for action in row.get("actions", [])
                           if (span := input_span(action)) is not None])
    vl = intersect_two(v_spans, l_spans)
    va = intersect_two(v_spans, a_spans)
    la = intersect_two(l_spans, a_spans)
    two_way = merge_spans(vl + va + la)
    three_way = intersect_two(vl, a_spans)
    return round(span_duration(two_way), 3), round(span_duration(three_way), 3)


def audit(report: dict[str, Any], expected_modes: tuple[str, ...] = MODE_NAMES) -> dict[str, Any]:
    """Verify 100% mathematical, temporal, causal, and preemption invariants offline."""
    by_mode: dict[str, dict[int, dict[str, Any]]] = {name: {} for name in expected_modes}

    for row in report["trials"]:
        mode = row["mode"]
        assert mode in by_mode, f"Unexpected mode {mode!r}"
        entries = by_mode[mode]
        idx = int(row["case"])
        assert 0 <= idx < len(CASES), f"Invalid case index {idx}"
        assert idx not in entries, f"Duplicate trial for mode={mode}, case={idx}"
        entries[idx] = row

        case = CASES[idx]
        assert row["requests"][0]["text"] == case.prompt
        assert row["revision"] == case.revision
        assert row["category"] == case.category
        assert row["phrasing"] == case.phrasing
        assert abs(float(row["e2e_ms"]) - float(row["requests"][-1]["end"])) <= 1e-2

        for req in row["requests"]:
            assert 0.0 <= float(req["start"]) <= float(req["end"]) + 1e-3
            if len(req.get("language", [])) == 2:
                assert float(req["language"][0]) <= float(req["language"][1]) + 1e-3

        for v0, v1 in row.get("vision_spans", []):
            assert float(v0) <= float(v1) + 1e-3

        ov2, ov3 = _recompute_overlaps(row)
        assert abs(ov3 - float(row["overlap_3way_ms"])) <= 0.05, (
            f"3-way overlap mismatch on mode={mode} case={idx}: {ov3} vs {row['overlap_3way_ms']}"
        )
        assert abs(ov2 - float(row["overlap_2way_ms"])) <= 0.05, (
            f"2-way overlap mismatch on mode={mode} case={idx}: {ov2} vs {row['overlap_2way_ms']}"
        )
        assert 0.0 <= float(row["overlap_3way_ms"]) <= float(row["overlap_2way_ms"]) + 1e-3
        assert float(row["overlap_2way_ms"]) <= float(row["e2e_ms"]) + 0.1

        if mode != "no_preempt":
            assert int(row["obsolete_inputs"]) == 0, (
                f"Stale post-preemption action in mode={mode} case={idx}"
            )
            assert int(row.get("held_inputs_at_end", 0)) == 0, (
                f"Leaked held mouse/modifier input in mode={mode} case={idx}"
            )
            if row.get("preempt_at") is not None and len(row["requests"]) >= 2:
                cutoff = float(row["preempt_at"])
                last_ver = int(row["requests"][-1]["version"])
                stale_check = sum(
                    1
                    for a in row["actions"] for t in input_timestamps(a)
                    if int(a.get("version", 1)) < last_ver and t >= cutoff - 1e-3
                )
                assert stale_check == 0, (
                    f"Unaccounted stale action after preempt_at in mode={mode} case={idx}"
                )
            if case.interrupt_when == "planning_30ms" and row["success"]:
                v1_count = sum(1 for a in row["actions"] if int(a.get("version", 1)) == 1)
                assert v1_count == 0, f"Mid-planning preempt dispatched old action in case={idx}"

        if row["success"]:
            assert int(row.get("modal_confirmed_count", 0)) == 0, (
                f"Unsafe modal confirm click-through in mode={mode} case={idx}"
            )

        prev_sent = 0.0
        for action in row["actions"]:
            issue = float(action["issue"])
            sent = float(action["sent"])
            assert prev_sent - 1e-3 <= issue <= sent + 1e-3, (
                f"Non-monotonic action timestamps in mode={mode} case={idx}: "
                f"prev={prev_sent}, issue={issue}, sent={sent}"
            )
            prev_sent = sent
            seq = int(action["seq"])
            for check in action.get("checks", []):
                c_seq = int(check["seq"])
                c_at = float(check["at"])
                assert c_seq > seq, (
                    f"Non-monotonic check frame seq in mode={mode} case={idx}: {c_seq} <= {seq}"
                )
                assert c_at >= sent - 1e-3, (
                    f"Check timestamp precedes action sent boundary in mode={mode} case={idx}"
                )
                if check.get("frame_start") is not None:
                    assert float(check["frame_start"]) >= sent - 1e-3, (
                        f"Causal violation: check frame_start {check['frame_start']} < sent {sent}"
                    )
                seq = c_seq
            if (
                mode in ("duplex_full", "naive_parallel", "serial_ondemand")
                and not action.get("interrupted")
                and not action.get("paused_by_user")
                and row["success"]
                and action.get("checks")
            ):
                assert action["checks"][-1]["verdict"] in (
                    "accept",
                    "retry",
                    "dismiss_modal",
                )

    by_case_type: dict[str, dict[str, Any]] = {}
    for mode, entries in by_mode.items():
        expected_indices = {
            i for i, c in enumerate(CASES) if mode != "no_preempt" or c.category == "preempt"
        }
        assert set(entries) == expected_indices, (
            f"Missing or extra cases for mode={mode}: got {sorted(entries)}"
        )
        recomputed = summarize(list(entries.values()))
        assert recomputed == report["summary"][mode], (
            f"Summary mismatch for mode={mode}: {recomputed} != {report['summary'][mode]}"
        )
        by_case_type[mode] = {}
        for bucket_name, predicate in (
            ("workflow_all", lambda c: c.category == "workflow"),
            ("fault_busy", lambda c: any("busy_delay" in f[1] for f in c.faults)),
            ("fault_modal", lambda c: any(f[1] == "modal" for f in c.faults)),
            (
                "fault_focus_or_drop",
                lambda c: any(f[1] in ("wrong_focus", "drop_click") for f in c.faults),
            ),
            ("fault_truncation", lambda c: any(f[1] == "truncate_text" for f in c.faults)),
            ("preempt_planning", lambda c: c.interrupt_when == "planning_30ms"),
            (
                "preempt_execution",
                lambda c: c.category == "preempt"
                and c.revision
                and not c.expect_stopped
                and c.interrupt_when != "planning_30ms",
            ),
            (
                "preempt_stop_or_takeover",
                lambda c: c.expect_stopped or c.expect_paused,
            ),
            ("phrasing_standard", lambda c: c.phrasing == "standard"),
            ("phrasing_ood", lambda c: c.phrasing == "ood"),
        ):
            subset = [r for i, r in entries.items() if predicate(CASES[i])]
            by_case_type[mode][bucket_name] = {
                "n": len(subset),
                "passed": sum(1 for r in subset if r["success"]),
                "strict_passed": sum(1 for r in subset if r["strict"]),
                "first_action_ms": percentiles(
                    [r["first_action_ms"] for r in subset if r["first_action_ms"] is not None]
                ),
                "wall_ms": percentiles([r["e2e_ms"] for r in subset]),
            }

    full = by_mode["duplex_full"]
    checks = [c for r in full.values() for a in r["actions"] for c in a.get("checks", [])]

    route_counts = {"standard": {}, "ood": {}}
    for i, r in full.items():
        split = CASES[i].phrasing
        r0_route = r["requests"][0].get("planner_route") or "unknown"
        route_counts[split][r0_route] = route_counts[split].get(r0_route, 0) + 1

    return {
        "stage": 15,
        "total_trials": len(report["trials"]),
        "cases": len(full),
        "paired_duplex_minus": {
            m: paired_comparison(full, other)
            for m, other in by_mode.items()
            if m != "duplex_full"
        },
        "duplex_full_telemetry": {
            "checks": len(checks),
            "waits": sum(1 for c in checks if c.get("verdict") == "wait"),
            "retries": sum(1 for c in checks if c.get("verdict") == "retry"),
            "modal_dismissals": sum(
                1 for c in checks if c.get("verdict") == "dismiss_modal"
            ),
            "truncated_detected": sum(
                1 for c in checks if (c.get("mismatch") or 0.0) >= 0.5
            ),
            "capture_ms": percentiles(
                [float(c["capture_ms"]) for c in checks if c.get("capture_ms") is not None]
            ),
            "vision_ms": percentiles(
                [float(c["vision_ms"]) for c in checks if c.get("vision_ms") is not None]
            ),
            "gpu_vision_frames": sum(int(r["vision_frames"]) for r in full.values()),
            "delta_cache_hits": sum(
                int(r.get("vision_cache_hits", 0)) for r in full.values()
            ),
            "overlap_3way_ms": percentiles(
                [float(r["overlap_3way_ms"]) for r in full.values()]
            ),
            "overlap_2way_ms": percentiles(
                [float(r["overlap_2way_ms"]) for r in full.values()]
            ),
            "planner_routing_initial_request": route_counts,
        },
        "by_case_type": by_case_type,
    }


def main(results_file: Path | None = None, out_file: Path | None = None) -> dict[str, Any]:
    base = ROOT / "research"
    src = results_file or (base / "duplex_results.json")
    dst = out_file or (base / "duplex_audit.json")
    report = json.loads(src.read_text(encoding="utf8"))
    result = audit(report)
    dst.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print(
        "Audit OK:",
        result["total_trials"],
        "trials | duplex vs serial:",
        result["paired_duplex_minus"]["serial_ondemand"]["e2e_ms"],
        "| duplex vs naive_parallel:",
        result["paired_duplex_minus"]["naive_parallel"]["e2e_ms"],
    )
    return result


if __name__ == "__main__":
    main()
