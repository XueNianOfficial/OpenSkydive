"""Offline Stage 15 trace audit. No project/model imports or desktop access.

Run: python tools/duplex_trace_audit.py artifacts/duplex/duplex_results.json
Event receipt timestamps and available input-call brackets are host metrics, not OS
processing, CUDA-kernel or GPU-overlap durations. Percentiles use linear
interpolation. Missing measurements are null, not zero or callback estimates.
"""
import argparse
import json
import math
from collections import defaultdict
from pathlib import Path


def number(value):
    return type(value) in (float, int) and math.isfinite(value)


def dist(values):
    values = sorted(x for x in values if number(x))
    def percentile(q):
        if not values:
            return None
        pos = q * (len(values) - 1)
        lo, hi = math.floor(pos), math.ceil(pos)
        return round(values[lo] + (values[hi] - values[lo]) * (pos - lo), 4)
    return {"n": len(values), "p50_ms": percentile(.5), "p95_ms": percentile(.95)}


def spans(raw, lo, hi):
    if not isinstance(raw, list):
        return None
    if not all(isinstance(x, (list, tuple)) and len(x) == 2
               and all(number(t) for t in x) and x[1] >= x[0] for x in raw):
        return None
    return [(max(lo, a), min(hi, b)) for a, b in raw if min(hi, b) > max(lo, a)]


def merged_intersection(a, b):
    """Set intersection, merging overlapping host intervals before summation."""
    out = sorted((max(x, z), min(y, w)) for x, y in a for z, w in b
                 if min(y, w) > max(x, z))
    merged = []
    for start, end in out:
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return merged


def audit_trial(row):
    gaps = set()
    requests = row.get("requests")
    actions = row.get("actions")
    if not isinstance(requests, list) or not requests:
        gaps.add("missing requests")
        requests = []
    if not isinstance(actions, list):
        gaps.add("missing actions")
        actions = []
    start = requests[0].get("start") if requests else None
    end = requests[-1].get("end") if requests else None
    timed = number(start) and number(end) and end >= start
    if not timed:
        gaps.add("invalid request clock")
    vision = language = None
    if timed:
        vision = spans(row.get("vision_spans"), start, end)
        if all(isinstance(r.get("language"), list) for r in requests):
            language_raw = [r["language"] for r in requests if r["language"]]
            for r in requests:
                for feedback in r.get("feedback", []):
                    # Prefer measured inference interval if available; otherwise
                    # this is the broader host planner-attempt envelope.
                    if "inference_start" in feedback or "inference_end" in feedback:
                        language_raw.append([feedback.get("inference_start"), feedback.get("inference_end")])
                    elif feedback.get("tokens", 0) > 0:
                        language_raw.append([feedback.get("start"), feedback.get("end")])
            language = spans(language_raw, start, end)
    if vision is None or language is None:
        gaps.add("missing/invalid vision or language intervals")

    # More than one sequential followup need not imply interruption. Use only
    # recorded invalidation for its revision, or the explicit preemption time.
    cutoffs = {r.get("version"): r["invalidated"] for r in requests
               if number(r.get("invalidated")) and r.get("version") is not None}
    cutoff = row.get("preempt_at")
    if number(cutoff) and requests:
        if len(requests) == 1:  # human takeover without a replacement request
            cutoffs[requests[0].get("version")] = cutoff
        else:
            # A foreground interrupt is followed by replacement.submit().
            next_index = next((i for i, r in enumerate(requests[1:], 1)
                               if number(r.get("start")) and r["start"] >= cutoff), None)
            if next_index is not None:
                cutoffs[requests[next_index - 1].get("version")] = cutoff
            elif not cutoffs:
                gaps.add("preemption cannot be tied to a request")
    if row.get("interrupt_when") and not cutoffs:
        gaps.add("requested interrupt without recorded cutoff")

    recorded = (isinstance(row.get("actions"), list)
                and all(isinstance(a.get("input_events"), list) for a in actions)
                and (bool(actions) or row.get("input_telemetry") == "accepted_native_batches"))
    if not recorded:
        gaps.add("no complete accepted-native event stream")
    events, semantic, semantic_overlap = [], [], 0
    send_windows = []
    send_windows_known = recorded
    nonsemantic = {"mouse_move", "mouse_up", "key_up", "unicode_up"}
    semantic_types = {"mouse_down", "key_down", "unicode_down"}
    ok_kinds = semantic_types | nonsemantic
    overlap = stale = cutoff_ties = cleanup = 0
    verification_lags, effect_lags = [], []
    old_frames = bad_checks = verification_unknown = 0
    stale_prediction_sources = unknown_prediction_sources = 0
    valid_versions = {r.get("version") for r in requests}
    for action in actions:
        version = action.get("version")
        for e in action.get("input_events") or []:
            if e.get("cleanup") or e.get("release_only"):
                cleanup += 1
                continue
            at, count, kind = e.get("at"), e.get("count"), e.get("type")
            if not number(at) or type(count) is not int or count < 0 or not kind:
                gaps.add("invalid input event")
                recorded = False
                continue
            if count == 0:
                continue
            if version is None or version not in valid_versions:
                gaps.add("input without known request version")
            if timed and not start <= at <= end:
                gaps.add("input outside timed envelope")
            events.append(at)
            issued = e.get("issued_at")
            if (number(issued) and issued <= at and timed and start <= issued <= at <= end):
                send_windows.append((issued, at))
            else:
                send_windows_known = False
            active = (vision is not None and language is not None and
                      any(a <= at < b for a, b in vision) and
                      any(a <= at < b for a, b in language))
            overlap += int(active)
            if kind in semantic_types:
                semantic.append(at)
                semantic_overlap += int(active)
            elif kind not in ok_kinds:
                gaps.add("unknown input kind: " + str(kind))
            limit = cutoffs.get(version)
            if limit is not None and at >= limit:
                stale += 1
                cutoff_ties += int(at == limit)
        returned = action.get("sent")
        checks = action.get("checks")
        if not isinstance(checks, list):
            verification_unknown += 1
            continue
        for c in checks:
            capture, checked = c.get("frame_start"), c.get("at")
            if action.get("dispatched") is not True or action.get("safety_blocked"):
                bad_checks += 1
            if not (number(capture) and number(checked) and number(returned)):
                verification_unknown += 1
                continue
            if capture < returned or checked < capture:
                old_frames += 1
            else:
                verification_lags.append(capture - returned)
                effect_lags.append(checked - returned)
            source = c.get("prediction_source_start")
            src_seq, check_seq = c.get("prediction_source_seq"), c.get("seq")
            if not number(source) or type(src_seq) is not int or type(check_seq) is not int:
                unknown_prediction_sources += 1
            elif not returned <= source <= capture or src_seq > check_seq:
                stale_prediction_sources += 1
    if old_frames:
        gaps.add("verification uses stale/out-of-order frame")
    if bad_checks:
        gaps.add("verification attempted on unaccepted/blocked command")
    if verification_unknown:
        gaps.add("missing verification timestamps or checks list")
    if stale_prediction_sources:
        gaps.add("stale/out-of-order visual prediction source")
    if unknown_prediction_sources:
        gaps.add("missing visual prediction provenance")
    stale_known = (recorded and bool(cutoffs)
                   and "input without known request version" not in gaps
                   and "preemption cannot be tied to a request" not in gaps)
    comparable = recorded and vision is not None and language is not None
    semantic_known = recorded and not any(x.startswith("unknown input kind") for x in gaps)
    send_overlap = None
    if comparable and send_windows_known:
        send_overlap = round(sum(b-a for a,b in merged_intersection(
            merged_intersection(vision, language), send_windows)), 4)
    # Missing issue timestamps do not invalidate instant-receipt telemetry.
    return {
        "case": row.get("case"), "mode": row.get("mode"), "seed": row.get("seed"),
        "eventual": row.get("success") if type(row.get("success")) is bool else None,
        "strict": row.get("strict") if type(row.get("strict")) is bool else None,
        "held_inputs_at_end": row.get("held_inputs_at_end") if type(row.get("held_inputs_at_end")) is int else None,
        "modal_confirmed_count": row.get("modal_confirmed_count") if type(row.get("modal_confirmed_count")) is int else None,
        "final_request_status": requests[-1].get("status") if requests else None,
        "e2e_ms": end-start if timed else None,
        "first_semantic_input_ms": min(semantic)-start if timed and semantic and semantic_known else None,
        "accepted_batches": len(events) if recorded else None,
        "semantic_batches": len(semantic) if semantic_known else None,
        "cleanup_batches_excluded": cleanup if recorded else None,
        "batches_in_vision_and_language": overlap if comparable else None,
        "accepted_host_send_bracket_overlap_ms": send_overlap,
        "semantic_batches_in_vision_and_language": semantic_overlap if comparable and semantic_known else None,
        "stale_batches_at_or_after_interrupt": stale if stale_known else None,
        "stale_batches_tied_at_print_precision": cutoff_ties if stale_known else None,
        "captured_after_dispatch_ms": verification_lags,
        "checked_after_dispatch_ms": effect_lags,
        "stale_or_unordered_verification_checks": old_frames,
        "blocked_command_checks": bad_checks, "unknown_verification": verification_unknown,
        "stale_prediction_source_checks": stale_prediction_sources,
        "unknown_prediction_source_checks": unknown_prediction_sources,
        "gaps": sorted(gaps),
    }


def paired_modes(rows, candidate="duplex_full", baseline="serial_ondemand"):
    """Pair only matching case+seed; expose missing/duplicate rows, never cherry-pick."""
    indexed = defaultdict(lambda: defaultdict(list))
    unkeyed = []
    for row in rows:
        if row["mode"] not in (candidate, baseline):
            continue
        if row["case"] is None or row["seed"] is None:
            unkeyed.append(row["mode"])
            continue
        indexed[(row["case"], row["seed"])][row["mode"]].append(row)
    paired, incomplete = [], []
    for (case, seed), modes in sorted(indexed.items(), key=lambda kv: repr(kv[0])):
        counts = {m: len(modes[m]) for m in (candidate, baseline)}
        if counts != {candidate: 1, baseline: 1}:
            incomplete.append({"case": case, "seed": seed, "rows": counts,
                               "reason": "duplicate" if max(counts.values()) > 1 else "missing mode"})
            continue
        a, b = modes[candidate][0], modes[baseline][0]
        one = {"case": case, "seed": seed,
               "candidate_eventual": a["eventual"], "baseline_eventual": b["eventual"],
               "candidate_strict": a["strict"], "baseline_strict": b["strict"]}
        for name in ("e2e_ms", "first_semantic_input_ms"):
            one[name + "_candidate_minus_baseline"] = (
                round(a[name] - b[name], 4) if number(a[name]) and number(b[name]) else None)
        paired.append(one)

    def outcome(field):
        cells = defaultdict(int)
        for row in paired:
            a, b = row["candidate_" + field], row["baseline_" + field]
            key = ("unknown" if a is None or b is None else
                   "both" if a and b else "candidate_only" if a else
                   "baseline_only" if b else "neither")
            cells[key] += 1
        return {k: cells[k] for k in ("both", "candidate_only", "baseline_only", "neither", "unknown")}

    return {"candidate": candidate, "baseline": baseline,
            "paired_case_seeds": len(paired), "incomplete_or_duplicate_pairs": incomplete,
            "unkeyed_mode_rows": unkeyed, "eventual": outcome("eventual"), "strict": outcome("strict"),
            "all_pair_e2e_delta": dist(r["e2e_ms_candidate_minus_baseline"] for r in paired),
            "both_success_e2e_delta": dist(r["e2e_ms_candidate_minus_baseline"] for r in paired
                                          if r["candidate_eventual"] is True and r["baseline_eventual"] is True),
            "paired_semantic_first_input_delta": dist(r["first_semantic_input_ms_candidate_minus_baseline"]
                                                       for r in paired),
            "pairs": paired,
            "note": "Signed deltas are candidate minus baseline; negative is faster. Quantiles descriptive only, especially for small or repeated task families."}


def audit(report):
    if not isinstance(report, dict) or not isinstance(report.get("trials"), list):
        raise ValueError("expected a Stage 15 report containing a trials array")
    if report.get("stage") != 15:
        raise ValueError("expected stage=15; legacy reports cannot establish real native input")
    rows = [audit_trial(row) for row in report["trials"]]
    groups = defaultdict(list)
    for row in rows:
        groups[row["mode"] or "unknown"].append(row)
    summary = {}
    for mode, trials in groups.items():
        def counts(field):
            measured = [r[field] for r in trials if r[field] is not None]
            return {"measured_trials": len(measured), "total": sum(measured) if measured else None}
        summary[mode] = {
            "n_trials": len(trials), "eventual": counts("eventual"), "strict": counts("strict"),
            "first_semantic_input": dist(r["first_semantic_input_ms"] for r in trials),
            "end_to_end_all": dist(r["e2e_ms"] for r in trials),
            "end_to_end_success": dist(r["e2e_ms"] for r in trials if r["eventual"] is True),
            "accepted_batches_in_v_l": counts("batches_in_vision_and_language"),
            "semantic_batches_in_v_l": counts("semantic_batches_in_vision_and_language"),
            "accepted_host_send_bracket_overlap": dist(
                r["accepted_host_send_bracket_overlap_ms"] for r in trials),
            "stale_batches": counts("stale_batches_at_or_after_interrupt"),
            "held_inputs_at_end": counts("held_inputs_at_end"),
            "modal_confirmations": counts("modal_confirmed_count"),
            "fresh_capture_after_dispatch": dist(x for r in trials for x in r["captured_after_dispatch_ms"]),
            "fresh_check_after_dispatch": dist(x for r in trials for x in r["checked_after_dispatch_ms"]),
            "stale_or_unordered_checks": sum(r["stale_or_unordered_verification_checks"] for r in trials),
            "blocked_command_checks": sum(r["blocked_command_checks"] for r in trials),
            "stale_prediction_source_checks": sum(r["stale_prediction_source_checks"] for r in trials),
            "unknown_prediction_source_checks": sum(r["unknown_prediction_source_checks"] for r in trials),
            "trials_with_gaps": sum(bool(r["gaps"]) for r in trials),
        }
    return {"metric_note": "Accepted host input receipt instants and, where available, per-send call/accounting brackets intersect vision and language host spans; not GPU kernel overlap or physical delivery duration. Feedback attempts without inference-specific timestamps use a broader host planning envelope. Equal cutoff timestamps use reported precision. Missing evidence is null.",
            "summary": summary, "paired_mode_comparisons": [
                paired_modes(rows, m, "serial_ondemand") for m in ("duplex_full", "naive_parallel")
                if m in groups or "serial_ondemand" in groups
            ], "trials": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    try:
        result = audit(json.loads(args.report.read_text(encoding="utf-8-sig")))
    except (OSError, ValueError, TypeError) as exc:
        parser.exit(2, f"trace audit failed: {exc}\n")
    print(json.dumps(result, indent=2, ensure_ascii=True, allow_nan=False))


if __name__ == "__main__":
    main()
