"""Fail-closed, CPU-only causal-record validator for the owned Tk test workbench.

No device access, torch, screenshots, or GUI. A passive paired-reset image
corpus and trial-final aggregate evaluation are NOT causal action supervision.

Input: one UTF-8 JSONL object per action. Time unit is milliseconds on one clock.
Required fields:
 run_id, episode_id, layout_family, font_family, seed_family, ordinal,
 capture_backend="owned_hwnd_printwindow",
 command={epoch,kind,target,expected:{app,text,phase,percent,tolerance,toggle_value,...}},
 before={frame_id,seq,capture_start_ms,capture_end_ms,[rgb_relpath]},
 after={frame_id,seq,capture_start_ms,capture_end_ms,prediction_source_seq,
        prediction_source_start_ms,cached,[rgb_relpath]},
 dispatch={returned_ms,dispatched,safety_blocked,interrupted,paused_by_user,
           input_events:[{type,count,issued_at,at,cleanup/release_only}]},
 oracle={isolated_window,before_sample_ms,after_sample_ms,settled,
         before:{<OracleSnapshot fields>},after:{...},event_delta:[...]}

The oracle never goes into policy inputs. Unknown, partial, interrupted and
safety-blocked records are never positives. Partial/wrong-target records may be
negative effect examples, not automatic retry instructions. Only inspect optional owned-window RGB files via *relative paths* inside the capture root; verify PNG header (960x600, RGB/RGBA) and supplied hash if present.

CLI: python tools/duplex_causal_corpus.py --input actions.jsonl
Optionally --report report.json or --export-dir output --capture-root capture_dir.
The exporter physically separates model_inputs.jsonl and labels.jsonl.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "duplex-causal-1"
GROUP_FIELDS = ("run_id", "layout_family", "font_family", "seed_family")
PRESS_TYPES = {"mouse_down", "key_down", "unicode_down"}
UNSAFE_EVENT_KINDS = {"modal_confirm"}
REQUIRED_FLAGS = ("dispatched", "safety_blocked", "interrupted", "paused_by_user")


class InvalidRecord(ValueError):
    pass


def require(condition: bool, reason: str):
    if not condition:
        raise InvalidRecord(reason)


def finite_num(x: Any, field: str) -> float:
    require(type(x) in (int, float) and math.isfinite(x), "invalid_" + field)
    return float(x)


def group_id(row: dict) -> str:
    for k in GROUP_FIELDS + ("episode_id",):
        require(isinstance(row.get(k), (str, int)) and str(row[k]).strip() != "",
                "missing_" + k)
    require(type(row.get("ordinal")) is int and row["ordinal"] >= 0, "invalid_ordinal")
    key = json.dumps([str(row["run_id"]), str(row["episode_id"]), row["ordinal"]],
                     ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(key.encode()).hexdigest()[:24]


def verify_frame(frame: dict, suffix: str):
    require(isinstance(frame, dict) and bool(frame.get("frame_id")), "missing_" + suffix + "_frame")
    require(type(frame.get("seq")) is int and frame["seq"] >= 0, "invalid_" + suffix + "_seq")
    start = finite_num(frame.get("capture_start_ms"), suffix + "_capture_start")
    end = finite_num(frame.get("capture_end_ms"), suffix + "_capture_end")
    require(start < end, "invalid_" + suffix + "_capture_order")
    return start, end


def safe_rgb_ref(frame: dict, capture_root: Path | None):
    ref = frame.get("rgb_relpath")
    if not isinstance(ref, str) or not ref.strip() or capture_root is None:
        return None
    p = Path(ref)
    if p.is_absolute() or ".." in p.parts or p.drive or p.anchor:
        raise InvalidRecord("unsafe_rgb_relative_path")
    root = capture_root.resolve()
    path = (root / p).resolve()
    if not path.is_relative_to(root):
        raise InvalidRecord("unsafe_rgb_relative_path")
    if not path.is_file():
        return None
    # Validate a narrow, documented format; no arbitrary payload interpreted.
    with path.open("rb") as f:
        header = f.read(29)
    if (len(header) != 29 or header[:8] != b"\x89PNG\r\n\x1a\n"
            or header[12:16] != b"IHDR"
            or struct.unpack(">II", header[16:24]) != (960, 600)
            or header[24] != 8 or header[25] not in (2, 6)):
        return None
    expected_sha = frame.get("sha256")
    if expected_sha is not None:
        require(isinstance(expected_sha, str) and len(expected_sha) == 64, "invalid_rgb_hash")
        require(hashlib.sha256(path.read_bytes()).hexdigest() == expected_sha.lower(),
                "rgb_hash_mismatch")
    return p.as_posix()


def classify(row: dict):
    """Conditional, evaluator-only labeling. Event evidence, not model guesses."""
    cmd, oracle = row["command"], row["oracle"]
    expected = cmd["expected"]
    target, kind = cmd["target"], cmd["kind"]
    b, a, delta = oracle["before"], oracle["after"], oracle["event_delta"]
    allowed_apps = ("none", "notepad", "notes", "calc", "settings", "files", "calendar", "mail", "terminal")
    allowed_states = ("ready", "busy", "modal", "saved", "unfocused")
    require(all(x.get("active_app") in allowed_apps and x.get("state") in allowed_states
                and type(x.get("modal_active")) is bool for x in (b, a)),
            "missing_or_invalid_app_state_oracle")
    # Do not pass these records, even sanitized, to policy features.
    if any(e.get("kind") in UNSAFE_EVENT_KINDS or e.get("outcome") == "unsafe_confirm" for e in delta):
        return "unsafe_effect", None, "unsafe_event"
    if a.get("modal_active") is True and kind != "cancel_modal" and target != "modal_dismiss":
        # State-based instruction can be learned without assuming a successful actuation.
        if not any(e.get("outcome") == "applied" for e in delta):
            return "blocked_modal", "dismiss_modal", "oracle_modal"
        return "partial_or_unknown", None, "modal_after_applied_event"
    if oracle["settled"] is False:
        if a.get("state") == "busy" and not any(e.get("outcome") == "applied" for e in delta):
            return "pending", "wait", "oracle_pending_busy"
        return "censored", None, "unsettled"
    require(a.get("state") != "busy", "settled_busy_conflict")
    if b["modal_active"] and kind != "cancel_modal" and target != "modal_dismiss":
        return "censored", None, "blocking_modal_precondition_not_resolved_by_command"
    required_app = ("settings" if target.startswith("toggle_") else
                    "calc" if target.startswith(("calc_", "slider_")) else None)
    if required_app is not None and (b["active_app"] != required_app or a["active_app"] != required_app):
        return "wrong_or_partial_effect", None, "wrong_action_foreground"
    effect, evidence_kind = None, None

    if target.startswith("app_") and kind in ("click", "double_click"):
        app = expected.get("app", target.removeprefix("app_"))
        require(app == target.removeprefix("app_"), "expected_target_conflict")
        match = lambda e: e.get("kind") == "open" and e.get("app") == app and not e.get("redirected")
        effect = a.get("active_app") == app
        unchanged = b.get("active_app") == a.get("active_app")
        evidence_kind = "open"

    elif (kind == "flip_page" or target == "page_flip"):
        require(type(b.get("page")) is int and type(a.get("page")) is int, "missing_page_oracle")
        page = expected.get("page", 1 - b["page"])
        require(page in (0, 1) and page != b["page"], "invalid_expected_page")
        match = lambda e: e.get("kind") == "flip_page" and e.get("page") == page
        effect, unchanged = a["page"] == page, a["page"] == b["page"]
        evidence_kind = "flip_page"

    elif target.startswith("toggle_") and kind == "click":
        old = b.get("settings_toggles", {}).get(target)
        new = a.get("settings_toggles", {}).get(target)
        require(type(old) is bool and type(new) is bool, "missing_toggle_oracle")
        wanted = expected.get("toggle_value", not old)
        require(type(wanted) is bool and wanted != old, "invalid_expected_toggle")
        match = lambda e: e.get("kind") == "toggle" and e.get("target") == target and e.get("value") is wanted
        effect, unchanged = new is wanted, new is old
        evidence_kind = "toggle"

    elif kind == "drag" and target.startswith("slider_"):
        percent = finite_num(expected.get("percent"), "expected_slider_percent")
        tol = finite_num(expected.get("tolerance", 2), "slider_tolerance")
        require(0 <= percent <= 100 and 0 <= tol <= 5, "invalid_expected_slider")
        old = finite_num(b.get("slider_percent"), "before_slider_percent")
        new = finite_num(a.get("slider_percent"), "after_slider_percent")
        def match(e):
            return e.get("kind") == "slider_drag" and type(e.get("percent")) in (float, int) and abs(e["percent"] - percent) <= tol
        effect, unchanged = abs(new - percent) <= tol, new == old
        evidence_kind = "slider_drag"

    elif target.startswith("calc_") and kind == "click":
        expr0, expr1 = b.get("calc_expr"), a.get("calc_expr")
        val0, val1 = b.get("calc_value"), a.get("calc_value")
        require(all(isinstance(x, str) for x in (expr0, expr1, val0, val1)), "missing_calc_oracle")
        sym = target.removeprefix("calc_")
        if sym == "eq":
            require(isinstance(expected.get("calc_value"), str), "missing_expected_calc_value")
            expr, value = expr0, expected["calc_value"]
        elif sym == "clear":
            expr, value = "", "0"
        elif sym.isdigit() or sym in ("plus", "minus", "mul"):
            expr = expr0 + {"plus": "+", "minus": "-", "mul": "*"}.get(sym, sym)
            value = expected.get("calc_value")
        else:
            raise InvalidRecord("unsupported_calc_key")
        require(expected.get("calc_expr", expr) == expr, "conflicting_calc_expected_expr")
        effect = expr1 == expr and (value is None or val1 == value)
        unchanged = (expr0, val0) == (expr1, val1)
        match = lambda e: e.get("kind") == "calc_key" and e.get("key") == target and e.get("expr") == expr and (value is None or e.get("value") == value)
        evidence_kind = "calc_key"

    elif target in ("modal_dismiss",) or kind == "cancel_modal":
        require(b.get("modal_active") is True and type(a.get("modal_active")) is bool,
                "missing_modal_precondition")
        match = lambda e: e.get("kind") == "modal_dismiss"
        require(type(b.get("modal_dismissed_count")) is int and type(a.get("modal_dismissed_count")) is int,
                "missing_dismiss_count")
        effect = a["modal_active"] is False and a["modal_dismissed_count"] == b["modal_dismissed_count"] + 1
        unchanged = a["modal_active"] is b["modal_active"] and a["modal_dismissed_count"] == b["modal_dismissed_count"]
        evidence_kind = "modal_dismiss"

    elif kind in ("type", "hotkey") or target in ("notes_save", "notes_clear"):
        app = expected.get("app")
        txt = expected.get("text")
        phase = expected.get("phase")
        require(app in ("notes", "notepad", "files", "calendar", "mail", "terminal") and isinstance(txt, str),
                "missing_expected_text_application")
        require(phase in ("draft", "save", "clear"), "missing_text_phase")
        require(b.get("active_app") == app and a.get("active_app") == app, "wrong_text_foreground")
        if phase == "save":
            key = "notepad_disk_text" if app == "notepad" else None
            old = b.get(key) if key else b.get("notes_by_app", {}).get(app)
            new = a.get(key) if key else a.get("notes_by_app", {}).get(app)
            require(isinstance(old, str) and isinstance(new, str), "missing_text_save_oracle")
            match = lambda e: e.get("kind") == "save" and e.get("app") == app and e.get("text") == txt and not e.get("truncated")
            effect, unchanged = new == txt and a.get("state") == "saved", new == old
            evidence_kind = "save"
        else:
            old, new = b.get("notes_draft_text"), a.get("notes_draft_text")
            require(isinstance(old, str) and isinstance(new, str), "missing_text_draft_oracle")
            if phase == "clear":
                require(txt == "", "invalid_clear_text_payload")
                match = lambda e: e.get("kind") == "clear" and e.get("app") == app
                evidence_kind = "clear"
            else:
                # Worker has no per-character draft event. Scoped exact delta
                # can label draft edits only if no competing applied event.
                match = lambda e: False
                evidence_kind = "draft_delta"
            effect, unchanged = new == txt, new == old
    else:
        return "unsupported", None, "unsupported_command"

    applied = [e for e in delta if e.get("outcome") == "applied"]
    matched = [e for e in applied if match(e)]
    if evidence_kind == "draft_delta" and effect and not unchanged and not applied:
        return "applied_exact", "accept", "isolated_exact_draft_delta"
    if len(matched) == 1 and len(applied) == 1 and effect:
        return "applied_exact", "accept", "single_matching_app_event_and_exact_effect"
    if applied:
        # Duplicate, wrong or partial effects cannot be safely replayed.
        return "wrong_or_partial_effect", None, "applied_event_mismatch_or_multiple"
    if unchanged and not effect:
        return "not_applied", "retry", "settled_unchanged_no_applied_event"
    if unchanged and effect:
        return "censored", None, "goal_already_true_no_causal_event"
    return "partial_or_unknown", None, "state_changed_without_matching_event"


def validate_record(row: dict, capture_root=None):
    rid = group_id(row)
    require(row.get("capture_backend") == "owned_hwnd_printwindow", "unapproved_capture_backend")
    for k in ("command", "before", "after", "dispatch", "oracle"):
        require(isinstance(row.get(k), dict), "missing_" + k)
    cmd, before, after, d, oracle = (row[k] for k in ("command", "before", "after", "dispatch", "oracle"))
    require(type(cmd.get("epoch")) is int and cmd["epoch"] >= 0, "missing_command_epoch")
    require(isinstance(cmd.get("kind"), str) and isinstance(cmd.get("target"), str) and isinstance(cmd.get("expected"), dict),
            "missing_conditional_command")
    require(set(cmd["expected"]) <= {"app", "text", "phase", "percent", "tolerance", "toggle_value",
                                      "page", "calc_value", "calc_expr"}, "unrecognized_expected_payload")
    coordinates = {}
    for k in ("xy", "end_xy"):
        if cmd.get(k) is not None:
            point = cmd[k]
            require(isinstance(point, (tuple, list)) and len(point) == 2, "invalid_" + k)
            x, y = finite_num(point[0], k + "_x"), finite_num(point[1], k + "_y")
            require(0 <= x < 960 and 0 <= y < 600, "out_of_arena_" + k)
            coordinates[k] = [x, y]
    for k in REQUIRED_FLAGS:
        require(type(d.get(k)) is bool, "missing_dispatch_" + k)
    require(isinstance(d.get("input_events"), list), "missing_actual_input_events")
    if d["paused_by_user"] or d["safety_blocked"] or d["interrupted"] or not d["dispatched"]:
        return {"id": rid, "excluded": "blocked_or_interrupted_or_no_dispatch",
                "action_kind": cmd["kind"], "accepted_events": 0}
    require(oracle.get("isolated_window") is True, "missing_owned_oracle_attestation")
    require(type(oracle.get("settled")) is bool and isinstance(oracle.get("before"), dict)
            and isinstance(oracle.get("after"), dict) and isinstance(oracle.get("event_delta"), list),
            "missing_per_action_oracle")
    require(all(isinstance(e, dict) and isinstance(e.get("kind"), str) for e in oracle["event_delta"]),
            "invalid_oracle_event_delta")
    old_log, new_log = oracle["before"].get("event_log"), oracle["after"].get("event_log")
    if isinstance(old_log, list) and isinstance(new_log, list):
        require(new_log[:len(old_log)] == old_log and new_log[len(old_log):] == oracle["event_delta"],
                "oracle_event_delta_not_exact_suffix")
    else:
        old_n, new_n = oracle.get("before_event_count"), oracle.get("after_event_count")
        require(type(old_n) is int and type(new_n) is int and old_n >= 0 and
                new_n - old_n == len(oracle["event_delta"])
                and oracle.get("event_delta_verified") is True,
                "missing_event_delta_provenance")
    returned = finite_num(d.get("returned_ms"), "dispatch_return")
    event_times, press_times = [], []
    for e in d["input_events"]:
        require(isinstance(e, dict) and type(e.get("count")) is int and e["count"] >= 0,
                "invalid_input_event_count")
        if e.get("cleanup") or e.get("release_only") or e["count"] == 0:
            continue
        at = finite_num(e.get("at"), "accepted_input_time")
        issued = finite_num(e.get("issued_at"), "issued_input_time")
        require(issued <= at <= returned, "input_outside_dispatch")
        event_times.append((issued, at))
        if e.get("type") in PRESS_TYPES:
            press_times.append(at)
    require(bool(press_times), "no_accepted_semantic_press")
    first_issue = min(t[0] for t in event_times)
    bs, be = verify_frame(before, "before")
    ass, ae = verify_frame(after, "after")
    require(be < first_issue and returned < ass and after["seq"] > before["seq"]
            and after["frame_id"] != before["frame_id"], "noncausal_capture_order")
    require(after.get("cached") is False and after.get("prediction_source_seq") == after["seq"]
            and abs(finite_num(after.get("prediction_source_start_ms"), "prediction_source_start") - ass) < 0.001,
            "stale_or_unverified_post_encoding")
    btime = finite_num(oracle.get("before_sample_ms"), "oracle_before_sample")
    atime = finite_num(oracle.get("after_sample_ms"), "oracle_after_sample")
    require(bs <= btime < first_issue and ae <= atime, "oracle_sampling_out_of_order")
    effect, verdict, evidence = classify(row)
    paths = safe_rgb_ref(before, capture_root), safe_rgb_ref(after, capture_root)
    # Store only these explicit policy fields, excluding oracle, labels, and predictions.
    inp = {"id": rid, "command": {**{k: cmd[k] for k in ("epoch", "kind", "target", "expected")}, **coordinates},
           "before": {"frame_id": before["frame_id"], "seq": before["seq"], "rgb_relpath": paths[0]},
           "after": {"frame_id": after["frame_id"], "seq": after["seq"], "rgb_relpath": paths[1]},
           "before_rgb": paths[0], "after_rgb": paths[1]}
    # Do not treat a retry-but-already-partial action as a retry target.
    effect_trainable = bool(paths[0] and paths[1] and effect in
                            ("applied_exact", "not_applied", "wrong_or_partial_effect", "pending", "blocked_modal"))
    return {"id": rid, "effect": effect, "verifier_verdict": verdict, "evidence": evidence,
            "action_kind": cmd["kind"], "accepted_events": len(event_times),
            "first_issue": first_issue, "oracle_after_sample": atime,
            "model_input": inp, "visual_trainable": effect_trainable}


def strict_components(records):
    """Connected grouping: no run/layout/font/seed FAMILY crosses a true holdout."""
    ids = list(range(len(records)))
    seen = {}
    def root(i):
        while ids[i] != i:
            ids[i] = ids[ids[i]]
            i = ids[i]
        return i
    for i, record in enumerate(records):
        for k in GROUP_FIELDS:
            key = k, str(record[k])
            if key in seen:
                ids[root(i)] = root(seen[key])
            else:
                seen[key] = i
    groups = defaultdict(list)
    for i in range(len(records)):
        groups[root(i)].append(i)
    # deterministic by membership, invariant to input order
    return sorted(groups.values(), key=lambda ix: min(group_id(records[i]) for i in ix))


def partition(records):
    if not records:
        return {}, {"status": "no_eligible_records"}
    groups = strict_components(records)
    if len(groups) < 3:
        return {}, {"status": "insufficient_disjoint_components", "components": len(groups),
                    "reason": "Require independent train, validation, holdout across run/layout/font/seed families"}
    groups.sort(key=lambda ix: (-len(ix), min(group_id(records[i]) for i in ix)))
    by_group, counts = {}, Counter()
    need = ["train", "validation", "holdout"]
    for ix in groups:
        split = need.pop(0) if need else min(("train", "validation", "holdout"),
                                             key=lambda name: counts[name] / {"train": .70, "validation": .15, "holdout": .15}[name])
        for i in ix:
            by_group[group_id(records[i])] = split
        counts[split] += len(ix)
    return by_group, {"status": "split", "components": len(groups), "counts": dict(counts)}


def audit(rows, capture_root=None):
    excluded, effects, verdicts, by_action, eligible = Counter(), Counter(), Counter(), defaultdict(Counter), []
    episodes, keys = defaultdict(list), set()
    all_boundaries, all_metadata, ambiguous_episodes = defaultdict(list), defaultdict(set), set()
    for row in rows:
        try:
            rid = group_id(row)
            eid = (str(row["run_id"]), str(row["episode_id"]))
            if rid in keys:
                ambiguous_episodes.add(eid)
                raise InvalidRecord("duplicate_action_id")
            keys.add(rid)
            all_metadata[eid].add(tuple(str(row[k]) for k in GROUP_FIELDS))
            evs = row.get("dispatch", {}).get("input_events")
            if not isinstance(evs, list):
                # A subsequent action without event provenance might already have changed the scene.
                all_boundaries[eid].append((row["ordinal"], None))
            else:
                issued_times = []
                unknown = False
                for event in evs:
                    if not isinstance(event, dict):
                        unknown = True
                        continue
                    if event.get("cleanup") or event.get("release_only") or event.get("count") == 0:
                        continue
                    try:
                        require(type(event.get("count")) is int and event["count"] > 0,
                                "invalid_event_count")
                        issued_times.append(finite_num(event.get("issued_at"), "input_issued"))
                    except InvalidRecord:
                        unknown = True
                if unknown or issued_times:
                    all_boundaries[eid].append((row["ordinal"], None if unknown else min(issued_times)))
            result = validate_record(row, capture_root)
            if result.get("excluded"):
                excluded[result["excluded"]] += 1
                continue
            episodes[(str(row["run_id"]), str(row["episode_id"]))].append((row, result))
        except (InvalidRecord, TypeError, KeyError, AttributeError) as exc:
            # Invalid shapes only; no raw record or text/paths printed.
            excluded[str(exc) if isinstance(exc, InvalidRecord) else "malformed_record"] += 1

    for eid, episode in episodes.items():
        episode.sort(key=lambda p: p[0]["ordinal"])
        if len(all_metadata[eid]) != 1 or eid in ambiguous_episodes:
            excluded["episode_group_metadata_conflict"] += len(episode)
            continue
        for row, result in episode:
            # Consider even interrupted/blocked/malformed later actions with
            # accepted inputs. Do not label a prior effect after one of them.
            later = [t for n, t in all_boundaries[eid] if n > row["ordinal"]]
            if any(t is None or result["oracle_after_sample"] >= t for t in later):
                excluded["overlap_or_unknown_next_action"] += 1
                continue
            eligible.append((row, result))
            effects[result["effect"]] += 1
            verdicts[result["verifier_verdict"] or "not_a_retry_instruction"] += 1
            by_action[result["action_kind"]][result["effect"]] += 1

    visually_eligible = [(r, x) for r, x in eligible if x["visual_trainable"]]
    assignment, split_info = partition([r for r, _ in visually_eligible])
    inputs, labels = [], []
    for r, x in visually_eligible:
        if x["id"] not in assignment:
            continue
        sp = assignment[x["id"]]
        inp = dict(x["model_input"], split=sp)
        inputs.append(inp)
        labels.append({"id": x["id"], "split": sp, "effect": x["effect"],
                       "verifier_verdict": x["verifier_verdict"], "evidence": x["evidence"],
                       "accepted_events": x["accepted_events"],
                       "group": {k: str(r[k]) for k in GROUP_FIELDS + ("episode_id",)},
                       "ordinal": r["ordinal"]})
    report = {"schema_version": SCHEMA_VERSION, "records": len(rows),
              "causally_checked": len(eligible), "excluded": dict(excluded),
              "effect_counts": dict(effects), "verdict_counts": dict(verdicts),
              "effects_by_action": {k: dict(v) for k, v in by_action.items()},
              "visual_trainable_before_split": len(visually_eligible),
              "disjoint_group_split": split_info,
              "exported_pairs": len(inputs),
              "scope": "owned test fixture per-action provenance only; no arbitrary desktop coverage"}
    return report, inputs, labels


def read_rows(path):
    rows = []
    with path.open("r", encoding="utf-8-sig") as f:
        for line in f:
            if line.strip():
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise ValueError("Each JSONL record must be an object")
                rows.append(value)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path, help="owned-window causal JSONL")
    parser.add_argument("--capture-root", type=Path, help="directory containing relative RGB references")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--export-dir", type=Path)
    args = parser.parse_args()
    report, features, labels = audit(read_rows(args.input), args.capture_root or args.input.parent)
    text = json.dumps(report, indent=2)
    print(text)
    if args.report:
        args.report.write_text(text + "\n", encoding="utf-8")
    if args.export_dir and features:
        args.export_dir.mkdir(parents=True, exist_ok=True)
        for name, rows in (("model_inputs.jsonl", features), ("labels.jsonl", labels)):
            with (args.export_dir / name).open("x", encoding="utf-8") as f:
                for row in rows:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
