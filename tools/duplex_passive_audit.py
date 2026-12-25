"""Independent read-only audit of owned single-window passive localization records.

No GUI, capture, motor input, torch, or GPU. Reads atomically acknowledged NPZ
records in the versioned native_singlewindow_passive_v1 directory only. Verifies
header witness directly from retained owned-window pixels, canonical oracle,
label arrays, frame bytes, timing and split provenance. Does not score a model
or infer any causal action/receipt label.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path, PurePosixPath
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from openskydive.duplex import (TARGETS, TARGET_INDEX, STATES, FOREGROUND_APPS)

DOMAIN = "native_singlewindow_passive_v1"
BACKEND = "owned_hwnd_printwindow"
INPUT_BACKEND = "passive_only_no_input"
CROP = [0, 24, 960, 624]  # xyxy on complete owned HWND, not desktop
KEYS = ("target_present", "target_xy", "target_boxes", "state_idx", "foreground_idx")
NAV_TARGETS = tuple(t for t in TARGETS if t.startswith("app_")) + (
    "page_flip", "slider_start", "slider_end", "slider_knob", "modal_dismiss")


class InvalidPassiveRecord(ValueError):
    pass


def need(ok, reason):
    if not ok:
        raise InvalidPassiveRecord(reason)


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode("utf-8")


def digest(data):
    return sha256(data).hexdigest()


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_marker(header):
    """Independent decoder: inspect every one of the 64 inner RGB pixels per cell."""
    need(header.shape == (24, 960, 3) and header.dtype == np.uint8,
         "missing_or_invalid_visual_witness_pixels")
    colors = ((224, 32, 176), (24, 232, 208))
    bits = []
    for cell in range(48):
        patch = header[8:16, cell * 20 + 6:cell * 20 + 14, :].astype(np.int16)
        hits = [bool(np.all(np.abs(patch - np.asarray(c, dtype=np.int16)) <= 24)) for c in colors]
        need(sum(hits) == 1, "unreadable_visual_witness_cell")
        bits.append("1" if hits[1] else "0")
    code = f"{int(''.join(bits), 2):012x}"
    need(code[:2] == "d3", "wrong_visual_witness_magic")
    return code


def safe_record_path(root, frame_ref, generation):
    need(isinstance(frame_ref, str) and frame_ref == f"frames/generation-{generation:05d}.npz",
         "noncanonical_frame_reference")
    rel = PurePosixPath(frame_ref)
    need(not rel.is_absolute() and ".." not in rel.parts and not "\\" in frame_ref,
         "unsafe_frame_reference")
    r = root.resolve()
    p = (r / Path(*rel.parts)).resolve()
    need(p.is_relative_to(r) and p.is_file(), "missing_or_external_frame")
    return p


def expected_arrays(oracle):
    """Recompute canonical *content-space* labels independently of writer."""
    n = len(TARGETS)
    need(oracle.get("content_size") == [960, 600], "oracle_not_content_coordinates")
    targets = oracle.get("targets")
    need(isinstance(targets, list) and targets, "missing_oracle_targets")
    present = np.zeros(n, dtype=np.bool_)
    xy = np.full((n, 2), -1., dtype=np.float32)
    boxes = np.zeros((n, 4), dtype=np.float32)
    previous = -1
    for t in targets:
        need(isinstance(t, dict) and t.get("name") in TARGET_INDEX, "unknown_oracle_target")
        index = TARGET_INDEX[t["name"]]
        need(index > previous, "noncanonical_or_duplicate_oracle_target")
        previous = index
        box = t.get("xyxy")
        need(isinstance(box, list) and len(box) == 4 and all(finite(x) for x in box),
             "invalid_oracle_box")
        x0, y0, x1, y1 = map(float, box)
        need(0 <= x0 < x1 <= 960 and 0 <= y0 < y1 <= 600, "oracle_box_outside_content")
        present[index] = True
        boxes[index] = box
        xy[index] = ((x0 + x1) / 2, (y0 + y1) / 2)
    need(oracle.get("state") in STATES and oracle.get("app") in FOREGROUND_APPS,
         "invalid_oracle_app_state")
    return {"target_present": present, "target_xy": xy, "target_boxes": boxes,
            "state_idx": np.asarray(STATES.index(oracle["state"]), dtype=np.int64),
            "foreground_idx": np.asarray(FOREGROUND_APPS.index(oracle["app"]), dtype=np.int64)}


def validate_entry(root, entry, plan_specs, crop, context):
    need(crop == CROP, "unrecognized_coordinate_transform")
    need(isinstance(entry, dict), "invalid_accepted_record")
    g = entry.get("generation")
    need(type(g) is int and 0 < g <= len(plan_specs), "generation_outside_plan")
    need(all(entry.get(k) == g for k in ("before_generation", "after_generation")),
         "mismatched_ack_generation")
    spec, oracle = entry.get("spec"), entry.get("oracle")
    need(isinstance(spec, dict) and isinstance(oracle, dict), "missing_immutable_spec_oracle")
    need(spec == plan_specs[g - 1], "ready_scene_not_planned_generation")
    need(all(spec.get(k) == oracle.get(k) for k in
             ("scene_id", "app", "state", "page", "layout_family", "font_family")),
         "oracle_does_not_match_ready_scene")
    need(spec.get("split") in ("train", "val") and type(spec.get("seed")) is int
         and all(isinstance(spec.get(k), str) and spec[k] for k in
                 ("scene_id", "layout_family", "font_family")), "invalid_spec_grouping")
    lab = expected_arrays(oracle)
    scene_sha = digest(canonical({"spec": spec, "oracle": oracle}))
    marker = "d3" + f"{g:04x}" + scene_sha[:6]
    need(entry.get("scene_digest") == scene_sha, "scene_digest_mismatch")
    need(entry.get("witness_hex") == marker, "metadata_witness_mismatch")
    times = (entry.get("ready_at"), entry.get("capture_start"), entry.get("capture_end"),
             entry.get("persisted_at"), entry.get("accepted_at"), entry.get("deadline"))
    need(all(finite(t) for t in times) and times[0] <= times[1] < times[2] <= times[3]
         <= times[4] < times[5], "late_or_out_of_order_capture")
    p = safe_record_path(root, entry.get("frame_ref"), g)
    file_sha = digest(p.read_bytes())
    need(entry.get("file_sha256") == file_sha, "frame_file_hash_mismatch")
    with np.load(p, allow_pickle=False) as data:
        need(all(k in data.files for k in KEYS + ("rgb", "witness_rgb", "meta")),
             "incomplete_npz_record")
        rgb = data["rgb"]
        need(rgb.shape == (600, 960, 3) and rgb.dtype == np.uint8 and np.any(rgb),
             "invalid_content_raster")
        rgb_sha = digest(np.ascontiguousarray(rgb).tobytes())
        need(entry.get("rgb_sha256") == rgb_sha, "raw_rgb_hash_mismatch")
        decoded = read_marker(data["witness_rgb"])
        need(decoded == marker, "captured_visual_witness_mismatch")
        # Stored labels must be bit-exact to immutable oracle geometry/midpoints.
        for k, expected in lab.items():
            actual = data[k]
            need(actual.dtype == expected.dtype and actual.shape == expected.shape
                 and np.array_equal(actual, expected), "npz_label_differs_from_oracle_" + k)
        label_sha = digest(b"".join(np.ascontiguousarray(lab[k]).tobytes() for k in KEYS))
        m = json.loads(str(data["meta"].item()))
        need(isinstance(m, dict), "invalid_npz_metadata")
        # Exact metadata shape is checked against independently verified values;
        # metadata is never substituted for actual pixels when decoding witness.
        identity = {"generation": g, "scene_digest": scene_sha, "witness_hex": marker,
                    "spec": spec, "oracle": oracle}
        identity.update({"rgb_sha256":rgb_sha, "capture_start":entry["capture_start"],
                         "capture_end":entry["capture_end"], "ready_at":entry["ready_at"],
                         "deadline":entry["deadline"], **context})
        for key, value in identity.items():
            need(m.get(key) == value, "npz_metadata_conflict_" + key)
        return {"generation": g, "spec": spec, "rgb_sha256": rgb_sha,
                "label_sha256": label_sha, "visible_targets": [t for t, q in zip(TARGETS, lab["target_present"]) if q],
                "valid_boxes": [t for t, q in zip(TARGETS, lab["target_present"]) if q],
                "times": times, "frame_ref": entry["frame_ref"]}


def coverage(rows):
    apps = Counter(r["spec"]["app"] for r in rows)
    state = Counter(r["spec"]["state"] for r in rows)
    visible = Counter(t for r in rows for t in r["visible_targets"])
    boxes = Counter(t for r in rows for t in r["valid_boxes"])
    return {"unique_records": len(rows),
            "present_targets": {t: visible[t] for t in TARGETS},
            "valid_target_boxes": {t: boxes[t] for t in TARGETS},
            "absent_targets": {t: len(rows)-visible[t] for t in TARGETS},
            "active_app_counts": dict(apps), "state_counts": dict(state),
            "missing_apps": [a for a in FOREGROUND_APPS if not apps[a]],
            "missing_navigation_targets": [t for t in NAV_TARGETS if not visible[t]]}


def audit(root, manifest, plan):
    """Return report; invalid frame records are never counted as accepted evidence."""
    need(manifest.get("domain") == DOMAIN and manifest.get("capture_backend") == BACKEND
         and manifest.get("input_backend") == INPUT_BACKEND, "wrong_capture_domain_or_backend")
    need(plan.get("domain") == DOMAIN, "wrong_plan_domain")
    context = {k:manifest.get(k) for k in ("schema_version","run_id","domain","capture_backend",
                "input_backend","coordinate_transform","pair_provenance","causal_transition_pairs","receipt_pairs")}
    need(context["schema_version"] == 1 and isinstance(context["run_id"], str) and context["run_id"]
         and context["pair_provenance"] == "none_passive_localization"
         and type(context["causal_transition_pairs"]) is int and context["causal_transition_pairs"] == 0
         and type(context["receipt_pairs"]) is int and context["receipt_pairs"] == 0
         and all(plan.get(k) == v for k,v in context.items()), "inconsistent_capture_context_or_pair_provenance")
    transform = manifest.get("coordinate_transform")
    need(isinstance(transform, dict) and transform == plan.get("coordinate_transform")
         and transform.get("full_hwnd_size") == [960, 624] and
         transform.get("crop_xyxy") == CROP and transform.get("content_size") == [960, 600],
         "unrecognized_coordinate_transform")
    crop = transform["crop_xyxy"]
    specs = plan.get("scenes")
    need(isinstance(specs, list) and 1 <= len(specs) <= 512 and all(isinstance(s, dict) for s in specs),
         "missing_planned_scenes")
    need(len({s.get("seed") for s in specs}) == len(specs)
         and len({s.get("scene_id") for s in specs}) == len(specs), "duplicate_planned_scene_or_seed")
    need(manifest.get("planned_count") == len(specs), "planned_count_mismatch")
    accepted = manifest.get("accepted_frames")
    need(isinstance(accepted, list) and type(manifest.get("complete")) is bool, "missing_final_acceptance_manifest")
    faults = Counter()
    if manifest.get("accepted_count") != len(accepted):
        faults["accepted_count_mismatch"] += 1
    if any(manifest.get(s+"_frames") != sum(r.get("spec", {}).get("split") == s for r in accepted
                                           if isinstance(r,dict)) for s in ("train","val")):
        faults["split_count_mismatch"] += 1
    if manifest.get("worker_still_live_at_shutdown") is not False:
        faults["shutdown_not_cleanly_attested"] += 1
    events = manifest.get("events")
    if not isinstance(events,list) or not all(isinstance(e,dict) and type(e.get("generation")) is int
            and finite(e.get("at")) and isinstance(e.get("kind"),str) for e in events):
        faults["missing_fsm_event_history"] += 1
        events = []
    elif any(b["at"] < a["at"] for a,b in zip(events,events[1:])):
        faults["nonmonotonic_fsm_history"] += 1
    if manifest["complete"] and (not events or events[-1]["kind"] != "complete"
                                    or any(e["kind"] == "abort" for e in events)):
        faults["missing_clean_fsm_completion"] += 1
    valid = []
    seen_generations = set()
    last_accepted_at = -float("inf")
    declared_refs = set()
    for i, entry in enumerate(accepted):
        try:
            if isinstance(entry, dict):
                ref = entry.get("frame_ref")
                if isinstance(ref, str):
                    declared_refs.add(ref)
            r = validate_entry(root, entry, specs, crop, context)
            g = r["generation"]
            evidence_kinds = ("render_applied","witness_rendered","ready_published","ack_accepted")
            ev_times = []
            for k in evidence_kinds:
                candidates = [e["at"] for e in events if e["generation"] == g and e["kind"] == k]
                need(len(candidates) == 1, "missing_or_duplicate_fsm_generation_event")
                ev_times.append(candidates[0])
            need(ev_times == sorted(ev_times) and ev_times[1] <= r["times"][0] <= ev_times[2]
                 <= ev_times[3] and r["times"][4] <= ev_times[3] < r["times"][5],
                 "fsm_event_time_conflict")
            need(g not in seen_generations and g == i + 1, "duplicate_or_nonprefix_generation")
            need(r["times"][0] > last_accepted_at, "overlapping_or_late_ready_generation")
            last_accepted_at = r["times"][4]
            seen_generations.add(g)
            valid.append(r)
        except (InvalidPassiveRecord, ValueError, TypeError, KeyError, AttributeError, OSError) as exc:
            faults[str(exc) if isinstance(exc, InvalidPassiveRecord) else "malformed_frame_record"] += 1
    if manifest["complete"] and len(accepted) != len(specs):
        faults["complete_manifest_count_mismatch"] += 1
    if len(valid) != len(accepted):
        faults["invalid_committed_records"] += len(accepted)-len(valid)
    by_hash = defaultdict(list)
    for r in valid:
        by_hash[r["rgb_sha256"]].append(r)
    unique, dup_same, dup_conflict, cross_split_dups = [], 0, 0, 0
    for rows in by_hash.values():
        if len({r["label_sha256"] for r in rows}) != 1:
            dup_conflict += len(rows)
            continue
        if len({r["spec"]["split"] for r in rows}) > 1:
            cross_split_dups += len(rows)
            continue
        unique.append(rows[0])
        dup_same += len(rows)-1
    if dup_conflict:
        faults["identical_rgb_conflicting_labels"] += dup_conflict
    if cross_split_dups:
        faults["identical_rgb_cross_split"] += cross_split_dups
    groups = {s: [r for r in unique if r["spec"]["split"] == s] for s in ("train", "val")}
    overlaps = {}
    for axis in ("seed", "layout_family", "font_family", "scene_id"):
        values = {s: {r["spec"][axis] for r in groups[s]} for s in groups}
        overlaps[axis] = len(values["train"] & values["val"])
        if overlaps[axis]:
            faults["split_overlap_" + axis] += overlaps[axis]
    plan_counts = Counter(s["split"] for s in specs)
    all_refs = {p.relative_to(root).as_posix() for p in (root/"frames").glob("*.npz") if p.is_file()}
    orphan = all_refs - declared_refs
    if orphan:
        faults["unacknowledged_orphan_frames"] += len(orphan)
    return {"domain": DOMAIN, "backend": BACKEND, "input_backend": INPUT_BACKEND,
            "scope": "passive localization only; zero causal action/receipt labels; no arbitrary desktop coverage",
            "planned": dict(plan_counts), "manifest_complete": manifest["complete"],
            "declared_accepted_records": len(accepted), "verified_atomic_records": len(valid),
            "unique_eligible_records": len(unique), "identical_same_split_duplicates_removed": dup_same,
            "identical_conflicting_label_rows_excluded": dup_conflict,
            "identical_cross_split_rows_excluded": cross_split_dups,
            "faults": dict(faults), "orphan_frame_count": len(orphan),
            "group_overlap_counts": overlaps,
            "within_run_only": True, "run_disjoint_holdout": False,
            "seed_family_holdout": "not_declared; exact seed IDs audited only",
            "generation_before_after_scope": "frozen one-slot protocol; not separate visual observations",
            "within_native_domain_disjoint_layout_font_seed": not any(overlaps.values()) and all(groups.values()),
            "coverage": {s: coverage(groups[s]) for s in groups},
            "strict_complete_provenance": bool(manifest["complete"] and not faults and all(groups.values())),
            "strict_complete_for_localization": bool(manifest["complete"] and not faults and all(groups.values())),
            "meets_minimum_candidate_training_coverage": all(
                len(groups[s]) >= 8 and not coverage(groups[s])["missing_apps"] and
                not coverage(groups[s])["missing_navigation_targets"] for s in groups),
            "causal_action_pairs": 0, "causal_receipt_pairs": 0}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, type=Path)
    p.add_argument("--manifest", default="manifest.json")
    p.add_argument("--plan", default="planned_manifest.json")
    p.add_argument("--report", type=Path)
    a = p.parse_args()
    try:
        result = audit(a.dataset, read_json(a.dataset/a.manifest), read_json(a.dataset/a.plan))
    except (InvalidPassiveRecord, OSError, ValueError, TypeError, KeyError) as exc:
        result = {"domain": DOMAIN, "status": "not_verified", "faults": {str(exc): 1}}
    text = json.dumps(result, indent=2, ensure_ascii=False)
    print(text)
    if a.report:
        a.report.write_text(text + "\n", encoding="utf-8")
    return 0 if result.get("strict_complete_for_localization") else 1


if __name__ == "__main__":
    raise SystemExit(main())
