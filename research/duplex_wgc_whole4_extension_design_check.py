"""Metadata-only draft checker. Not an acquisition, aggregate, or training API."""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from duplex_shard_plan import collect_history, render_signature, planned_coverage, _as_spec
from duplex_calibration_only_plan import make_calibration_plan

BASE = "wgc-whole4-candidate-v1"
FAILED = BASE + "-train-02"
REPLACEMENT = "wgc-whole4-extension-v1-train-07"
REGISTRY = "f0b66211ec85ae88c4d1b4cdbe5c2d22ed84505ee5ae8e888a6c69795777ed59"
SOURCE = "d47949ef859e0ef6fd5755bccf756e8fe15c489d91427dd6b6049009715e03e7"
HELPER = "75093dea61bd0bb98ec5b0a2471de065e7d8eebec42eb3c97a51585145982029"
FAILED_MANIFEST = "68f665dce136482b4587ef0dbfb39b468481c49a1425ddc8febd3fb38081190c"
FAILED_LOG = "d1d8ef76fa510b9967384cd49c54b15d359bacbe891926ed65b2fcbe16438148"
NEW_SPEC = "df9a68a7ae28fa40c611d343dbfe70d61fa78206157ebcef6cd9b82f5e72c917"
CAL_RUNS = "73310b92153b191a1ef1d51fdee5e20cd2e8b51ef7ba454e509e86fc51259511"
ZERO_FIELDS = ("replacement_actual_rgb_records", "candidate_index_records", "training_eligible_records", "causal_action_pairs", "causal_receipt_pairs")
FALSE_FIELDS = ("training_admitted", "native_acquisition_authorized", "training_authorized", "runtime_release")


def need(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(raw):
    return sha256(raw).hexdigest()


def canonical(o):
    return json.dumps(o, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def strict_pairs(pairs):
    result = {}
    for k, v in pairs:
        need(k not in result, "duplicate_json_key")
        result[k] = v
    return result


def load(path):
    return json.loads(path.read_bytes(), object_pairs_hook=strict_pairs)


def file_sha(path):
    return digest(path.read_bytes())


def validate_metadata(draft, registry, history, calibration):
    need(draft["schema"] == "duplex_wgc_p2_whole_run_registry_extension_design_draft_v1"
         and draft["status"] == "metadata_only_experimental_not_preregistered_not_executable", "draft_scope")
    need(all(draft[k] is False for k in FALSE_FIELDS) and all(type(draft[k]) is int and draft[k] == 0 for k in ZERO_FIELDS), "unexpected_authority")
    need(draft["parent"]["registry_canonical_sha256"] == REGISTRY == digest(canonical(registry))
         and draft["parent"]["source_canonical_sha256"] == SOURCE and draft["parent"]["helper_sha256"] == HELPER
         and draft["parent"]["v1_aggregate_must_remain_failed"] is True, "parent_identity")
    need(draft["failed_slot"] == FAILED, "wrong_failed_slot")
    policy = {"maximum_new_replacements":1, "alternatives":[], "no_original_slot_retry":True,
              "any_further_failure_or_duplicate_terminal":True, "conditional_on_separate_review":True}
    compatibility = {"status":"pending_not_proven", "new_acquisition_registry_sha256":None,
                     "new_source_bundle_sha256":None,"new_helper_sha256":None,"external_preregistration_sha256":None,
                     "original_source_snapshot_required":True,"per_lineage_independent_audit_required":True}
    need(draft["replacement_policy"] == policy and draft["compatibility"] == compatibility, "fallback_or_unproved_pooling")
    attempts = draft["attempt_snapshot"]
    need([a["shard_id"] for a in attempts] == [BASE+"-train-01", BASE+"-val-01", FAILED]
         and [a["accepted"] for a in attempts] == [4, 4, 0] and attempts[-1]["result"] == "terminal_consumed_zero_rejected"
         and attempts[-1]["manifest_sha256"] == FAILED_MANIFEST and attempts[-1]["supervisor_sha256"] == FAILED_LOG,
         "failure_not_immutable")
    shards = registry["shards"]
    new = draft["single_replacement_spec"]
    need(digest(canonical(new)) == NEW_SPEC == draft["replacement_spec_canonical_sha256"]
         and new["shard_id"] == REPLACEMENT and new["run_id"] == REPLACEMENT + "-run" and new["fold"] == "train",
         "replacement_not_frozen")
    need([s["seed"] for s in new["scenes"]] == list(range(960100,960104))
         and [s["scene_id"] for s in new["scenes"]] == [f"{REPLACEMENT}-s{i}" for i in range(960100,960104)], "replacement_seed_or_scene")
    expected_slots = [{"logical_slot":s["shard_id"],"actual_shard_id":REPLACEMENT if s["shard_id"] == FAILED else s["shard_id"],
                       "fold":s["fold"],"lineage":"future_extension_unbound" if s["shard_id"] == FAILED else "v1_immutable"} for s in shards]
    need(draft["immutable_logical_slots"] == expected_slots and len(expected_slots) == 12
         and len({s["actual_shard_id"] for s in expected_slots}) == 12, "logical_slot_cherry_pick")
    expected_order = [REPLACEMENT if (n==2 and f=="train") else f"{BASE}-{f}-{n:02d}" for n in range(2,7) for f in ("train","val")]
    need(draft["proposed_future_attempt_order"] == expected_order, "attempt_order_changed")
    old = next(s for s in shards if s["shard_id"] == FAILED)
    for a, b in zip(old["scenes"], new["scenes"], strict=True):
        need(all(a[k] == b[k] for k in ("app","state","page","slider_value","toggles","split")),"lost_composition_changed")
    all_specs = [_as_spec(s) for sh in shards for s in sh["scenes"]]
    new_specs = [_as_spec(s) for s in new["scenes"]]
    old_seeds = {s.seed for s in all_specs}
    old_ids = {s.scene_id.casefold() for s in all_specs}
    sigs = {render_signature(s) for s in all_specs} | set(history.render_signatures)
    cal_scenes = [s for sh in calibration["run_designs"] for s in sh["scene_designs"]]
    need(calibration["run_designs_sha256"] == CAL_RUNS == draft["history_exclusion"]["calibration_only_run_designs_sha256"], "calibration_design_drift")
    sigs |= {s["projected_render_signature"] for s in cal_scenes}
    old_seeds |= {s["seed"] for s in cal_scenes}
    old_ids |= {s["scene_id"].casefold() for s in cal_scenes}
    new_sigs = []
    for s in new_specs:
        sig = render_signature(s)
        need(not history.blocked_seed(s.seed) and s.seed not in old_seeds and s.scene_id.casefold() not in old_ids
             and s.scene_id.casefold() not in {i.casefold() for i in history.scene_ids} and sig not in sigs, "historical_or_calibration_replay")
        sigs.add(sig); new_sigs.append(sig)
    need(new_sigs == draft["history_exclusion"]["projected_render_signatures"], "projection_digest_changed")
    union = [new if s["shard_id"] == FAILED else s for s in shards]
    need(Counter(s["fold"] for s in union) == {"train":6,"val":6},"whole_run_fold_balance")
    specs = {f:[_as_spec(s) for sh in union if sh["fold"] == f for s in sh["scenes"]] for f in ("train","val")}
    for k in ("layout_family", "font_family"):
        need(not ({getattr(s,k).casefold() for s in specs["train"]} & {getattr(s,k).casefold() for s in specs["val"]}), "cross_fold_family_overlap")
    need(all(len(v) == 24 for v in specs.values()) and len({s.seed for v in specs.values() for s in v}) == 48
         and len({render_signature(s) for v in specs.values() for s in v}) == 48, "union_unique_scene_projection")
    report = planned_coverage(union)
    need(all(report[f]["all_36_planned_coverage_pass"] is True and report[f]["projected_unique_crops"] == 24 for f in specs), "projected_coverage_failed")
    required = draft["future_aggregate_requirements"]
    need(required == {"complete_independent_pass_runs":12,"train_runs":6,"val_runs":6,"train_unique_frames":24,"val_unique_frames":24,
                      "expected_targets":36,"all_36_coverage_policy":registry["coverage_policy"],"whole_run_no_salvage":True,"all_original_records_keep_original_registry_and_source":True}, "aggregate_floor_changed")
    return report


def inspect_parent_snapshot(parent, draft):
    binding_dir = parent / "research/duplex_wgc_p2_whole4_binding_v1"
    bp = draft["parent"]
    for name, key in (("registry.json","registry_raw_sha256"),("source_bundle.json","source_raw_sha256"),("binding_report.json","binding_raw_sha256")):
        need(file_sha(binding_dir/name) == bp[key], "raw_parent_binding_changed")
    registry = load(binding_dir/"registry.json"); bundle = load(binding_dir/"source_bundle.json"); binding = load(binding_dir/"binding_report.json")
    need(digest(canonical(registry)) == REGISTRY and digest(canonical(bundle)) == SOURCE and len(bundle["source_sha256"]) == 24, "parent_source_registry_pin")
    design_checkout_mismatches = []
    for rel, sha in bundle["source_sha256"].items():
        need(file_sha(parent/rel) == sha,"original_source_snapshot_not_exact_base")
        if file_sha(ROOT/rel) != sha: design_checkout_mismatches.append(rel)
    need(file_sha(parent/binding["helper_relative_ref"]) == HELPER, "parent_helper_changed")
    for p in binding["capture_plans"]:
        need(file_sha(binding_dir/p["plan_ref"]) == p["capture_plan_sha256"], "raw_parent_plan_changed")
    output = parent/binding["capture_output_root"]
    attempts = draft["attempt_snapshot"]
    expected_entries = {a["shard_id"] + suffix for a in attempts for suffix in ("", ".supervisor.log")}
    need({p.name for p in output.iterdir()} == expected_entries, "new_missing_or_hidden_attempt")
    for a in attempts:
        sid = a["shard_id"]; run = output/sid; sup = output/(sid+".supervisor.log")
        need(file_sha(sup) == a["supervisor_sha256"] and file_sha(run/"manifest.json") == a["manifest_sha256"], "prior_evidence_changed")
        manifest = load(run/"manifest.json")
        need(manifest["complete"] == (a["accepted"] == 4) and manifest["accepted_count"] == a["accepted"]
             and manifest["training_admissible"] is False, "prior_result_changed")
        need(len(list((run/"frames").iterdir())) == len(list((run/"ack_journal").iterdir())) == a["accepted"], "frame_ack_inventory_changed")
        if sid == FAILED:
            need({p.name for p in run.iterdir()} == set(a["all_existing_evidence_raw_sha256"])|{"frames","ack_journal"}, "failed_evidence_inventory_changed")
            for name, sha in a["all_existing_evidence_raw_sha256"].items():
                need(file_sha(run/name) == sha, "failed_trace_changed")
            need(a["exact_rejection"] in (run/"provider_trace.jsonl").read_text(), "failed_reason_changed")
    return registry, design_checkout_mismatches


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--parent-root", required=True, type=Path)
    args = p.parse_args()
    draft = load(ROOT/"research/duplex_wgc_whole4_extension_draft.json")
    parent = args.parent_root.resolve()
    registry, design_checkout_mismatches = inspect_parent_snapshot(parent, draft)
    history = collect_history(parent)
    calibration = make_calibration_plan(registry, REGISTRY, history)
    report = validate_metadata(draft, registry, history, calibration)
    mutations = [
        lambda d:d.update(training_authorized=True),
        lambda d:d["replacement_policy"].update(alternatives=["fallback"]),
        lambda d:d["compatibility"].update(status="claimed_compatible_without_proof"),
        lambda d:d["attempt_snapshot"][-1].update(accepted=4),
        lambda d:d["single_replacement_spec"]["scenes"][0].update(seed=660104),
        lambda d:d["immutable_logical_slots"].pop(),
        lambda d:d["proposed_future_attempt_order"].reverse(),
        lambda d:d["future_aggregate_requirements"].update(val_unique_frames=20),
    ]
    for mutate in mutations:
        bad=deepcopy(draft); mutate(bad)
        try:
            validate_metadata(bad, registry, history, calibration)
        except ValueError:
            continue
        raise AssertionError("metadata mutation was accepted")
    print(json.dumps({"scope":"metadata-only not admission", "draft_canonical_sha256":digest(canonical(draft)),
                      "frozen_attempt_inventory":3,"qualified_parent_candidate_frames":8,
                      "design_checkout_byte_equivalent_to_parent":not design_checkout_mismatches,
                      "design_checkout_raw_source_pin_mismatches":design_checkout_mismatches,
                      "projected_unique_crops":{f:report[f]["projected_unique_crops"] for f in report},
                      "all_36_planned_coverage_pass":{f:report[f]["all_36_planned_coverage_pass"] for f in report},
                      "negative_mutations_rejected":len(mutations), "candidate_index_records":0,"training_admitted":False},sort_keys=True))


if __name__ == "__main__":
    main()
