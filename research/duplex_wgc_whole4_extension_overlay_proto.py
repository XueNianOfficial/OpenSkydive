"""Pure *synthetic-fixture-only* extension overlay integrity prototype.

Inputs are separately supplied metadata/bytes and MOCK per-run audit receipts.
There is no capture, training, filesystem discovery, real admission or CLI.
Even a complete mock pass returns an empty real candidate index. A production
adapter must actually prove independent audit execution, chronology, historical
inventory completeness and source compatibility, none of which this proves.
"""
from __future__ import annotations

from collections import Counter
from hashlib import sha256
import json
import re
from pathlib import PurePosixPath

from duplex_wgc_whole4_extension_design_check import (
    BASE, FAILED, REPLACEMENT, REGISTRY, SOURCE, HELPER, NEW_SPEC, canonical,
    digest, need, strict_pairs,
)
from duplex_shard_audit import assess_coverage
from openskydive.duplex import TARGETS
from duplex_shard_plan import render_signature, _as_spec

DRAFT_PIN = "1bbc6aec3d6da1400664de543e3c0c2faa604ca112d749301fef22f6aa3f0b05"
EXT = "wgc-whole4-extension-v1"
MOCK_SCOPE = "synthetic_overlay_fixture_not_native_evidence"
SHAPED_RECEIPT = "mock_independent_per_run_audit_not_actually_executed"
PARITY_CATEGORIES = (
    "renderer_crop_label_scene_parity", "strict_qpc_generation_witness_parity",
    "pulse_reserved_strip_parity", "exact_owner_children_geometry_denial_parity",
    "input_and_focus_denial_parity", "deadline_cleanup_job_parity",
    "no_capture_scope_expansion", "independent_trace_contract_parity",
)
SHA = re.compile(r"[0-9a-f]{64}\Z")


def is_sha(x):
    return isinstance(x, str) and SHA.fullmatch(x) is not None


def reject_nonfinite(value):
    raise ValueError("nonfinite_json_constant:"+value)

def exact_u64_decimal(value):
    need(type(value) is int and 0<value<2**64,"nonexact_unsigned_provenance_integer")
    return str(value)

def parse(raw):
    need(type(raw) is bytes, "raw_bytes_required")
    return json.loads(raw, object_pairs_hook=strict_pairs, parse_constant=reject_nonfinite)


def equal_raw(raw, pin, fault):
    need(type(raw) is bytes and is_sha(pin) and digest(raw) == pin, fault)


def assignment(sh, registry_id, registry_sha, source_sha):
    return {"schema":"duplex_wgc_p2_whole_run_fold_assignment_v2",
            "registry_id":registry_id,"registry_sha256":registry_sha,"shard_id":sh["shard_id"],"run_id":sh["run_id"],
            "whole_run_fold":sh["fold"],"purpose":"passive_localization_candidate_noncausal","diagnostic_only":False,
            "helper_sha256":HELPER,"source_bundle_sha256":source_sha,"planned_scenes_sha256":digest(canonical(sh["scenes"]))}


def mock_extension_registry(draft):
    return {"schema":"mock_extension_single_slot_never_executable", "registry_id":EXT,
            "parent_registry_sha256":REGISTRY,"replacement_for":FAILED,"shard":draft["single_replacement_spec"]}


def validate_source_entry(entry, pin, raw_pin, helper_pin):
    equal_raw(entry["bundle_raw"], raw_pin, "raw_source_bundle_pin_mismatch")
    bundle = parse(entry["bundle_raw"])
    need(digest(canonical(bundle)) == pin and bundle["schema"] == "duplex_wgc_p2_whole_run_source_bundle_v1"
         and set(bundle) == {"schema","source_sha256"}, "canonical_source_bundle_pin_mismatch")
    pins = bundle["source_sha256"]
    need(len(pins) == 24 and set(entry["file_bytes"]) == set(pins), "source_allowlist_mismatch")
    for k, v in pins.items():
        need(not PurePosixPath(k).is_absolute() and ".." not in PurePosixPath(k).parts, "source_path_escape")
        equal_raw(entry["file_bytes"][k], v, "raw_source_file_pin_mismatch:"+k)
    equal_raw(entry["helper_raw"], helper_pin, "raw_helper_pin_mismatch")
    return pins


def terminal_failure(draft, evidence):
    frozen = draft["attempt_snapshot"][-1]
    need(set(evidence) == {"files","supervisor_raw","frame_inventory","ack_inventory","stage_inventory"}
         and all(evidence[k] == [] for k in ("frame_inventory","ack_inventory","stage_inventory")), "terminal_failure_inventory_changed")
    need(set(evidence["files"]) == set(frozen["all_existing_evidence_raw_sha256"]), "terminal_failure_file_set_changed")
    for n, pin in frozen["all_existing_evidence_raw_sha256"].items():
        equal_raw(evidence["files"][n], pin, "terminal_failure_file_changed:"+n)
    equal_raw(evidence["supervisor_raw"], frozen["supervisor_sha256"], "terminal_failure_log_changed")
    m = parse(evidence["files"]["manifest.json"])
    need(m["accepted_count"] == m["ack_journal_count"] == 0 and m["accepted_frames"] == []
         and m["complete"] is False and m["training_admissible"] is False and m["diagnostic_failed"] is True
         and m["shard_assignment"]["shard_id"] == FAILED, "terminal_failure_not_rejected")


def history_receipt(known, historical_expected_sha):
    need(isinstance(known, list) and all(is_sha(x) for x in known)
         and len(known) == len(set(known)) and digest(canonical(known)) == historical_expected_sha,
         "historical_nonmember_inventory_mismatch")
    return set(known)


def _verify(draft, base_raw, binding_raw, contract, expected_contract_sha, source_entries,
            compatibility, failed_evidence, attempts, placed_inventory, reports, plans_raw,
            history_nonmember_rgb, expected_history_sha):
    need(digest(canonical(draft)) == DRAFT_PIN and draft["native_acquisition_authorized"] is False, "frozen_draft_mismatch")
    need(digest(canonical(contract)) == expected_contract_sha and is_sha(expected_contract_sha)
         and contract["scope"] == MOCK_SCOPE and set(contract) == {"scope","draft_sha256","base_registry_sha256","mock_extension_registry_sha256","mock_extension_registry_raw_sha256","mock_extension_source_sha256","mock_extension_source_raw_sha256","mock_extension_plan_sha256","mock_compatibility_sha256","historical_nonmember_inventory_sha256","attempt_order"}, "mock_contract_external_pin_mismatch")
    need(contract["draft_sha256"] == DRAFT_PIN and contract["base_registry_sha256"] == REGISTRY, "wrong_contract_parent")
    need(contract["attempt_order"] == [a["shard_id"] for a in draft["attempt_snapshot"]]+draft["proposed_future_attempt_order"], "attempt_order_not_frozen")
    bp = draft["parent"]
    equal_raw(base_raw,bp["registry_raw_sha256"],"base_registry_raw_changed")
    equal_raw(binding_raw,bp["binding_raw_sha256"],"base_binding_raw_changed")
    base = parse(base_raw); binding = parse(binding_raw)
    need(digest(canonical(base)) == REGISTRY, "base_registry_changed")
    ext_raw = canonical(mock_extension_registry(draft))
    need(digest(ext_raw) == contract["mock_extension_registry_sha256"] == contract["mock_extension_registry_raw_sha256"], "replacement_contract_registry_mismatch")
    need(set(source_entries) == {BASE,EXT}, "source_lineage_set")
    old_pins=validate_source_entry(source_entries[BASE],SOURCE,bp["source_raw_sha256"],HELPER)
    new_sha=contract["mock_extension_source_sha256"]
    new_pins=validate_source_entry(source_entries[EXT],new_sha,contract["mock_extension_source_raw_sha256"],HELPER)
    changed=sorted(k for k in old_pins if old_pins[k] != new_pins.get(k))
    need(set(old_pins)==set(new_pins),"source_lineage_allowlist_changed")
    need(digest(canonical(compatibility)) == contract["mock_compatibility_sha256"]
         and compatibility == {"scope":MOCK_SCOPE,"status":"mock_compatibility_assertions_not_actual_proof","old_source_sha256":SOURCE,"new_source_sha256":new_sha,"exact_changed_source_paths":changed,
                               "mock_parity":{k:True for k in PARITY_CATEGORIES},"mock_independent_reviews":["synthetic-source-review-a","synthetic-safety-review-b"]}, "mock_lineage_compatibility_unproved")
    terminal_failure(draft, failed_evidence)
    need(contract["historical_nonmember_inventory_sha256"] == expected_history_sha, "history_external_pin_mismatch")
    blocked_rgb=history_receipt(history_nonmember_rgb,expected_history_sha)
    replacement = draft["single_replacement_spec"]
    need(digest(canonical(replacement)) == NEW_SPEC and replacement["shard_id"] == REPLACEMENT, "wrong_replacement_spec")
    logical=[replacement if s["shard_id"]==FAILED else s for s in base["shards"]]
    designated={s["shard_id"]:s for s in logical}
    all_shards=designated|{FAILED:next(s for s in base["shards"] if s["shard_id"]==FAILED)}
    need(len(logical)==len(designated)==12 and Counter(s["fold"] for s in logical)=={"train":6,"val":6},"logical_roster_changed")
    need([a["shard_id"] for a in attempts]==contract["attempt_order"] and len(attempts)==13,
         "attempt_prefix_incomplete_extra_duplicate_or_order_changed")
    need(set(reports)==set(designated),"per_run_audit_inventory_not_exact_twelve")
    need(set(plans_raw)==set(all_shards),"raw_plan_inventory_not_exact")
    raw_plan_pins={p["shard_id"]:p["capture_plan_sha256"] for p in binding["capture_plans"]}|{REPLACEMENT:contract["mock_extension_plan_sha256"]}
    for sid, raw in plans_raw.items():equal_raw(raw,raw_plan_pins[sid],"raw_capture_plan_pin_mismatch:"+sid)
    need(parse(plans_raw[REPLACEMENT]) == {"schema":"mock_plan_not_native","registry_sha256":contract["mock_extension_registry_sha256"],"source_sha256":new_sha,"shard":replacement},"mock_replacement_plan_content_mismatch")
    expected_inventory={f'{BASE if sid!=REPLACEMENT else EXT}/{sid}'+suffix for sid in all_shards for suffix in ("", ".supervisor.log")}
    need(isinstance(placed_inventory,list) and len(placed_inventory)==len(set(placed_inventory)) and set(placed_inventory)==expected_inventory,
         "unexpected_or_missing_physical_attempt_inventory")
    attempts_by_id={a["shard_id"]:a for a in attempts}
    for a in attempts:
        sid=a["shard_id"]; lineage=EXT if sid==REPLACEMENT else BASE
        need(a["registry_id"]==lineage and a["run_id"]==all_shards[sid]["run_id"] and a["fold"]==all_shards[sid]["fold"]
             and a["plan_sha256"]==raw_plan_pins[sid] and type(a["attempt_count"]) is int and a["attempt_count"]==1 and a["complete"] is (sid!=FAILED)
             and type(a["accepted_count"]) is int and a["accepted_count"]==(0 if sid==FAILED else 4) and all(is_sha(a[k]) for k in ("manifest_sha256","supervisor_sha256")), "attempt_binding_or_incomplete_run:"+sid)
    for a in draft["attempt_snapshot"]:
        v=attempts_by_id[a["shard_id"]]
        need(all(v[k]==a[k] for k in ("manifest_sha256","supervisor_sha256")),"frozen_prior_attempt_changed")
    rows=[];seen_rgb=set(blocked_rgb);seen_sessions=set();seen_owners=set();seen_files=set();seen_acks=set();seen_scenes=set();seen_seeds=set();seen_signatures=set()
    for sh in logical:
        sid=sh["shard_id"]; lineage=EXT if sid==REPLACEMENT else BASE
        source=new_sha if lineage==EXT else SOURCE
        rsha=contract["mock_extension_registry_sha256"] if lineage==EXT else REGISTRY
        asg=assignment(sh,lineage,rsha,source); a=attempts_by_id[sid]; rep=reports[sid]
        need(rep["scope"]==SHAPED_RECEIPT and rep["registry_id"]==lineage and rep["run_id"]==sh["run_id"]
             and rep["candidate_run_valid"] is True and rep["mock_safety_pass"] is True and rep["training_admitted"] is False
             and rep["training_eligible_records"]==rep["causal_transition_pairs"]==rep["receipt_pairs"]==0
             and rep["verified_acknowledged_records"]==rep["unique_RGB_records"]==4 and rep["orphan_frames"]==rep["orphan_journals"]==0
             and rep["faults"]=={} and rep["shard_assignment"]==asg and rep["external_capture_plan_sha256"]==raw_plan_pins[sid],"per_run_lineage_or_audit_failed:"+sid)
        equal_raw(rep["manifest_raw"],a["manifest_sha256"],"manifest_raw_pin_mismatch:"+sid)
        equal_raw(rep["supervisor_raw"],a["supervisor_sha256"],"supervisor_raw_pin_mismatch:"+sid)
        m=parse(rep["manifest_raw"])
        need(m["complete"] is True and m["accepted_count"]==m["ack_journal_count"]==4 and m["training_admissible"] is False
             and m["shard_assignment"]==asg and len(m["accepted_frames"])==4 and len(rep["verified_rows"])==4,"manifest_rows_incomplete_or_relabelled:"+sid)
        run_rows=rep["verified_rows"]; session=run_rows[0]["session_id"]; owner=tuple(run_rows[0]["owner_process"])
        need(isinstance(session,str) and len(session)==32 and all(c in '0123456789abcdef' for c in session)
             and len(owner)==2 and all(type(v) is int and 0<v<2**64 for v in owner) and session not in seen_sessions and owner not in seen_owners,"reused_or_invalid_session_owner")
        seen_sessions.add(session);seen_owners.add(owner)
        for n,(r,record,spec) in enumerate(zip(run_rows,m["accepted_frames"],sh["scenes"],strict=True),1):
            need(set(r)=={"shard_id","run_id","session_id","owner_process","fold","generation","spec","visible_targets","valid_boxes","rgb_sha256","file_sha256","ack_journal_sha256","scene_digest","frame_ref","ack_journal_ref"},"unexpected_receipt_row_fields")
            need(r["shard_id"]==sid and r["run_id"]==sh["run_id"] and r["fold"]==sh["fold"]==spec["split"] and type(r["generation"]) is int and r["generation"]==n
                 and r["spec"]==spec and r["session_id"]==session and tuple(r["owner_process"])==owner,"row_assignment_mismatch:"+sid)
            need(record["shard_assignment"]==asg and record["training_admissible"] is False and all(r[k]==record[k] for k in ("spec","generation","frame_ref","ack_journal_ref","scene_digest","rgb_sha256","file_sha256","ack_journal_sha256")),"manifest_row_mismatch:"+sid)
            wgc=record["wgc"]; native_owner=wgc["owner"]
            need(wgc["session_id"]==session and wgc["run_id"]==sh["run_id"] and wgc["helper_sha256"]==HELPER
                 and type(native_owner["pid"]) is int and type(native_owner["creation_filetime"]) is int
                 and (native_owner["pid"],native_owner["creation_filetime"])==owner,"manifest_session_owner_mismatch")
            need(r["frame_ref"]==f"frames/generation-{n:05d}.npz" and r["ack_journal_ref"]==f"ack_journal/generation-{n:05d}.json", "row_path_not_exact")
            need(all(is_sha(r[k]) for k in ("scene_digest","rgb_sha256","file_sha256","ack_journal_sha256")),"invalid_row_digest")
            ident=spec["scene_id"].casefold(); seed=spec["seed"]; sig=render_signature(_as_spec(spec))
            need(ident not in seen_scenes and seed not in seen_seeds and sig not in seen_signatures,"duplicate_scene_seed_or_projection")
            need(r["rgb_sha256"] not in seen_rgb and r["file_sha256"] not in seen_files and r["ack_journal_sha256"] not in seen_acks, "duplicate_or_historical_rgb_or_file")
            seen_rgb.add(r["rgb_sha256"]);seen_files.add(r["file_sha256"]);seen_acks.add(r["ack_journal_sha256"]);seen_scenes.add(ident);seen_seeds.add(seed);seen_signatures.add(sig)
            visible=r["visible_targets"]; boxes=r["valid_boxes"]
            need(len(visible)==len(set(visible)) and len(boxes)==len(set(boxes)) and set(boxes)<=set(visible)<=set(TARGETS),"bad_target_inventory")
            need(set(visible)=={t["name"] for t in record["oracle"]["targets"]},"manifest_visible_targets_mismatch")
            # Mock transport digest uses explicit decimal strings for OS-wide integers.
            # Raw V1 values and canonical hashes remain unchanged.
            transport={k:v for k,v in r.items() if k!="owner_process"}
            transport["owner_process_decimal"]={"pid":exact_u64_decimal(owner[0]),"creation_filetime":exact_u64_decimal(owner[1])}
            rows.append({**transport,"registry_id":lineage,"registry_sha256":rsha,"source_bundle_sha256":source,"helper_sha256":HELPER,
                         "capture_plan_sha256":raw_plan_pins[sid],"manifest_sha256":a["manifest_sha256"],"frame_ref":f"{lineage}/{sid}/{r['frame_ref']}"})
    need(Counter(r["fold"] for r in rows)=={"train":24,"val":24},"union_size_neq_48")
    for k in ("layout_family","font_family"):
        need(not ({r["spec"][k].casefold() for r in rows if r["fold"]=="train"}&{r["spec"][k].casefold() for r in rows if r["fold"]=="val"}),"cross_fold_family_overlap")
    coverage=assess_coverage(rows,base["coverage_policy"],all_targets=True)
    need(all(coverage[f]["meets_candidate_floor"] is True for f in ("train","val")),"mock_all36_coverage_failed")
    return {"mock_complete_integrity":True,"mock_qualified_rows":len(rows),"mock_fixture_index_sha256":digest(canonical(rows)),"faults":[]}


def audit_mock_overlay(**args):
    """Returns only synthetic aggregate integrity; real index always empty."""
    result={"scope":MOCK_SCOPE,"mock_complete_integrity":False,"mock_qualified_rows":0,"mock_fixture_index_sha256":None,
            "candidate_index":[],"candidate_index_records":0,"training_admitted":False,"training_eligible_records":0,
            "runtime_release":False,"causal_action_pairs":0,"causal_receipt_pairs":0,"faults":[]}
    try:result.update(_verify(**args))
    except (ValueError,TypeError,KeyError,AttributeError,IndexError) as exc:result["faults"]=[str(exc)]
    return result


def current_real_snapshot_gate(draft, observed_attempts):
    """Nonadmission status for actual snapshot. No actual source/receipt adapter exists."""
    need(digest(canonical(draft))==DRAFT_PIN,"frozen_draft_mismatch")
    need(observed_attempts==draft["attempt_snapshot"],"real_attempt_snapshot_changed_reaudit_required")
    return {"scope":"current_real_snapshot_nonadmission_only","attempts":3,"known_qualified_parent_runs":2,
            "known_qualified_parent_frames":8,"faults":["terminal_parent_failed_slot","future_extension_unbound","source_compatibility_unproved","ten_of_twelve_overlay_logical_slots_not_complete"],
            "candidate_index":[],"candidate_index_records":0,"training_admitted":False,"training_eligible_records":0,"runtime_release":False}
