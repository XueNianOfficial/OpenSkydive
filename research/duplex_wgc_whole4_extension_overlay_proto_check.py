"""Run simulated integrity cases; no frame files, GUI, GPU or collector."""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path

from duplex_wgc_whole4_extension_design_check import ROOT, load, inspect_parent_snapshot, digest, canonical, BASE, FAILED, REPLACEMENT, REGISTRY, SOURCE, HELPER
from duplex_wgc_whole4_extension_overlay_proto import (
    DRAFT_PIN, EXT, MOCK_SCOPE, SHAPED_RECEIPT, PARITY_CATEGORIES, mock_extension_registry,
    assignment, audit_mock_overlay, current_real_snapshot_gate, exact_u64_decimal,
)
from duplex_shard_plan import expected_oracle, _as_spec


def h(s): return digest(s.encode())


def fixture(parent,draft):
    binddir=parent/"research/duplex_wgc_p2_whole4_binding_v1"
    base_raw=(binddir/"registry.json").read_bytes();base=load(binddir/"registry.json")
    binding_raw=(binddir/"binding_report.json").read_bytes(); binding=load(binddir/"binding_report.json")
    bundle_raw=(binddir/"source_bundle.json").read_bytes();bundle=load(binddir/"source_bundle.json")
    source_bytes={k:(parent/k).read_bytes() for k in bundle["source_sha256"]}
    helper=(parent/binding["helper_relative_ref"]).read_bytes()
    modified=deepcopy(source_bytes)
    changed="openskydive/duplex/passive_scene_wgc_shard.py"
    modified[changed]+=b"\n# IN_MEMORY_MOCK_LINEAGE_ONLY_NOT_EXECUTED\n"
    new_bundle=deepcopy(bundle);new_bundle["source_sha256"][changed]=digest(modified[changed]);new_raw=canonical(new_bundle);new_sha=digest(new_raw)
    ext_registry_sha=digest(canonical(mock_extension_registry(draft)))
    replacement=draft["single_replacement_spec"]
    mock_plan_raw=canonical({"schema":"mock_plan_not_native", "registry_sha256":ext_registry_sha,"source_sha256":new_sha,"shard":replacement})
    plans={p["shard_id"]:(binddir/p["plan_ref"]).read_bytes() for p in binding["capture_plans"]}|{REPLACEMENT:mock_plan_raw}
    compatibility={"scope":MOCK_SCOPE,"status":"mock_compatibility_assertions_not_actual_proof","old_source_sha256":SOURCE,"new_source_sha256":new_sha,
                   "exact_changed_source_paths":[changed],"mock_parity":{k:True for k in PARITY_CATEGORIES},"mock_independent_reviews":["synthetic-source-review-a","synthetic-safety-review-b"]}
    # This historical inventory is deliberately synthetic, not a claim of scanning old actual pixels.
    history=[h("nonmember-history-frame-1"),h("nonmember-partial-diagnostic")]
    hpin=digest(canonical(history));order=[a["shard_id"] for a in draft["attempt_snapshot"]]+draft["proposed_future_attempt_order"]
    contract={"scope":MOCK_SCOPE,"draft_sha256":DRAFT_PIN,"base_registry_sha256":REGISTRY,"mock_extension_registry_sha256":ext_registry_sha,
              "mock_extension_registry_raw_sha256":ext_registry_sha,"mock_extension_source_sha256":new_sha,"mock_extension_source_raw_sha256":digest(new_raw),
              "mock_extension_plan_sha256":digest(mock_plan_raw),"mock_compatibility_sha256":digest(canonical(compatibility)),"historical_nonmember_inventory_sha256":hpin,"attempt_order":order}
    out=parent/binding["capture_output_root"]
    frozen_failure=draft["attempt_snapshot"][-1]
    failed={"files":{k:(out/FAILED/k).read_bytes() for k in frozen_failure["all_existing_evidence_raw_sha256"]},
            "supervisor_raw":(out/(FAILED+".supervisor.log")).read_bytes(),"frame_inventory":[],"ack_inventory":[],"stage_inventory":[]}
    logical=[replacement if sh["shard_id"]==FAILED else sh for sh in base["shards"]]
    all_shards={sh["shard_id"]:sh for sh in base["shards"]}|{REPLACEMENT:replacement}
    reports={};attempts=[];inventory=[]
    for i,sid in enumerate(order,1):
        sh=all_shards[sid];lineage=EXT if sid==REPLACEMENT else BASE
        asg=assignment(sh,lineage,ext_registry_sha if lineage==EXT else REGISTRY,new_sha if lineage==EXT else SOURCE)
        for suffix in ("", ".supervisor.log"):inventory.append(f"{lineage}/{sid}{suffix}")
        if sid==FAILED:
            manifest=failed["files"]["manifest.json"];sup=failed["supervisor_raw"]
        elif i<=2:
            # Reuse only frozen saved METADATA receipts (not PNG/NPZ or pixels), with the raw manifest/log.
            # Report itself still marked synthetic fixture; no actual auditor is executed in prototype.
            manifest=(out/sid/"manifest.json").read_bytes();sup=(out/(sid+".supervisor.log")).read_bytes()
            name="train01" if sid.endswith("train-01") else "val01"
            rows=load(parent/f"research/duplex_wgc_whole4_{name}_independent_actual.json")["candidate_audit"]["verified_rows"]
            # Summary JSON has rounded Windows FILETIME (past serialization); do not treat it as an exact audit receipt.
            # Derive the mock session/owner projection from the exact raw manifest instead; originals untouched.
            for row, rec in zip(rows,json.loads(manifest)["accepted_frames"],strict=True):
                row["owner_process"]=[rec["wgc"]["owner"]["pid"],rec["wgc"]["owner"]["creation_filetime"]]
        else:
            # Rows are wholly mock, deterministic identifiers/digests only.
            rows=[];accepted=[]
            for n,spec in enumerate(sh["scenes"],1):
                tag=f"SYNTHETIC:{sid}:{n}"
                targets=sorted(t.name for t in expected_oracle(_as_spec(spec)).targets)
                row={"shard_id":sid,"run_id":sh["run_id"],"fold":sh["fold"],"generation":n,"spec":spec,"session_id":h(sid)[:32],
                     "owner_process":[900000+i,8000000+i],"visible_targets":targets,"valid_boxes":targets,
                     "rgb_sha256":h(tag+":rgb"),"file_sha256":h(tag+":file"),"ack_journal_sha256":h(tag+":ack"),"scene_digest":h(tag+":scene"),
                     "frame_ref":f"frames/generation-{n:05d}.npz","ack_journal_ref":f"ack_journal/generation-{n:05d}.json"}
                rows.append(row);accepted.append({k:row[k] for k in ("generation","spec","frame_ref","ack_journal_ref","rgb_sha256","file_sha256","ack_journal_sha256","scene_digest")}|{"shard_assignment":asg,"training_admissible":False,
                    "oracle":{"targets":[{"name":t} for t in targets]},"wgc":{"session_id":row["session_id"],"run_id":sh["run_id"],"helper_sha256":HELPER,"owner":{"pid":row["owner_process"][0],"creation_filetime":row["owner_process"][1]}}})
            manifest=canonical({"mock_fixture":True,"complete":True,"accepted_count":4,"ack_journal_count":4,"training_admissible":False,"shard_assignment":asg,"accepted_frames":accepted})
            sup=canonical({"mock_fixture":True,"run":sid,"complete":True})
        if sid!=FAILED:
            reports[sid]={"scope":SHAPED_RECEIPT,"registry_id":lineage,"run_id":sh["run_id"],"candidate_run_valid":True,"mock_safety_pass":True,"training_admitted":False,
                          "training_eligible_records":0,"causal_transition_pairs":0,"receipt_pairs":0,"verified_acknowledged_records":4,"unique_RGB_records":4,"orphan_frames":0,
                          "orphan_journals":0,"faults":{},"shard_assignment":asg,"external_capture_plan_sha256":digest(plans[sid]),"manifest_raw":manifest,"supervisor_raw":sup,"verified_rows":rows}
        attempts.append({"shard_id":sid,"registry_id":lineage,"run_id":sh["run_id"],"fold":sh["fold"],"plan_sha256":digest(plans[sid]),"attempt_count":1,"complete":sid!=FAILED,
                         "accepted_count":0 if sid==FAILED else 4,"manifest_sha256":digest(manifest),"supervisor_sha256":digest(sup)})
    return {"draft":draft,"base_raw":base_raw,"binding_raw":binding_raw,"contract":contract,"expected_contract_sha":digest(canonical(contract)),
            "source_entries":{BASE:{"bundle_raw":bundle_raw,"file_bytes":source_bytes,"helper_raw":helper},EXT:{"bundle_raw":new_raw,"file_bytes":modified,"helper_raw":helper}},
            "compatibility":compatibility,"failed_evidence":failed,"attempts":attempts,"placed_inventory":inventory,"reports":reports,"plans_raw":plans,
            "history_nonmember_rgb":history,"expected_history_sha":hpin}


def rehash_mock_manifest(a,sid, row_index, changes):
    """Modify synthetic row+manifest+raw pin together so deeper checks are exercised."""
    r=a["reports"][sid]; r["verified_rows"][row_index].update(changes)
    m=json.loads(r["manifest_raw"]);m["accepted_frames"][row_index].update(changes)
    r["manifest_raw"]=canonical(m)
    next(v for v in a["attempts"] if v["shard_id"]==sid)["manifest_sha256"]=digest(r["manifest_raw"])


def self_repin_invalid_plan(a):
    a["plans_raw"][REPLACEMENT]=b"{}"
    a["contract"]["mock_extension_plan_sha256"]=digest(a["plans_raw"][REPLACEMENT])
    a["expected_contract_sha"]=digest(canonical(a["contract"]))

def rebound_duplicate_owner(a,sid,other):
    r=a["reports"][sid]; otherrow=a["reports"][other]["verified_rows"][0]
    m=json.loads(r["manifest_raw"]); owner=otherrow["owner_process"]; session=otherrow["session_id"]
    for row,rec in zip(r["verified_rows"],m["accepted_frames"],strict=True):
        row.update(owner_process=owner,session_id=session);rec["wgc"]["session_id"]=session
        rec["wgc"]["owner"]={"pid":owner[0],"creation_filetime":owner[1]}
    r["manifest_raw"]=canonical(m); next(v for v in a["attempts"] if v["shard_id"]==sid)["manifest_sha256"]=digest(r["manifest_raw"])

def run(parent):
    draft=load(ROOT/"research/duplex_wgc_whole4_extension_draft.json")
    inspect_parent_snapshot(parent,draft)
    real=current_real_snapshot_gate(draft,draft["attempt_snapshot"])
    assert not real["candidate_index_records"] and not real["training_admitted"]
    assert exact_u64_decimal(134427209344204742)=="134427209344204742"
    assert exact_u64_decimal(134427209344204742)!=exact_u64_decimal(134427209344204743)
    for invalid in (float(134427209344204742),True,"134427209344204742",2**64):
        try:exact_u64_decimal(invalid)
        except ValueError:continue
        raise AssertionError("nonexact_integer_accepted")
    f=fixture(parent,draft); p=audit_mock_overlay(**f)
    if not p["mock_complete_integrity"]:raise AssertionError(p)
    assert p["mock_qualified_rows"]==48 and p["candidate_index"]==[] and p["training_admitted"] is False
    future=REPLACEMENT; another=BASE+"-val-02"
    cases={
        "missing_attempt":lambda a:a["attempts"].pop(),
        "missing_report":lambda a:a["reports"].pop(future),
        "extra_report":lambda a:a["reports"].update({FAILED:a["reports"][future]}),
        "extra_log_inventory":lambda a:a["placed_inventory"].append(f"{EXT}/hidden.supervisor.log"),
        "retry_attempt":lambda a:a["attempts"][2].update(attempt_count=2),
        "further_failure":lambda a:next(v for v in a["attempts"] if v["shard_id"]==future).update(complete=False,accepted_count=0),
        "failed_slot_bytes_changed":lambda a:a["failed_evidence"]["files"].update({"manifest.json":b"{}"}),
        "failed_slot_orphan":lambda a:a["failed_evidence"]["frame_inventory"].append("orphan"),
        "source_raw_file_mismatch":lambda a:a["source_entries"][EXT]["file_bytes"].update({"openskydive/duplex/native_guard.py":b"different"}),
        "source_raw_bundle_mismatch":lambda a:a["source_entries"][EXT].update(bundle_raw=a["source_entries"][BASE]["bundle_raw"]),
        "compatibility_claim_not_pinned":lambda a:a["compatibility"]["mock_parity"].update(no_capture_scope_expansion=False),
        "source_lineage_relabel":lambda a:a["reports"][future].update(registry_id=BASE),
        "fold_relabel":lambda a:a["reports"][future]["verified_rows"][0].update(fold="val"),
        "scene_relabel":lambda a:rehash_mock_manifest(a,future,0,{"spec":a["reports"][another]["verified_rows"][0]["spec"]}),
        "wrong_manifest_pin":lambda a:a["reports"][future].update(manifest_raw=b"{}"),
        "wrong_plan_bytes":lambda a:a["plans_raw"].update({future:b"{}"}),
        "invalid_plan_content_even_repinning":self_repin_invalid_plan,
        "manifest_target_claim_changed":lambda a:a["reports"][future]["verified_rows"][0].update(visible_targets=[],valid_boxes=[]),
        "bad_bool_attempt_count":lambda a:a["attempts"][2].update(attempt_count=True),
        "no_safety_pass":lambda a:a["reports"][future].update(mock_safety_pass=False),
        "row_path_escape":lambda a:rehash_mock_manifest(a,future,0,{"frame_ref":"../foreign.npz"}),
        "duplicate_crossfold_rgb":lambda a:rehash_mock_manifest(a,future,0,{"rgb_sha256":a["reports"][another]["verified_rows"][0]["rgb_sha256"]}),
        "historical_nonmember_rgb":lambda a:rehash_mock_manifest(a,future,0,{"rgb_sha256":a["history_nonmember_rgb"][0]}),
        "historical_inventory_omission":lambda a:a["history_nonmember_rgb"].pop(),
        "float_filetime_receipt":lambda a:[r.update(owner_process=[r["owner_process"][0],float(r["owner_process"][1])]) for r in a["reports"][BASE+"-train-01"]["verified_rows"]],
        "rounded_filetime_receipt":lambda a:[r.update(owner_process=[r["owner_process"][0],134427209344204740]) for r in a["reports"][BASE+"-train-01"]["verified_rows"]],
        "duplicate_session_owner":lambda a:[r.update(session_id=a["reports"][another]["verified_rows"][0]["session_id"],owner_process=a["reports"][another]["verified_rows"][0]["owner_process"]) for r in a["reports"][future]["verified_rows"]],
        "duplicate_session_owner_with_self_consistent_raw_manifest":lambda a:rebound_duplicate_owner(a,future,another),
        "missing_ack_row":lambda a:a["reports"][future]["verified_rows"].pop(),
        "wrong_receipt_scope":lambda a:a["reports"][future].update(scope="actual"),
        "wrong_contract_pin":lambda a:a.update(expected_contract_sha="0"*64),
        "attempt_order_reversed":lambda a:a["attempts"].reverse(),
        "draft_dynamic_fallback":lambda a:a["draft"]["replacement_policy"].update(alternatives=["extra"]),
        "all36_box_coverage_removed":lambda a:[r.update(valid_boxes=[]) for rep in a["reports"].values() for r in rep["verified_rows"]],
    }
    rejected={}
    for name,mutate in cases.items():
        a=deepcopy(f);mutate(a);got=audit_mock_overlay(**a)
        if got["mock_complete_integrity"] or got["mock_qualified_rows"] or got["candidate_index"] or got["training_admitted"] or not got["faults"]:
            raise AssertionError((name,got))
        rejected[name]=got["faults"][0]
    print(json.dumps({"scope":"mock-only fixtures; no actual new acquisition or source approval","positive_synthetic":p,"negative_cases_rejected":len(rejected),"rejection_reasons":rejected,"current_real":real},sort_keys=True))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--parent-root",required=True,type=Path);run(p.parse_args().parent_root.resolve())
