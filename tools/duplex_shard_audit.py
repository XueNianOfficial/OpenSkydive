"""Prospective complete-only whole-run WGC passive dataset aggregation audit.

No collector, model, HWND, GPU, input, or training. Existing schema-2 mixed
train/val runs are deliberately inadmissible. A future collector must bind
the preregistered whole-run assignment in planned/final record metadata,
acknowledged journal, and NPZ before any capture. This tool reuses the
independent WGC record integrity audit, then applies held-out fold and
coverage gates across exact complete short runs. It never admits training
or claims that offline metadata independently proves native capture.
"""
from __future__ import annotations

import argparse
import io
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

_TOOLS = Path(__file__).resolve().parent
sys.path[:0] = [str(_TOOLS.parent), str(_TOOLS)]
from duplex_passive_audit import canonical, coverage, digest, NAV_TARGETS
from duplex_wgc_passive_audit import (
    audit as audit_wgc, DOMAIN, BACKEND, INPUT_BACKEND, is_sha, recorded_id, read_json,
)
from openskydive.duplex import FOREGROUND_APPS, STATES, TARGETS
from openskydive.duplex.passive_scene_runner import SceneSpec


SCHEMA = "duplex_wgc_whole_run_fold_registry_v1"
ASSIGNMENT_SCHEMA = "duplex_wgc_whole_run_fold_assignment_v1"
P2_SCHEMA = "duplex_wgc_p2_whole_run_fold_registry_v2"
P2_ASSIGNMENT_SCHEMA = "duplex_wgc_p2_whole_run_fold_assignment_v2"
P2_DOMAIN = "native_singlewindow_wgc_p2_whole_run_passive_v1"
SOURCE_BUNDLE_SCHEMA = "duplex_wgc_p2_whole_run_source_bundle_v1"
PURPOSE = "passive_localization_candidate_noncausal"
FOLDS = ("train", "val")
MAX_SHORT_SHARD = 4
MINIMUM = {
    "min_runs_per_fold": 2,
    "min_unique_frames_per_fold": 24,
    "min_layout_families_per_fold": 2,
    "min_font_families_per_fold": 2,
    "min_app_examples_per_fold": 2,
    "min_state_examples_per_fold": 2,
    "min_target_positives_per_fold": 3,
    "min_target_negatives_per_fold": 3,
}
# The fixed single-window renderer always draws page_flip. No negative coverage
# claim for that target; deployment would need separate negative test domain.
NEGATIVE_REQUIRED = tuple(t for t in NAV_TARGETS if t != "page_flip")


class InvalidShard(ValueError):
    pass


def require(ok, reason):
    if not ok:
        raise InvalidShard(reason)


def registry_digest(registry):
    return digest(canonical(registry))


def _unique_pairs(pairs):
    out = {}
    for k, v in pairs:
        require(k not in out, "duplicate_registry_json_key")
        out[k] = v
    return out


def strict_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=_unique_pairs)


def validate_registry(registry, expected_registry_sha256, expected_helper_sha256,
                      expected_source_bundle_sha256):
    """External pins must be approved before collection, not read from a run."""
    require(isinstance(registry, dict), "registry_object_required")
    require(all(is_sha(x) for x in (expected_registry_sha256, expected_helper_sha256,
                                   expected_source_bundle_sha256)), "missing_independent_pins")
    require(registry_digest(registry) == expected_registry_sha256,
            "registry_differs_from_preregistered_hash")
    keys = {"schema","registry_id","domain","capture_backend","input_backend",
            "purpose","helper_sha256","source_bundle_sha256","coverage_policy","shards"}
    require(set(registry) == keys and registry["schema"] in (SCHEMA,P2_SCHEMA)
            and recorded_id(registry["registry_id"]), "invalid_whole_run_registry")
    p2 = registry["schema"] == P2_SCHEMA
    require((registry["domain"],registry["capture_backend"],registry["input_backend"],registry["purpose"])
            == (P2_DOMAIN if p2 else DOMAIN,BACKEND,INPUT_BACKEND,PURPOSE),
            "wrong_registry_domain_backend_or_purpose")
    require(registry["helper_sha256"] == expected_helper_sha256 and
            registry["source_bundle_sha256"] == expected_source_bundle_sha256,
            "registry_helper_or_source_pin_mismatch")
    limits = registry["coverage_policy"]
    require(isinstance(limits,dict) and set(limits)==set(MINIMUM)
            and all(type(limits[k]) is int and limits[k]>=v for k,v in MINIMUM.items()),
            "coverage_policy_below_minimum")
    shards = registry["shards"]
    require(isinstance(shards,list) and (len(shards)==12 if p2 else 1<=len(shards)<=512),
            "invalid_shard_inventory")
    seen_ids, runs, scene_ids, seeds = set(),set(),set(),set()
    per_fold = {f:{"layout_family":set(),"font_family":set()} for f in FOLDS}
    counts = Counter()
    for shard in shards:
        require(isinstance(shard,dict) and set(shard)=={"shard_id","run_id","fold","scenes"},
                "invalid_preregistered_shard")
        sid,rid,fold,specs = (shard[k] for k in ("shard_id","run_id","fold","scenes"))
        require(recorded_id(sid) and recorded_id(rid) and fold in FOLDS
                and sid.casefold() not in seen_ids and rid.casefold() not in runs, "duplicate_invalid_shard_or_run_id")
        seen_ids.add(sid.casefold()); runs.add(rid.casefold()); counts[fold]+=1
        require(isinstance(specs,list) and (len(specs)==MAX_SHORT_SHARD if p2 else 1<=len(specs)<=MAX_SHORT_SHARD),
                "not_a_bounded_short_run")
        for s in specs:
            require(isinstance(s,dict) and set(s)==set(SceneSpec.__dataclass_fields__),
                    "invalid_preregistered_scene")
            require(s["split"]==fold, "mixed_or_reassigned_fold_in_whole_run")
            require(type(s["seed"]) is int and 0<s["seed"]<2**31 and recorded_id(s["scene_id"])
                    and s["seed"] not in seeds and s["scene_id"] not in scene_ids,
                    "duplicate_scene_or_seed_across_preregistered_runs")
            try:
                SceneSpec(**{**s,"toggles":tuple(s["toggles"])})
            except (ValueError,TypeError,KeyError):
                raise InvalidShard("invalid_preregistered_scene_values")
            seeds.add(s["seed"]);scene_ids.add(s["scene_id"])
            for k in ("layout_family","font_family"):
                require(isinstance(s[k],str) and s[k].strip()==s[k] and s[k],
                        "missing_layout_font_family")
                per_fold[fold][k].add(s[k].casefold())
    require(all(counts[f]==6 for f in FOLDS) if p2 else all(counts[f] for f in FOLDS),
            "missing_or_wrong_predeclared_fold_run_count")
    for k in ("layout_family","font_family"):
        require(not (per_fold["train"][k]&per_fold["val"][k]),"predeclared_fold_overlap_"+k)
    return shards


def assignment_for(registry, shard, preregistered_sha):
    assignment_schema=P2_ASSIGNMENT_SCHEMA if registry["schema"]==P2_SCHEMA else ASSIGNMENT_SCHEMA
    return {"schema":assignment_schema,"registry_id":registry["registry_id"],
            "registry_sha256":preregistered_sha,"shard_id":shard["shard_id"],
            "run_id":shard["run_id"],"whole_run_fold":shard["fold"],
            "purpose":PURPOSE,"diagnostic_only":False,
            "helper_sha256":registry["helper_sha256"],
            "source_bundle_sha256":registry["source_bundle_sha256"],
            "planned_scenes_sha256":digest(canonical(shard["scenes"]))}


def _inside(parent,path):
    p=path.resolve()
    require(p.is_relative_to(parent.resolve()),"shard_or_record_path_outside_root")
    return p


def verify_complete_shard(root, registry, shard, preregistered_sha):
    """Verify a homogeneous shard without treating one-fold completeness as mixed-run proof."""
    path=_inside(root,root/shard["shard_id"])
    require(path.is_dir(),"missing_preregistered_shard")
    plan_path=_inside(path,path/"planned_manifest.json")
    final_path=_inside(path,path/"manifest.json")
    require(plan_path.is_file() and final_path.is_file(),"missing_complete_final_or_planned_manifest")
    plan,final=strict_json(plan_path),strict_json(final_path)
    assign=assignment_for(registry,shard,preregistered_sha)
    require(all(isinstance(x,dict) and x.get("shard_assignment")==assign and
                x.get("run_id")==shard["run_id"] and x.get("helper_sha256")==registry["helper_sha256"]
                for x in (plan,final)),"missing_or_mismatched_whole_run_assignment")
    require(plan.get("scenes")==shard["scenes"],"actual_plan_differs_from_preregistered_scenes")
    require(final.get("complete") is True and final.get("abort_reason")==""
            and final.get("diagnostic_failed") is False
            and final.get("diagnostic_only",False) is False
            and plan.get("diagnostic_only",False) is False
            and "diagnostic" not in final and "diagnostic" not in plan,
            "partial_aborted_or_diagnostic_run_excluded")
    accepted=final.get("accepted_frames")
    n=len(shard["scenes"])
    require(isinstance(accepted,list) and len(accepted)==n and
            final.get("accepted_count")==n,"incomplete_shard_inventory")
    # The existing independent mixed-run auditor intentionally reports its
    # 'complete_provenance_for_localization' False for a one-fold shard.
    # Require *all* record-integrity checks, exact full inventory and no
    # duplicates/orphans instead; global fold coverage is handled below.
    report=audit_wgc(path,final,plan,registry["helper_sha256"])
    require(not report.get("faults") and report.get("manifest_complete") is True
            and report.get("verified_acknowledged_records")==n
            and report.get("unique_rgb_records")==n
            and report.get("visual_training_eligible_records")==0,
            "independent_wgc_record_integrity_failed")
    rows=[]
    for i,e in enumerate(accepted,1):
        require(e.get("generation")==i and e.get("spec")==shard["scenes"][i-1]
                and e.get("shard_assignment")==assign, "accepted_assignment_or_scene_mismatch")
        # Base audit already verified these paths, hashes and visual/label
        # bytes. Re-read metadata only to bind the *new* assignment field.
        fp=_inside(path,path/e["frame_ref"])
        jp=_inside(path,path/e["ack_journal_ref"])
        frame_bytes,journal_bytes=fp.read_bytes(),jp.read_bytes()
        require(digest(frame_bytes)==e["file_sha256"] and digest(journal_bytes)==e["ack_journal_sha256"],
                "record_changed_after_independent_audit")
        with np.load(io.BytesIO(frame_bytes),allow_pickle=False) as npz:
            meta=json.loads(str(npz["meta"].item()), object_pairs_hook=_unique_pairs)
        journal=json.loads(journal_bytes.decode("utf-8-sig"),object_pairs_hook=_unique_pairs)
        require(meta.get("shard_assignment")==assign and journal.get("shard_assignment")==assign,
                "assignment_not_bound_to_npz_and_ack_journal")
        proof=e["wgc"]
        names=[t["name"] for t in e["oracle"]["targets"]]
        rows.append({"shard_id":shard["shard_id"],"run_id":shard["run_id"],
                     "session_id":proof["session_id"],"owner_process":(proof["owner"]["pid"],proof["owner"]["creation_filetime"]),
                     "fold":shard["fold"],"generation":i,"spec":e["spec"],
                     "visible_targets":names,"valid_boxes":names,
                     "rgb_sha256":e["rgb_sha256"],"file_sha256":e["file_sha256"],
                     "ack_journal_sha256":e["ack_journal_sha256"],
                     "scene_digest":e["scene_digest"],"frame_ref":f'{shard["shard_id"]}/{e["frame_ref"]}'})
    require(len({r["session_id"] for r in rows})==1 and len({r["owner_process"] for r in rows})==1,
            "shard_session_or_owner_not_immutable")
    return rows


def assess_coverage(rows, limits, *, all_targets=False):
    """Conservative candidate data floor, never a detector qualification."""
    summary={}
    for fold in FOLDS:
        rs=[r for r in rows if r["fold"]==fold]
        c=coverage(rs)
        problems=[]
        run_count=len({r["run_id"] for r in rs})
        layout_count=len({r["spec"]["layout_family"].casefold() for r in rs})
        font_count=len({r["spec"]["font_family"].casefold() for r in rs})
        for value,key in ((run_count,"min_runs_per_fold"),(len(rs),"min_unique_frames_per_fold"),
                          (layout_count,"min_layout_families_per_fold"),(font_count,"min_font_families_per_fold")):
            if value<limits[key]:problems.append(key)
        missing_apps=[a for a in FOREGROUND_APPS if c["active_app_counts"].get(a,0)<limits["min_app_examples_per_fold"]]
        missing_states=[s for s in STATES if c["state_counts"].get(s,0)<limits["min_state_examples_per_fold"]]
        checked_targets=TARGETS if all_targets else NAV_TARGETS
        checked_negative=tuple(t for t in checked_targets if t!="page_flip")
        low_pos=[t for t in checked_targets if c["valid_target_boxes"][t]<limits["min_target_positives_per_fold"]]
        low_neg=[t for t in checked_negative if c["absent_targets"][t]<limits["min_target_negatives_per_fold"]]
        if missing_apps:problems.append("min_app_examples_per_fold")
        if missing_states:problems.append("min_state_examples_per_fold")
        if low_pos:problems.append("min_target_positives_per_fold")
        if low_neg:problems.append("min_target_negatives_per_fold")
        summary[fold]={**c,"runs":run_count,"layout_families":layout_count,"font_families":font_count,
                       "undercovered_apps":missing_apps,"undercovered_states":missing_states,
                       "undercovered_target_positives":low_pos,"undercovered_target_negatives":low_neg,
                       "problems":problems,"meets_candidate_floor":not problems}
    return summary


def verify_p2_shard(root,registry,shard,pin,helper,source_bundle,source_root,external_plan_root):
    """Use the separate schema-3 P2 acquisition auditor, never the v1 mock or diagnostic path."""
    from duplex_p2_shard_bind import capture_plan_bytes
    from duplex_wgc_p2_acquisition_audit import audit_acquisition

    path=_inside(root,root/shard["shard_id"])
    plan_root=Path(external_plan_root).resolve()
    external=_inside(plan_root,plan_root/(shard["shard_id"]+".json"))
    require(external.is_file() and external.read_bytes()==capture_plan_bytes(registry,shard,pin,source_bundle),
            "external_preregistered_capture_plan_bytes_mismatch")
    report=audit_acquisition(path,registry,shard,pin,registry["helper_sha256"],
                             registry["source_bundle_sha256"],helper,source_bundle,
                             Path(source_root),external)
    require(isinstance(report,dict) and report.get("candidate_run_valid") is True
            and report.get("training_admitted") is False
            and report.get("training_eligible_records")==0 and not report.get("errors") and not report.get("faults"),
            "independent_p2_acquisition_audit_failed")
    rs=report.get("verified_rows")
    require(isinstance(rs,list) and len(rs)==len(shard["scenes"])==MAX_SHORT_SHARD,
            "independent_p2_verified_inventory_incomplete")
    out=[]
    required={"shard_id","run_id","session_id","owner_process","fold","generation","spec",
              "visible_targets","valid_boxes","rgb_sha256","file_sha256","ack_journal_sha256",
              "scene_digest","frame_ref"}
    for i,r in enumerate(rs,1):
        require(isinstance(r,dict) and required.issubset(r) and r["shard_id"]==shard["shard_id"]
                and r["run_id"]==shard["run_id"] and r["fold"]==shard["fold"]
                and type(r["generation"]) is int and r["generation"]==i and r["spec"]==shard["scenes"][i-1],
                "independent_p2_row_assignment_mismatch")
        require(all(is_sha(r[k]) for k in ("rgb_sha256","file_sha256","ack_journal_sha256","scene_digest"))
                and isinstance(r["session_id"],str) and len(r["session_id"])==32
                and all(c in "0123456789abcdef" for c in r["session_id"]),
                "independent_p2_row_hash_or_session_invalid")
        owner=r["owner_process"]
        require(isinstance(owner,(list,tuple)) and len(owner)==2 and all(type(v) is int and v>0 for v in owner),
                "independent_p2_row_owner_invalid")
        targets,boxes=r["visible_targets"],r["valid_boxes"]
        require(isinstance(targets,(list,tuple)) and isinstance(boxes,(list,tuple))
                and len(set(targets))==len(targets) and len(set(boxes))==len(boxes)
                and set(boxes).issubset(targets) and set(targets).issubset(TARGETS),
                "independent_p2_row_target_inventory_invalid")
        local=f"frames/generation-{i:05d}.npz"
        aggregate=f'{shard["shard_id"]}/{local}'
        require(r["frame_ref"] in (local,aggregate),"independent_p2_row_frame_ref_invalid")
        out.append({**r,"owner_process":tuple(owner),"frame_ref":aggregate})
    require(len({r["session_id"] for r in out})==1 and len({r["owner_process"] for r in out})==1
            and len({r["rgb_sha256"] for r in out})==len(out),"independent_p2_shard_identity_or_rgb_duplicate")
    return out


def audit_shards(root,registry,expected_registry_sha256,expected_helper_sha256,
                 expected_source_bundle_sha256,helper_binary,*,source_bundle=None,
                 source_root=None,external_plan_root=None):
    shards=validate_registry(registry,expected_registry_sha256,expected_helper_sha256,
                             expected_source_bundle_sha256)
    p2=registry["schema"]==P2_SCHEMA
    if p2:
        from duplex_p2_shard_bind import verify_helper_binary,verify_source_bundle
        require(source_bundle is not None and source_root is not None and external_plan_root is not None,
                "p2_source_bundle_or_external_plan_directory_missing")
        helper=verify_helper_binary(helper_binary,expected_helper_sha256)
        verify_source_bundle(source_root,source_bundle,expected_source_bundle_sha256)
    else:
        helper=Path(helper_binary)
        require(helper.name.casefold()=="openskydive_wgc_owned.exe" and helper.is_file()
                and digest(helper.read_bytes())==expected_helper_sha256,
                "reviewed_helper_binary_hash_mismatch")
    root=Path(root).resolve()
    require(root.is_dir(),"missing_shard_root")
    rows,run_reports=[],[]
    faults=Counter()
    seen_rgb,seen_sessions,seen_owners={},set(),set()
    for shard in shards:
        try:
            rs=(verify_p2_shard(root,registry,shard,expected_registry_sha256,helper,source_bundle,
                                source_root,external_plan_root) if p2 else
                verify_complete_shard(root,registry,shard,expected_registry_sha256))
            session,owner=rs[0]["session_id"],rs[0]["owner_process"]
            require(session not in seen_sessions and owner not in seen_owners,
                    "provider_session_or_owner_process_reused_across_runs")
            # A short run is an indivisible fold unit; don't salvage even one
            # row from it on a duplicate, integrity fault, or missing record.
            require(all(r["rgb_sha256"] not in seen_rgb for r in rs),
                    "identical_rgb_across_whole_runs")
            seen_sessions.add(session);seen_owners.add(owner)
            for r in rs:seen_rgb[r["rgb_sha256"]]=r["fold"]
            rows.extend(rs)
            run_reports.append({"shard_id":shard["shard_id"],"fold":shard["fold"],"verified":True,"records":len(rs)})
        except (ValueError,TypeError,KeyError,AttributeError,OSError,EOFError,ImportError) as exc:
            reason=str(exc) if isinstance(exc,InvalidShard) else "independent_validation_exception"
            faults[reason]+=1
            run_reports.append({"shard_id":shard["shard_id"],"fold":shard["fold"],"verified":False,"records":0,"reason":reason})
    integrity=not faults and len(run_reports)==len(shards) and all(r["verified"] for r in run_reports)
    fold_coverage=assess_coverage(rows,registry["coverage_policy"],all_targets=p2)
    covered=integrity and all(x["meets_candidate_floor"] for x in fold_coverage.values())
    # Explicit allowlisted index only when all preregistered complete runs and
    # global coverage pass. Never train from a cherry-picked subset.
    index=[{k:r[k] for k in ("shard_id","run_id","session_id","fold","generation","frame_ref",
                            "rgb_sha256","file_sha256","ack_journal_sha256","scene_digest")}
           for r in rows] if covered else []
    return {"registry_sha256":expected_registry_sha256,"helper_sha256":expected_helper_sha256,
            "source_bundle_sha256":expected_source_bundle_sha256,"domain":registry["domain"],"backend":BACKEND,
            "protocol":("p2_schema3_acquisition_complete_only" if p2 else "v1_historical_prototype_mock_contract"),
            "actual_target_coverage_scope":("all_36_classes" if p2 else "navigation_only_legacy_prototype"),
            "scope":"offline complete-only WGC passive localization candidate; no native action/receipt qualification",
            "preregistered_runs":len(shards),"verified_complete_runs":sum(r["verified"] for r in run_reports),
            "verified_records_before_global_gate":len(rows),"faults":dict(faults),"runs":run_reports,
            "all_preregistered_runs_integrity_pass":integrity,
            "run_disjoint_folds_within_same_renderer_source":bool(integrity),
            "coverage":fold_coverage,"candidate_coverage_met":bool(covered),
            "candidate_index":index,"candidate_index_records":len(index),
            "training_admitted":False,"visual_training_eligible_records":0,
            "causal_action_pairs":0,"causal_receipt_pairs":0,
            "limitations": [
                "Offline pins and attestations do not independently prove native execution or preregistration chronology; registry hash and source/helper pins must be retained before collection.",
                "Complete 4-scene shards do not demonstrate continuous 16-scene reliability.",
                "Exact RGB deduplication is not perceptual or near-duplicate detection; renderer/task-family correlation remains.",
                "Candidate floor is not deployment statistical qualification; even 3/3 positive checks has a 95% one-sided exact lower bound about 36.8%, under independent trials.",
                "Always-present page_flip lacks negative coverage in this renderer and needs a separate negative domain for deployment.",
                "All evidence is passive, not a causal verifier or task success benchmark.",
            ]}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",required=True,type=Path)
    p.add_argument("--registry",required=True,type=Path)
    p.add_argument("--expected-registry-sha256",required=True)
    p.add_argument("--expected-helper-sha256",required=True)
    p.add_argument("--expected-source-bundle-sha256",required=True)
    p.add_argument("--helper-binary",required=True,type=Path)
    p.add_argument("--source-bundle",type=Path,help="required exact canonical source bundle for P2 acquisition")
    p.add_argument("--source-root",type=Path,help="reviewed source tree for P2 acquisition")
    p.add_argument("--external-plan-dir",type=Path,help="canonical per-shard predeclared plans for P2 acquisition")
    a=p.parse_args()
    try:
        registry=strict_json(a.registry)
        # The v1 interface remains a Python unit-test contract; CLI acquisition
        # must use the distinct P2 registry/domain, not relabel old diagnostics.
        require(registry.get("schema")==P2_SCHEMA,"cli_requires_p2_acquisition_registry")
        report=audit_shards(a.root,registry,a.expected_registry_sha256,
                            a.expected_helper_sha256,a.expected_source_bundle_sha256,a.helper_binary,
                            source_bundle=strict_json(a.source_bundle) if a.source_bundle else None,
                            source_root=a.source_root,external_plan_root=a.external_plan_dir)
    except (ValueError,TypeError,KeyError,AttributeError,OSError) as exc:
        report={"candidate_index":[],"candidate_index_records":0,
                "training_admitted":False,"visual_training_eligible_records":0,
                "causal_action_pairs":0,"causal_receipt_pairs":0,
                "all_preregistered_runs_integrity_pass":False,"candidate_coverage_met":False,
                "faults":{str(exc) if isinstance(exc,InvalidShard) else "invalid_registry_or_pins":1}}
    print(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False))
    return 0 if report["candidate_coverage_met"] else 2


if __name__=="__main__":
    raise SystemExit(main())
