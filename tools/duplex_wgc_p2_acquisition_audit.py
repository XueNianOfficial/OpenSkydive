"""Independent per-run schema-3 P2 whole-run acquisition provenance audit.

The schema-2 WGC/P0/P2 diagnostic auditors remain separate and unchanged.
Only a newly captured, preregistered, complete four-scene, single-fold
acquisition can contribute a candidate to the registry-level aggregate.
This checker does not admit training or execute a helper/GUI/GPU.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import sys
import zipfile

import numpy as np

_ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(_ROOT),str(_ROOT/"tools")]
from duplex_passive_audit import canonical,finite,safe_record_path,InvalidPassiveRecord
from duplex_wgc_passive_audit import validate_entry,recorded_id,is_sha,TRANSFORM,BACKEND,INPUT_BACKEND,InvalidWgcRecord
from duplex_wgc_stage_trace_audit import (
    TRACE_VARIANT,MAX_TOTAL,TraceRejected,read_jsonl,load_optional_trace,validate_records,
    verify_trace_manifest,cross_bind,verify_helper_future_timeout,
)
from duplex_wgc_header_pulse_audit import (
    P2_HELPER_SHA256,SOURCE_FILES as P2_SOURCE_FILES,pulse_policy,read_pulse_trace,verify_summary,
    verify_requests,verify_observation,PulseRejected,
)

DOMAIN="native_singlewindow_wgc_p2_whole_run_passive_v1"
REGISTRY_SCHEMA="duplex_wgc_p2_whole_run_fold_registry_v2"
ASSIGNMENT_SCHEMA="duplex_wgc_p2_whole_run_fold_assignment_v2"
SOURCE_SCHEMA="duplex_wgc_p2_whole_run_source_bundle_v1"
CAPTURE_PLAN_SCHEMA="duplex_wgc_p2_whole_run_capture_plan_v1"
NAMESPACE="native_singlewindow_wgc_p2_whole_run_shards_v1"
PURPOSE="passive_localization_candidate_noncausal"
RUN_SIZE=4
DRAFT_PATH="research/duplex_wgc_whole4_registry_draft.json"
DRAFT_RAW_SHA256="7a5e0f341010125a4ba32423f4810d7e87314b1c52fb469ccde84d40bbb1e0a3"
DRAFT_TEMPLATE_SHA256="d61a0af76c09b47b9ba8f3d0f492b7eb79cf4670da1b1eb94a211524004b7bf5"
HISTORICAL_SEED_RANGES=((0,0),(41000,41999),(61000,61023),(82000,82009),(83000,83009),
    (91000,91999),(97000,97011),(128000,128005),(129000,129005),(310000,310143),(470000,470047))
SOURCE_FILES=P2_SOURCE_FILES|{"openskydive/duplex/passive_scene_wgc_shard.py",
                             "openskydive/duplex/passive_scene_wgc_shard_tk.py"}
CONTEXT_KEYS=("schema_version","run_id","domain","capture_backend","input_backend","helper_sha256",
              "coordinate_transform","pair_provenance","causal_transition_pairs","receipt_pairs",
              "capture_generation_proof","journal_policy","diagnostic_only","training_admissible","shard_assignment")
ENTRY_KEYS={"generation","spec","oracle","scene_digest","witness_hex","frame_ref","rgb_sha256","file_sha256",
            "capture_start","capture_end","persisted_at","before_generation","after_generation","ready_at",
            "deadline","accepted_at","wgc","ack_journal_ref","ack_journal_sha256","shard_assignment","training_admissible"}


class AcquisitionRejected(ValueError):
    pass


def need(condition,reason):
    if not condition:raise AcquisitionRejected(reason)


def strict_pairs(pairs):
    d={}
    for k,v in pairs:
        need(k not in d,"duplicate_JSON_key_in_acquisition_metadata")
        d[k]=v
    return d


def strict_json(path,cap=4_000_000):
    need(path.is_file() and path.stat().st_size<=cap,"missing_or_oversized_acquisition_metadata")
    return json.loads(path.read_text(encoding="utf-8-sig"),object_pairs_hook=strict_pairs)


def sha_file(path):
    return sha256(path.read_bytes()).hexdigest()


def strict_trace_keys(path,rows):
    # The lower-level diagnostic readers validate numeric/lifecycle schemas.
    # Acquisition additionally rejects ambiguous duplicate keys, even when an
    # attacker recomputes every file/hash and repeated values happen to agree.
    raw=path.read_bytes()
    exact=[json.loads(line,object_pairs_hook=strict_pairs) for line in raw.splitlines()]
    need(exact==rows,"acquisition_trace_parser_disagreement")


def pin_source_bundle(bundle,expected_source_sha,source_root):
    need(isinstance(bundle,dict) and set(bundle)=={"schema","source_sha256"}
         and bundle["schema"]==SOURCE_SCHEMA and is_sha(expected_source_sha)
         and sha256(canonical(bundle)).hexdigest()==expected_source_sha,"wrong_pinned_acquisition_source_bundle")
    pins=bundle["source_sha256"]
    need(isinstance(pins,dict) and set(pins)==SOURCE_FILES,"wrong_complete_24_acquisition_source_allowlist")
    workspace=Path(source_root).resolve()
    for name,dig in pins.items():
        need(is_sha(dig),"malformed_acquisition_source_hash")
        path=(workspace/name).resolve()
        need(path.is_relative_to(workspace) and path.is_file() and sha_file(path)==dig,"acquisition_source_file_pin_mismatch")
    return len(pins)


def verify_reviewed_draft(registry,source_root):
    base=Path(source_root).resolve();path=(base/DRAFT_PATH).resolve()
    need(path.is_relative_to(base) and path.is_file() and sha_file(path)==DRAFT_RAW_SHA256,
         "acquisition_reviewed_original_draft_raw_hash_mismatch")
    draft=strict_json(path)
    template=draft.get("registry_template")
    need(isinstance(template,dict) and sha256(canonical(template)).hexdigest()==DRAFT_TEMPLATE_SHA256
         and template.get("helper_sha256") is None and template.get("source_bundle_sha256") is None
         and all(registry.get(k)==template.get(k) for k in ("registry_id","shards","coverage_policy")),
         "acquisition_registry_differs_from_immutable_reviewed_draft_template")
    need(tuple(tuple(x) for x in draft["history"]["seed_ranges"])==HISTORICAL_SEED_RANGES,
         "acquisition_historical_seed_exclusion_changed")
    run_ids=set();shard_ids=set();scene_ids=set();seeds=set()
    for sh in registry["shards"]:
        rid,sid=sh["run_id"].casefold(),sh["shard_id"].casefold()
        need(rid not in run_ids and sid not in shard_ids,"acquisition_casefold_duplicate_run_or_shard")
        run_ids.add(rid);shard_ids.add(sid)
        for s in sh["scenes"]:
            seed=s["seed"];sid=s["scene_id"].casefold()
            need(all(type(s[k]) is int for k in ("seed","page","theme","slider_value"))
                 and 1<=seed<=2**31-1 and not any(lo<=seed<=hi for lo,hi in HISTORICAL_SEED_RANGES)
                 and isinstance(s["toggles"],list) and len(s["toggles"])==3 and all(type(x) is bool for x in s["toggles"])
                 and s["layout_family"] in ("left_narrow","left_wide","right_narrow","right_wide")
                 and s["font_family"] in ("Segoe UI","Tahoma","Arial","Calibri")
                 and seed not in seeds and sid not in scene_ids,"acquisition_historical_or_duplicate_or_noncanonical_scene")
            seeds.add(seed);scene_ids.add(sid)


def pin_registry_assignment(registry,shard,registry_sha,helper_sha,source_sha,source_root):
    # Lazy import: the registry aggregate consumes this per-run verifier.
    from duplex_shard_audit import validate_registry,assignment_for
    need(isinstance(registry,dict) and registry.get("schema")==REGISTRY_SCHEMA
         and registry.get("domain")==DOMAIN,"legacy_or_wrong_acquisition_registry_schema")
    need(isinstance(shard,dict) and registry.get("capture_backend")==BACKEND
         and registry.get("input_backend")==INPUT_BACKEND and registry.get("purpose")==PURPOSE,
         "wrong_whole_run_registry_backend_or_purpose")
    actual_shards=validate_registry(registry,registry_sha,helper_sha,source_sha)
    # Independently enforce exact four and homogeneous folds even if an older
    # registry validator is imported; no diagnostic registry is accepted.
    need(isinstance(actual_shards,list) and len(actual_shards)==12
         and all(sum(x["fold"]==f for x in actual_shards)==6 for f in ("train","val"))
         and all(len(x["scenes"])==RUN_SIZE for x in actual_shards)
         and sum(x==shard for x in actual_shards)==1,"acquisition_registry_not_exact_twelve_whole_four_runs")
    need(set(shard)=={"shard_id","run_id","fold","scenes"} and recorded_id(shard["shard_id"])
         and recorded_id(shard["run_id"]) and shard["fold"] in ("train","val")
         and isinstance(shard["scenes"],list) and len(shard["scenes"])==RUN_SIZE
         and all(s.get("split")==shard["fold"] for s in shard["scenes"]),
         "not_exact_four_same_fold_acquisition")
    expected={"schema":ASSIGNMENT_SCHEMA,"registry_id":registry["registry_id"],"registry_sha256":registry_sha,
        "shard_id":shard["shard_id"],"run_id":shard["run_id"],"whole_run_fold":shard["fold"],"purpose":PURPOSE,
        "diagnostic_only":False,"helper_sha256":helper_sha,"source_bundle_sha256":source_sha,
        "planned_scenes_sha256":sha256(canonical(shard["scenes"])).hexdigest()}
    verify_reviewed_draft(registry,source_root)
    assignment=assignment_for(registry,shard,registry_sha)
    need(assignment==expected and assignment.get("diagnostic_only") is False,"acquisition_assignment_registry_mismatch")
    return expected


def pin_capture_plan(external_plan,shard,assignment,bundle,helper_sha):
    p=Path(external_plan)
    actual=strict_json(p,1_000_000)
    exact={"schema":CAPTURE_PLAN_SCHEMA,"selected_specs":shard["scenes"],"stage_helper_sha256":helper_sha,
           "header_pulse_policy":pulse_policy(),"training_admissible":False,"shard_assignment":assignment,
           "source_sha256":bundle["source_sha256"],"max_seconds":14}
    raw=p.read_bytes()
    need(actual==exact and actual.get("training_admissible") is False
         and actual["shard_assignment"].get("diagnostic_only") is False
         and raw==canonical(exact)+b"\n","acquisition_external_plan_not_exact_canonical_preregistered_object")
    return sha256(raw).hexdigest()


def acquisition_context(plan,manifest,assignment,helper_sha):
    expected={"schema_version":3,"run_id":assignment["run_id"],"domain":DOMAIN,"capture_backend":BACKEND,
              "input_backend":INPUT_BACKEND,"helper_sha256":helper_sha,"coordinate_transform":TRANSFORM,
              "pair_provenance":"none_passive_localization","causal_transition_pairs":0,"receipt_pairs":0,
              "capture_generation_proof":"one-slot immutable READY + actual WGC marker/QPC + exact owner/provider session binding",
              "journal_policy":"Durable accepted-ACK files are diagnostic without a verified complete final manifest; incomplete runs are not training data",
              "diagnostic_only":False,"training_admissible":False,"shard_assignment":assignment}
    for x in (plan,manifest):
        need(isinstance(x,dict) and all(x.get(k)==v for k,v in expected.items())
             and type(x.get("schema_version")) is int and x.get("diagnostic_only") is False
             and x.get("training_admissible") is False and x.get("shard_assignment",{}).get("diagnostic_only") is False
             and type(x.get("causal_transition_pairs")) is int and type(x.get("receipt_pairs")) is int
             and "diagnostic" not in x,"legacy_diagnostic_relabel_or_wrong_schema3_acquisition_context")
    return expected


def validate_run_inventory(root,plan,manifest,shard,assignment):
    specs=shard["scenes"];fold=shard["fold"]
    need(plan.get("scenes")==specs and plan.get("planned_count")==manifest.get("planned_count")==RUN_SIZE,
         "wrong_exact_preregistered_acquisition_scene_inventory")
    accepted=manifest.get("accepted_frames")
    need(manifest.get("complete") is True and isinstance(accepted,list) and len(accepted)==RUN_SIZE
         and manifest.get("accepted_count")==manifest.get("ack_journal_count")==RUN_SIZE,
         "incomplete_or_failed_acquisition_prefix_not_candidate")
    need(manifest.get("train_frames")== (RUN_SIZE if fold=="train" else 0)
         and manifest.get("val_frames")== (RUN_SIZE if fold=="val" else 0)
         and all(type(manifest.get(k)) is int for k in ("planned_count","train_frames","val_frames","accepted_count","ack_journal_count")),
         "single_fold_acquisition_inventory_mismatch")
    need(manifest.get("training_admissible") is False
         and manifest.get("training_admissibility")=="Requires separate independent audit and sufficient qualified coverage"
         and manifest.get("diagnostic_failed") is False and manifest.get("worker_still_live_at_shutdown") is False
         and manifest.get("abort_reason")=="","acquisition_unsafe_shutdown_or_premature_training_claim")
    ev=manifest.get("events")
    need(isinstance(ev,list) and bool(ev) and all(isinstance(x,dict) and type(x.get("generation")) is int
         and finite(x.get("at")) and isinstance(x.get("kind"),str) and isinstance(x.get("detail"),str) for x in ev)
         and all(a["at"]<=b["at"] for a,b in zip(ev,ev[1:]))
         and ev[-1]["kind"]=="complete" and not any(x["kind"]=="abort" for x in ev),
         "acquisition_missing_clean_ordered_FSM_completion")
    need(all(isinstance(e,dict) and set(e)==ENTRY_KEYS and e.get("generation")==i+1
         and e.get("spec")==specs[i] and e.get("shard_assignment")==assignment
         and e.get("training_admissible") is False and e["shard_assignment"].get("diagnostic_only") is False for i,e in enumerate(accepted)),
         "acquisition_accepted_assignment_generation_or_scene_mismatch")
    for sub,refs in (("frames",[e["frame_ref"] for e in accepted]),("ack_journal",[e["ack_journal_ref"] for e in accepted])):
        directory=root/sub
        need(directory.is_dir() and len(set(refs))==RUN_SIZE
             and {x.relative_to(root).as_posix() for x in directory.iterdir()}==set(refs),
             "acquisition_orphan_missing_duplicate_or_unacknowledged_artifact")
    return accepted,ev


def verify_records(root,accepted,specs,context,ev,shard):
    rows=[];seen=set();owner=session=None;prev_frame=prev_end=-1;prev_ack=-float("inf")
    for e in accepted:
        # The legacy low-level validator checks exact marker/crop/pixel hashes,
        # independent labels, own HWND+session/QPC, NPZ/journal context. It
        # receives explicit schema3 context; legacy context_for is not used.
        row=validate_entry(root,e,specs,context)
        g=row["generation"]
        need(g==len(rows)+1 and row["spec"]["split"]==shard["fold"]
             and row["rgb_sha256"] not in seen,"duplicate_or_wrong_single_fold_acquisition_RGB")
        need(row["qpc_frame"]>prev_frame and row["qpc_start"]>=prev_end
             and row["times"][0]>prev_ack,"acquisition_nonmonotonic_capture_QPC")
        if owner is None:owner,session=row["owner"],row["session_id"]
        need(owner==row["owner"] and session==row["session_id"],"acquisition_exact_owner_session_changed")
        timestamps=[]
        for kind in ("render_applied","witness_rendered","ready_published","ack_accepted"):
            found=[x["at"] for x in ev if x["generation"]==g and x["kind"]==kind]
            need(len(found)==1,"acquisition_missing_or_duplicate_FSM_event")
            timestamps.append(found[0])
        need(timestamps==sorted(timestamps) and timestamps[1]<=row["times"][0]<=timestamps[2]<=timestamps[3]
             and row["times"][4]<=timestamps[3]<row["times"][5],"acquisition_FSM_event_time_conflict")
        path=safe_record_path(root,e["frame_ref"],g)
        with np.load(path,allow_pickle=False) as data:
            meta=json.loads(str(data["meta"].item()),object_pairs_hook=strict_pairs)
        need(meta.get("diagnostic_only") is False and meta.get("training_admissible") is False and meta.get("shard_assignment")==context["shard_assignment"]
             and "diagnostic" not in meta,"acquisition_NPZ_assignment_or_diagnostic_relabel")
        jp=(root/e["ack_journal_ref"]).resolve();journal=strict_json(jp)
        need(journal.get("diagnostic_only") is False and journal.get("training_admissible") is False and journal.get("shard_assignment")==context["shard_assignment"]
             and journal.get("accepted",{}).get("shard_assignment")==context["shard_assignment"]
             and journal.get("accepted",{}).get("training_admissible") is False and "diagnostic" not in journal,"acquisition_ACK_journal_assignment_or_diagnostic_relabel")
        rows.append({"shard_id":shard["shard_id"],"run_id":shard["run_id"],"session_id":row["session_id"],
            "owner_process":[owner["pid"],owner["creation_filetime"]],"fold":shard["fold"],"generation":g,
            "spec":row["spec"],"visible_targets":row["visible_targets"],"valid_boxes":row["valid_boxes"],
            "rgb_sha256":row["rgb_sha256"],"file_sha256":e["file_sha256"],
            "ack_journal_sha256":e["ack_journal_sha256"],"scene_digest":e["scene_digest"],
            "frame_ref":e["frame_ref"],"ack_journal_ref":e["ack_journal_ref"]})
        seen.add(row["rgb_sha256"]);prev_frame=row["qpc_frame"];prev_end=row["qpc_end"];prev_ack=row["times"][4]
    need(len(rows)==RUN_SIZE,"acquisition_verified_record_count_mismatch")
    return rows


def verify_telemetry(root,plan,manifest,external_plan,plan_sha,helper_sha,accepted):
    stage_ctx={"variant":TRACE_VARIANT,"source_plan_sha256":plan_sha,"helper_sha256":helper_sha,
               "trace_file":"native_stage_trace.jsonl","trace_manifest":"stage_trace_manifest.json",
               "diagnostic_only":True,"training_admissible":False}
    pulse_ctx={"source_plan_sha256":plan_sha,"helper_sha256":helper_sha,**pulse_policy()}
    for x in (plan,manifest):
        need(x.get("stage_instrumentation")==stage_ctx and x.get("header_pulse_instrumentation")==pulse_ctx,
             "acquisition_telemetry_not_bound_to_exact_external_plan")
        need(x["stage_instrumentation"].get("diagnostic_only") is True
             and x["stage_instrumentation"].get("training_admissible") is False
             and x["header_pulse_instrumentation"].get("diagnostic_only") is True
             and x["header_pulse_instrumentation"].get("training_admissible") is False,
             "acquisition_telemetry_scope_mismatch")
    stage_path=root/"native_stage_trace.jsonl";meta_path=root/"stage_trace_manifest.json"
    need(stage_path.is_file() and stage_path.stat().st_size<=MAX_TOTAL*2048 and meta_path.is_file()
         and meta_path.stat().st_size<=65536,"acquisition_missing_or_oversized_native_stage_trace")
    raw=stage_path.read_bytes();native=read_jsonl(stage_path);meta_bytes=meta_path.read_bytes();meta=strict_json(meta_path,65536)
    gui=load_optional_trace(root/"gui_trace.jsonl","kind");provider=load_optional_trace(root/"provider_trace.jsonl","stage")
    for path,rows in ((stage_path,native),(root/"gui_trace.jsonl",gui),(root/"provider_trace.jsonl",provider)):
        strict_trace_keys(path,rows)
    need(not any(x["stage"] in ("provider_failure","writer_failure","provider_close_failure","provider_qpc_rejection",
                                "provider_helper_future_rejection") for x in provider),
         "acquisition_complete_contains_native_or_provider_failure")
    reports,run,session=validate_records(native,helper_sha,expected_run=manifest["run_id"])
    stage_summary=verify_trace_manifest(meta,native,raw,helper_sha,manifest,plan,Path(external_plan),provider,gui,reports,meta_bytes)
    need(stage_summary["trace_stream_drained"] and stage_summary["trace_all_expected_generations_terminal"]
         and stage_summary["expected_generation_count"]==stage_summary["terminal_generation_count"]==RUN_SIZE
         and all(r["terminal"]=="frame_emitted" for r in reports),"acquisition_stage_not_complete_four_terminal_EMITs")
    abort=cross_bind(manifest,native,reports,provider,gui)
    need(abort.get("kind")=="no_gui_abort" and not verify_helper_future_timeout(manifest,native,reports,provider,gui,helper_sha),
         "acquisition_complete_contains_abort_or_rejected_helper")
    pulse_raw,pulse_rows=read_pulse_trace(root/"header_pulse_trace.jsonl");verify_summary(manifest,pulse_raw,pulse_rows)
    strict_trace_keys(root/"header_pulse_trace.jsonl",pulse_rows)
    requests,request_stats=verify_requests(pulse_rows,native,manifest,plan,gui,helper_sha,provider)
    observations=[]
    for e in accepted:
        path=safe_record_path(root,e["frame_ref"],e["generation"])
        with np.load(path,allow_pickle=False) as z:
            hdr=z["witness_rgb"];npz_metadata=json.loads(str(z["meta"].item()),object_pairs_hook=strict_pairs)
        observations.append(verify_observation(e,hdr,npz_metadata.get("header_pulse_observation"),requests))
    return {"stage_trace_verified":True,"stage_record_count":len(native),"stage_durable_count":meta["durable_count"],
            "all_four_terminal_EMITs":True,"stage_summary":stage_summary,"pulse_trace_verified":True,
            "pulse_request_count":len(pulse_rows),"pulse_statistics":request_stats,"pulse_observations":observations,
            "positive_post_discard_correlated_count":sum(x["post_discard_pulse_correlated"] for x in observations),
            "scope":"Strict stage/ACK and actual cropped-header proof; positive pulse is observational, not required for localization or causal proof."}


def audit_acquisition(root,registry,shard,expected_registry_sha,expected_helper_sha,expected_source_sha,
                      helper_binary,source_bundle,source_root,external_plan):
    """Return PASS rows only for an exact complete four-scene candidate run.

    Registry-level aggregation, cross-run pixel/identity/fold disjointness
    and coverage are separate. This never grants training permission.
    """
    root=Path(root)
    out={"schema":"duplex_wgc_p2_acquisition_independent_audit_v1","domain":DOMAIN,
         "artifact":root.name,"candidate_run_valid":False,"verified_rows":[],"training_admitted":False,
         "training_eligible_records":0,"causal_transition_pairs":0,"receipt_pairs":0,
         "scope":"Offline per-run candidate provenance only; aggregate admission separate."}
    try:
        need(expected_helper_sha==P2_HELPER_SHA256 and helper_binary is not None
             and Path(helper_binary).name.casefold()=="openskydive_wgc_owned.exe"
             and Path(helper_binary).is_file() and sha_file(Path(helper_binary))==expected_helper_sha,
             "acquisition_reviewed_actual_helper_binary_hash_mismatch")
        n=pin_source_bundle(source_bundle,expected_source_sha,source_root)
        assign=pin_registry_assignment(registry,shard,expected_registry_sha,expected_helper_sha,expected_source_sha,source_root)
        resolved=root.resolve()
        need(resolved.is_dir() and resolved.name==assign["shard_id"] and resolved.parent.name==assign["registry_id"]
             and resolved.parent.parent.name==NAMESPACE,"acquisition_output_namespace_or_shard_identity_mismatch")
        plan_sha=pin_capture_plan(external_plan,shard,assign,source_bundle,expected_helper_sha)
        planned=strict_json(root/"planned_manifest.json")
        manifest=strict_json(root/"manifest.json")
        out["declared_accepted_records"]=manifest.get("accepted_count")
        context=acquisition_context(planned,manifest,assign,expected_helper_sha)
        accepted,events=validate_run_inventory(root,planned,manifest,shard,assign)
        verified=verify_records(root,accepted,shard["scenes"],context,events,shard)
        telemetry=verify_telemetry(root,planned,manifest,external_plan,plan_sha,expected_helper_sha,accepted)
        out.update(candidate_run_valid=True,verified_rows=verified,verified_acknowledged_records=RUN_SIZE,
                   unique_RGB_records=RUN_SIZE,orphan_frames=0,orphan_journals=0,faults={},shard_assignment=assign,
                   source_pins_verified=n,reviewed_draft_raw_sha256=DRAFT_RAW_SHA256,
                   reviewed_draft_template_sha256=DRAFT_TEMPLATE_SHA256,
                   helper_binary_hash_reverified=True,external_capture_plan_sha256=plan_sha,
                   manifest_complete=True,manifest_sha256=sha_file(root/"manifest.json"),telemetry=telemetry)
    except (AcquisitionRejected,InvalidWgcRecord,InvalidPassiveRecord,PulseRejected,TraceRejected,
            ValueError,TypeError,KeyError,AttributeError,OSError,EOFError,zipfile.BadZipFile) as exc:
        out.update(candidate_run_valid=False,verified_rows=[],faults={str(exc) or "invalid_acquisition":1},
                   verified_acknowledged_records=0,unique_RGB_records=0)
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",type=Path,required=True)
    p.add_argument("--registry",type=Path,required=True)
    p.add_argument("--shard-id",required=True)
    p.add_argument("--expected-registry-sha256",required=True)
    p.add_argument("--expected-helper-sha256",required=True)
    p.add_argument("--expected-source-bundle-sha256",required=True)
    p.add_argument("--helper-binary",type=Path,required=True)
    p.add_argument("--source-bundle",type=Path,required=True)
    p.add_argument("--source-root",type=Path,default=_ROOT)
    p.add_argument("--external-plan",type=Path,required=True)
    p.add_argument("--report",type=Path)
    a=p.parse_args()
    try:
        registry=strict_json(a.registry);bundle=strict_json(a.source_bundle)
        shards=[s for s in registry["shards"] if s["shard_id"]==a.shard_id]
        need(len(shards)==1,"requested_shard_not_unique_in_pinned_registry")
        out=audit_acquisition(a.dataset,registry,shards[0],a.expected_registry_sha256,a.expected_helper_sha256,
                             a.expected_source_bundle_sha256,a.helper_binary,bundle,a.source_root,a.external_plan)
    except (AcquisitionRejected,KeyError,TypeError,ValueError,OSError) as exc:
        out={"candidate_run_valid":False,"verified_rows":[],"training_admitted":False,
             "training_eligible_records":0,"faults":{str(exc):1}}
    text=json.dumps(out,indent=2);print(text)
    if a.report:a.report.write_text(text+"\n",encoding="utf-8")
    return 0 if out["candidate_run_valid"] else 1


if __name__=="__main__":
    raise SystemExit(main())
