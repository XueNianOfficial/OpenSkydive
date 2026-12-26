"""Independent offline P2 owned-header-pulse diagnostic audit.

No native capture, input, helper execution, Tk or GPU. A valid request is
not proof of paint/presentation; only a positive ID decoded from captured
header pixels and linked to a new strict-QPC frame is recovery evidence.
This never admits training records or diagnoses a compositor/root cause.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
import sys

import numpy as np

_ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(_ROOT),str(_ROOT/"tools")]
from duplex_passive_audit import canonical,expected_arrays,read_marker,safe_record_path,InvalidPassiveRecord
from duplex_wgc_stage_trace_audit import stage_audit,read_jsonl,load_optional_trace,TraceRejected

VARIANT="wgc_gui_header_pulse_p2_v1"
P2_HELPER_SHA256="75093dea61bd0bb98ec5b0a2471de065e7d8eebec42eb3c97a51585145982029"
TRACE_FILE="header_pulse_trace.jsonl"
SOURCE_FILES={
    "tools/native_wgc_helper/wgc_owned_helper.cpp","tools/native_wgc_helper/stage_trace_policy.h",
    "tools/native_wgc_helper/stage_trace_policy_test.cpp","tools/native_wgc_helper/build.ps1",
    "tools/native_wgc_helper/strict_qpc_policy.h","tools/native_wgc_helper/strict_qpc_policy_test.cpp",
    "openskydive/duplex/wgc_owned_provider.py","openskydive/duplex/wgc_owned_stage_provider.py",
    "openskydive/duplex/passive_scene_wgc.py","openskydive/duplex/passive_scene_wgc_tk.py",
    "openskydive/duplex/__init__.py","openskydive/duplex/passive_scene_wgc_manifest.py",
    "openskydive/duplex/passive_scene_runner.py","openskydive/duplex/passive_scene_tk.py",
    "openskydive/duplex/passive_scene_capture.py","openskydive/duplex/native_guard.py",
    "openskydive/duplex/passive_scene_wgc_pulse.py","openskydive/duplex/win32_driver.py",
    "openskydive/__init__.py","openskydive/studio/__init__.py","openskydive/studio/capture.py",
    "openskydive/continuum/__init__.py",
}
TICKS=10_000_000
PERIOD=0.125
MAX_PULSES=8
MAX_GENS=16
MAX_RECORDS=MAX_PULSES*MAX_GENS
MAX_LINE_BYTES=8192
TAIL=2_000_000
WORK_RESERVE=500_000
BLOCKS=tuple((2+10*i,1,10+10*i,5) for i in range(8))
COLORS=((32,48,64),(224,208,192))
BASE_COLORS=((224,32,176),(24,232,208))
SPEC_KEYS={"scene_id","split","seed","layout_family","font_family","app","state","page","theme","slider_value","toggles"}
ORACLE_KEYS={"scene_id","app","state","page","layout_family","font_family","targets","content_size"}
ROW_KEYS={"schema_version","run_id","session_id","helper_sha256","generation","pulse_id","scene_digest","ready_spec","ready_oracle",
          "ready_qpc_100ns","deadline_qpc_100ns","work_deadline_qpc_100ns","trigger_sequence","trigger_qpc_100ns",
          "rejected_frame_qpc_100ns","rejected_capture_end_qpc_100ns","requested_at","requested_qpc_100ns","bits"}
OBS_KEYS={"pulse_id","requested_qpc_100ns","trigger_sequence","frame_qpc_100ns","post_discard_pulse_correlated"}


class PulseRejected(ValueError):
    pass


def need(condition,reason):
    if not condition:raise PulseRejected(reason)


def is_hash(value):
    return isinstance(value,str) and len(value)==64 and all(c in "0123456789abcdef" for c in value)


def finite(value):
    return type(value) in (int,float) and math.isfinite(value)


def exact_int(value):
    return type(value) is int and 0<=value<=2**64-1


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def pulse_policy():
    return {"variant":VARIANT,"trace_file":TRACE_FILE,"blocks_xyxy":[list(x) for x in BLOCKS],
            "colors_rgb":[list(x) for x in COLORS],"period_ms":125,"max_pulses_per_generation":MAX_PULSES,
            "tail_reserve_100ns":TAIL,"trigger":"first_validated_future_discard_same_ready",
            "trace_scope":"request_only_no_compositor_presentation_claim",
            "diagnostic_only":True,"training_admissible":False}


def codeword(pulse_id):
    need(type(pulse_id) is int and 1<=pulse_id<=MAX_PULSES,"invalid_pulse_id")
    # Enumerate the parity of only the three input bits. No producer decoder.
    return [sum(((pulse_id-1)>>b & 1)*(i>>b & 1) for b in range(3))%2 for i in range(8)]


def matches(patch,color):
    return bool(np.all(np.abs(patch.astype(np.int16)-np.asarray(color,dtype=np.int16))<=24))


def decode_header(header,witness):
    need(isinstance(header,np.ndarray) and header.shape==(24,960,3) and header.dtype==np.uint8,
         "invalid_P2_header_RGB_shape_or_dtype")
    need(read_marker(header)==witness,"P2_immutable_center_witness_mismatch")
    bits=[int(ch) for ch in f"{int(witness,16):048b}"]
    base=np.repeat(np.asarray([BASE_COLORS[x] for x in bits],dtype=np.int16),20,axis=0)
    base=np.broadcast_to(base[None,:,:],header.shape)
    mask=np.zeros((24,960),dtype=bool)
    active=[];baseline=[]
    for x0,y0,x1,y1 in BLOCKS:
        need(0<=y0<y1<=5<8 and x0//20==(x1-1)//20,"P2_block_overlaps_marker_or_content")
        mask[y0:y1,x0:x1]=True
        patch=header[y0+1:y1-1,x0+2:x1-2]
        baseline.append(matches(patch,BASE_COLORS[bits[x0//20]]))
        hits=[i for i,c in enumerate(COLORS) if matches(patch,c)]
        active.append(hits[0] if len(hits)==1 else -1)
    diff=np.max(np.abs(header.astype(np.int16)-base),axis=2)
    need(bool(np.all(diff[~mask]<=24)),"P2_nonpulse_header_pixels_changed")
    changed=int(np.count_nonzero(diff[~mask]))
    if all(baseline):
        need(bool(np.all(diff[mask]<=24)),"P2_partial_or_ambiguous_baseline_block")
        pulse_id=0
    else:
        need(all(x>=0 for x in active),"P2_mixed_or_unrecognized_pulse")
        candidates=[i for i in range(1,MAX_PULSES+1) if codeword(i)==active]
        need(len(candidates)==1,"P2_pulse_checksum_invalid")
        pulse_id=candidates[0]
        # Filled rectangles with no border should remain inside their declared
        # mask. Validate the full block, not just the producer's inner sample.
        for i,(x0,y0,x1,y1) in enumerate(BLOCKS):
            need(matches(header[y0:y1,x0:x1],COLORS[active[i]]),"P2_partial_active_block_pixels")
    return {"pulse_id":pulse_id,"immutable_marker_verified":True,"nonpulse_header_pixel_count":int((~mask).sum()),
            "nonpulse_header_pixels_over24":0,"nonpulse_header_pixels_nonexact":changed,
            "declared_pulse_mask_pixels":int(mask.sum()),"pulse_mask_outside_crop":True}


def read_pulse_trace(path):
    need(path.is_file() and path.stat().st_size<=MAX_RECORDS*(MAX_LINE_BYTES+1),"P2_trace_missing_or_over_size_bound")
    raw=path.read_bytes()
    if raw:need(raw.endswith(b"\n"),"P2_trace_not_terminated")
    lines=raw.splitlines()
    need(len(lines)<=MAX_RECORDS and all(0<len(x)<=MAX_LINE_BYTES for x in lines),"P2_trace_line_or_count_cap")
    try:rows=[json.loads(line) for line in lines]
    except (ValueError,UnicodeDecodeError) as exc:raise PulseRejected("P2_malformed_pulse_trace_JSON") from exc
    return raw,rows


def validate_context(manifest,planned,source_plan,expected_hash,source_root):
    need(expected_hash==P2_HELPER_SHA256 and manifest.get("helper_sha256")==expected_hash,
         "P2_wrong_reviewed_helper")
    need(source_plan is not None and source_plan.is_file() and source_plan.stat().st_size<=1_000_000,
         "P2_external_frozen_plan_missing")
    plan_bytes=source_plan.read_bytes(); plan=read_json(source_plan); plan_sha=sha256(plan_bytes).hexdigest()
    policy=pulse_policy()
    need(isinstance(plan,dict) and plan.get("header_pulse_policy")==policy
         and plan["header_pulse_policy"].get("diagnostic_only") is True
         and plan["header_pulse_policy"].get("training_admissible") is False
         and plan.get("stage_helper_sha256")==expected_hash and plan.get("training_admissible") is False,
         "P2_frozen_policy_or_training_scope_mismatch")
    expected={"source_plan_sha256":plan_sha,"helper_sha256":expected_hash,**policy}
    for inventory in (planned,manifest):
        context=inventory.get("header_pulse_instrumentation")
        need(isinstance(context,dict) and context==expected and context.get("diagnostic_only") is True
             and context.get("training_admissible") is False and
             inventory.get("stage_instrumentation",{}).get("source_plan_sha256")==plan_sha,
             "P2_manifest_pulse_context_not_pinned_to_same_stage_plan")
    need(manifest.get("training_admissible") is False and manifest.get("diagnostic_failed") is False
         and manifest.get("worker_still_live_at_shutdown") is False,"P2_diagnostic_or_shutdown_scope_invalid")
    pins=plan.get("source_sha256")
    need(isinstance(pins,dict) and set(pins)==SOURCE_FILES,"P2_exact_external_source_pin_inventory_mismatch")
    source_root=source_root.resolve()
    for ref,digest in pins.items():
        need(isinstance(ref,str) and is_hash(digest),"P2_bad_source_pin")
        source=(source_root/ref).resolve()
        need(source.is_relative_to(source_root) and source.is_file() and sha256(source.read_bytes()).hexdigest()==digest,
             "P2_frozen_source_pin_mismatch")
    scenes=plan.get("selected_specs",plan.get("scenes"))
    need(isinstance(scenes,list) and 1<=len(scenes)<=MAX_GENS and planned.get("scenes")==scenes
         and len(scenes)==planned.get("planned_count")==manifest.get("planned_count"),"P2_frozen_scene_inventory_mismatch")
    return {"source_plan_sha256":plan_sha,"source_pins_verified":len(pins),"scene_count":len(scenes),"policy":policy}


def verify_summary(manifest,raw,rows):
    summary=manifest.get("header_pulse_trace")
    need(isinstance(summary,dict) and set(summary)=={"sha256","record_count","durable_count"}
         and summary.get("sha256")==sha256(raw).hexdigest()
         and type(summary.get("record_count")) is int and summary["record_count"]==len(rows)
         and type(summary.get("durable_count")) is int and summary["durable_count"]==len(rows),
         "P2_final_pulse_trace_hash_count_or_durable_mismatch")


def verify_ready_digest(spec,oracle,digest,planned_spec):
    need(isinstance(spec,dict) and set(spec)==SPEC_KEYS and spec==planned_spec
         and isinstance(oracle,dict) and set(oracle)==ORACLE_KEYS,"P2_READY_spec_not_exact_frozen_scene")
    need(all(oracle[k]==spec[k] for k in ("scene_id","app","state","page","layout_family","font_family")),
         "P2_READY_oracle_semantics_mismatch")
    expected_arrays(oracle)
    need(is_hash(digest) and sha256(canonical({"spec":spec,"oracle":oracle})).hexdigest()==digest,
         "P2_READY_scene_digest_recomputation_mismatch")


def verify_requests(rows,stage_rows,manifest,planned,gui,expected_hash,provider=None):
    need(isinstance(rows,list) and len(rows)<=MAX_RECORDS,"P2_request_count_cap")
    stage_by_seq={x["sequence"]:x for x in stage_rows}
    first_discard={}
    for x in stage_rows:
        if (x["stage"],x["phase"])==("future_discard","X"):
            first_discard.setdefault(x["generation"],x)
    groups=defaultdict(list);last_at=-1.;last_generation=0
    requests={}
    accepted={e["generation"]:e for e in manifest.get("accepted_frames",[])}
    for row in rows:
        need(isinstance(row,dict) and set(row)==ROW_KEYS and type(row["schema_version"]) is int
             and row["schema_version"]==1,"P2_request_schema_mismatch")
        ints=("generation","pulse_id","ready_qpc_100ns","deadline_qpc_100ns","work_deadline_qpc_100ns","trigger_sequence",
              "trigger_qpc_100ns","rejected_frame_qpc_100ns","rejected_capture_end_qpc_100ns","requested_qpc_100ns")
        need(all(exact_int(row[k]) for k in ints) and finite(row["requested_at"]),"P2_request_bad_numeric_type")
        g,pid=row["generation"],row["pulse_id"];at,q=row["requested_at"],row["requested_qpc_100ns"]
        need(1<=g<=len(planned["scenes"])<=MAX_GENS and g>=last_generation and at>=last_at,
             "P2_request_generation_or_time_reorder")
        need(row["bits"]==codeword(pid) and all(type(x) is int for x in row["bits"]),"P2_request_codeword_mismatch")
        tr=stage_by_seq.get(row["trigger_sequence"])
        need(tr is not None and first_discard.get(g)==tr,"P2_request_missing_first_validated_future_discard")
        need((row["run_id"],row["session_id"],row["helper_sha256"],g)==
             (tr["run_id"],tr["session_id"],tr["helper_sha256"],tr["generation"])
             and row["run_id"]==manifest.get("run_id") and row["helper_sha256"]==expected_hash,
             "P2_request_run_session_helper_or_generation_mismatch")
        need(tuple(row[k] for k in ("ready_qpc_100ns","deadline_qpc_100ns","work_deadline_qpc_100ns",
                "trigger_qpc_100ns","rejected_frame_qpc_100ns","rejected_capture_end_qpc_100ns"))==
             tuple(tr[k] for k in ("ready_qpc_100ns","deadline_qpc_100ns","work_deadline_qpc_100ns","qpc_100ns","arg0","arg1")),
             "P2_request_numeric_trigger_or_READY_mismatch")
        ready,deadline,work=row["ready_qpc_100ns"],row["deadline_qpc_100ns"],row["work_deadline_qpc_100ns"]
        need(deadline-work==WORK_RESERVE and q==math.ceil(at*TICKS)
             and ready<=row["rejected_capture_end_qpc_100ns"]<row["rejected_frame_qpc_100ns"]<q<work-TAIL
             and at>=tr["parent_received_at"],"P2_request_before_trigger_or_after_work_tail")
        ready_events=[x for x in gui if x["generation"]==g and x["kind"]=="ready_published"]
        terminal=[x for x in gui if x["generation"]==g and x["kind"] in ("ack_accepted","abort")]
        later_ready=[x for x in gui if x["generation"]>g and x["kind"]=="ready_published"]
        need(len(ready_events)==1 and len(terminal)==1 and at>=ready_events[0]["at"] and at<terminal[0]["at"]
             and all(at<x["at"] for x in later_ready),"P2_request_issued_after_terminal_cancel_or_stale_READY")
        if provider is not None:
            queued=[x for x in provider if x["generation"]==g and x["stage"]=="ack_queued"]
            need(len(queued)<=1 and all(at<x["at"] for x in queued),
                 "P2_request_issued_after_provider_ACK_queue_boundary")
        verify_ready_digest(row["ready_spec"],row["ready_oracle"],row["scene_digest"],planned["scenes"][g-1])
        if g in accepted:
            e=accepted[g]
            need((row["ready_spec"],row["ready_oracle"],row["scene_digest"])==(e["spec"],e["oracle"],e["scene_digest"]),
                 "P2_request_accepted_READY_proof_mismatch")
        old=groups[g][-1] if groups[g] else None
        need(pid==len(groups[g])+1 and (old is None or q>old["requested_qpc_100ns"]
             and at+1e-7>=old["requested_at"]+PERIOD and row["scene_digest"]==old["scene_digest"]
             and row["trigger_sequence"]==old["trigger_sequence"]),"P2_request_duplicate_out_of_order_or_cadence_violation")
        requests[(g,pid)]=row;groups[g].append(row);last_at=at;last_generation=g
    return requests,{"request_count":len(rows),"requested_generations":sorted(groups),
             "request_count_per_generation":{str(g):len(group) for g,group in sorted(groups.items())},
             "native_future_discard_generations":sorted(first_discard),
             "triggered_generations_without_request":sorted(set(first_discard)-set(groups)),
             "request_only_scope":"Request timestamp precedes paint API; no unstamped paint completion/presentation claim.",
             "failed_generation_READY_digest_scope":"Recomputed frozen SceneSpec + recorded immutable oracle digest, not proof of uncaptured pixels."}


def verify_observation(entry,header,observation,requests):
    g=entry["generation"];w=entry["wgc"];frame=w["qpc_frame_100ns"]
    decoded=decode_header(header,entry["witness_hex"]);pid=decoded["pulse_id"]
    expected={"pulse_id":pid,"requested_qpc_100ns":None,"trigger_sequence":None,
              "frame_qpc_100ns":frame,"post_discard_pulse_correlated":False}
    need(isinstance(observation,dict) and set(observation)==OBS_KEYS
         and type(observation["pulse_id"]) is int and type(observation["frame_qpc_100ns"]) is int
         and type(observation["post_discard_pulse_correlated"]) is bool,"P2_bad_NPZ_pulse_observation_schema")
    if pid:
        row=requests.get((g,pid))
        need(row is not None,"P2_captured_pulse_not_issued_this_READY")
        need(row["scene_digest"]==entry["scene_digest"] and row["ready_spec"]==entry["spec"] and row["ready_oracle"]==entry["oracle"]
             and (row["run_id"],row["session_id"],row["helper_sha256"])==(w["run_id"],w["session_id"],w["helper_sha256"])
             and row["ready_qpc_100ns"]==math.ceil(entry["ready_at"]*TICKS)
             and row["deadline_qpc_100ns"]==math.floor(entry["deadline"]*TICKS)
             and row["rejected_frame_qpc_100ns"]<row["requested_qpc_100ns"]<=frame<=w["qpc_capture_end_100ns"],
             "P2_captured_pulse_not_new_strict_QPC_frame_or_READY_mismatch")
        expected.update(requested_qpc_100ns=row["requested_qpc_100ns"],trigger_sequence=row["trigger_sequence"],
                        post_discard_pulse_correlated=True)
    need(observation==expected and (pid==0 or exact_int(observation["requested_qpc_100ns"])
         and exact_int(observation["trigger_sequence"])),"P2_persisted_observation_disagrees_with_pixels_or_request")
    return {**decoded,**expected,"generation":g,
            "scope":"A captured positive post-request strict frame is recovery evidence, not causal proof that pulse caused delivery."
                    if pid else "Captured baseline 0; no positive pulse recovery evidence."}


def compare_semantic_rgb(root,entry,rgb,previous):
    found=[]
    for other in previous:
        old=read_json(other/"manifest.json")
        for e in old.get("accepted_frames",[]):
            # Equality of pixels without exact SceneSpec is not semantic proof.
            if e.get("spec")!=entry["spec"]:continue
            path=safe_record_path(other,e.get("frame_ref"),e["generation"])
            need(is_hash(e.get("file_sha256")) and sha256(path.read_bytes()).hexdigest()==e["file_sha256"],
                 "P2_comparison_reference_file_hash_mismatch")
            verify_ready_digest(e["spec"],e["oracle"],e["scene_digest"],entry["spec"])
            with np.load(path,allow_pickle=False) as z:
                arr=z["rgb"];prior_header=z["witness_rgb"];prior_meta=json.loads(str(z["meta"].item()))
            prior_marker=f"d3{e['generation']:04x}{e['scene_digest'][:6]}"
            need(e.get("witness_hex")==prior_marker and read_marker(prior_header)==prior_marker
                 and (prior_meta.get("spec"),prior_meta.get("oracle"),prior_meta.get("scene_digest"))==
                     (e["spec"],e["oracle"],e["scene_digest"]),
                 "P2_comparison_reference_true_SceneSpec_or_marker_mismatch")
            need(arr.shape==(600,960,3) and arr.dtype==np.uint8 and
                 sha256(arr.tobytes()).hexdigest()==e.get("rgb_sha256"),"P2_comparison_reference_RGB_mismatch")
            found.append({"artifact":other.name,"generation":e["generation"],"same_exact_scene_spec":True,
                          "same_exact_RGB":bool(np.array_equal(arr,rgb)),
                          "scope":"Prior file/marker/spec/oracle/RGB independently bound for content comparison; no training admission."})
    return found


def pulse_audit(root,expected_hash,helper,source_plan,previous=(),source_root=_ROOT):
    out={"variant":VARIANT,"artifact":root.name,"training_eligible_records":0,"training_admitted":False,
         "scope":"Independent offline P2 diagnostic only; no capture, input, GPU or training."}
    try:
        stage=stage_audit(root,expected_hash,helper,source_plan);out["stage_audit"]=stage
        need(stage.get("trace_status")=="verified_numeric_stage_trace" and
             stage.get("accepted_provenance",{}).get("helper_binary_hash_reverified") is True,
             "P2_strict_P0_trace_or_reviewed_helper_not_verified")
        manifest=read_json(root/"manifest.json");planned=read_json(root/"planned_manifest.json")
        context=validate_context(manifest,planned,source_plan,expected_hash,source_root)
        raw,rows=read_pulse_trace(root/TRACE_FILE);verify_summary(manifest,raw,rows)
        native=read_jsonl(root/"native_stage_trace.jsonl")
        gui=load_optional_trace(root/"gui_trace.jsonl","kind")
        provider=load_optional_trace(root/"provider_trace.jsonl","stage")
        requests,stats=verify_requests(rows,native,manifest,planned,gui,expected_hash,provider)
        observations=[]
        for e in manifest["accepted_frames"]:
            path=safe_record_path(root,e["frame_ref"],e["generation"])
            with np.load(path,allow_pickle=False) as z:
                rgb=z["rgb"];header=z["witness_rgb"];meta=json.loads(str(z["meta"].item()))
            obs=verify_observation(e,header,meta.get("header_pulse_observation"),requests)
            obs["same_scene_comparisons"]=compare_semantic_rgb(root,e,rgb,previous)
            observations.append(obs)
        observed=[x for x in observations if x["post_discard_pulse_correlated"]]
        out.update(pulse_trace_status="verified_bounded_requests_and_captured_observations",context=context,pulse_trace_sha256=sha256(raw).hexdigest(),
                   request_statistics=stats,accepted_observations=observations,positive_captured_post_discard_correlated_count=len(observed),
                   baseline0_accepted_count=sum(x["pulse_id"]==0 for x in observations),
                   capture_manifest_complete=manifest["complete"],
                   conclusion=("Positive captured post-request strict frame(s) observed; association only, no causal proof."
                               if observed else "No positive captured pulse; no recovery evidence, regardless of requests or complete capture."))
    except (PulseRejected,InvalidPassiveRecord,TraceRejected,OSError,ValueError,TypeError,KeyError,AttributeError) as exc:
        out.update(pulse_trace_status="unknown_due_P2_integrity_or_provenance_failure",pulse_trace_error=str(exc),
                   positive_captured_post_discard_correlated_count=0,conclusion="No verified positive recovery evidence.")
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",type=Path,required=True)
    p.add_argument("--expected-helper-sha256",required=True)
    p.add_argument("--helper-binary",type=Path,required=True)
    p.add_argument("--source-plan",type=Path,required=True)
    p.add_argument("--compare-dataset",type=Path,action="append",default=[])
    p.add_argument("--source-root",type=Path,default=_ROOT)
    p.add_argument("--report",type=Path)
    a=p.parse_args();out=pulse_audit(a.dataset,a.expected_helper_sha256.lower(),a.helper_binary,a.source_plan,a.compare_dataset,a.source_root)
    report=json.dumps(out,indent=2);print(report)
    if a.report:a.report.write_text(report+"\n",encoding="utf-8")
    return 0 if out.get("pulse_trace_status")=="verified_bounded_requests_and_captured_observations" and out.get("capture_manifest_complete") else 1


if __name__=="__main__":
    raise SystemExit(main())
