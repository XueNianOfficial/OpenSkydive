"""Offline, independent QPC rejection classification for instrumented WGC runs.

Protocol pinned to the diagnostic-only provider change 73e4bdc. This is not a
capture tool or a recovery path. It NEVER relaxes a gate, retries a native
session, or admits training samples. The existing schema-2 auditor verifies
accepted receipts separately. Historical/truncated messages lacking exact
numeric evidence remain unresolved (not inferred from accepted prefix timing).
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re
from hashlib import sha256
import sys

_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(_ROOT), str(_ROOT/"tools")]
from duplex_wgc_passive_audit import audit_path, InvalidWgcRecord
from duplex_passive_audit import InvalidPassiveRecord

SCHEMA = "wgc_qpc_diagnostics_73e4bdc_v2_helper_discard"
TICKS_PER_SECOND = 10_000_000
TOLERANCE_TICKS = 100_000
PINNED_FROZEN_SOURCE_SHA256="6334568e3047c70a43b733bbd90ab6a684b226ffe98b11819dbba349d869a956"
STRICT_HELPER_SHA256="f43c420741f2a8dc031e64455e295635540989e1cc6d0b9b03b5968e74e5fcd7"
COMPOUND_TITLE = "WGC frame stale or QPC causality invalid"
STAMP_TITLE = "Duplicate or nonmonotonic WGC frame QPC stamp"
ADAPTER_TITLE = "Invalid WGC QPC/parent timing boundary"
HELPER_FUTURE_TITLE="Owned strict WGC helper discarded future frame(s) until deadline"
PREDICATE_ORDER = (
    "frame_before_ready",
    "frame_after_capture_end",
    "capture_begin_before_ready",
    "capture_end_before_begin",
    "capture_end_after_receive_tolerance",
)
COMPOUND = re.compile(re.escape(COMPOUND_TITLE) +
    r" \[([a-z_,]+)\] ready=(-?\d+) frame=(-?\d+) begin=(-?\d+) end=(-?\d+) recv=(-?\d+) tol=(\d+)(?=\s|;|$)")
STAMP = re.compile(re.escape(STAMP_TITLE) + r" frame=(-?\d+) previous=(-?\d+)(?=\s|;|$)")
STAMP_FULL = re.compile(re.escape(STAMP_TITLE)+
    r" \[frame_nonmonotonic\] ready=(-?\d+) frame=(-?\d+) begin=(-?\d+) end=(-?\d+) recv=(-?\d+) tol=(\d+) previous=(-?\d+)(?=\s|;|$)")
HELPER_FUTURE_TEXT = re.compile(re.escape(HELPER_FUTURE_TITLE)+
    r": ready=(\d+) frame=(\d+) begin=(\d+) end=(\d+) discarded=(\d+)(?=\s|;|$)")
PREREGISTERED = {
    "provider_compound_failure_predicates_in_order": {
        "frame_before_ready":"frame < ready",
        "frame_after_capture_end":"frame > end",
        "capture_begin_before_ready":"begin < ready",
        "capture_end_before_begin":"end < begin",
        "capture_end_after_receive_tolerance":"end > recv + 100000",
    },
    "provider_monotonic_failure":"frame <= previous_accepted_provider_stamp",
    "helper_future_timeout":{"source":"strict candidate's ERROR, not a FRAME or parent compound gate",
                             "pinned_candidate_sha256":STRICT_HELPER_SHA256,
                             "condition":"ready <= capture_begin <= capture_end < last_frame; 1 <= discarded_count <= 100000",
                             "deadline_flag":"parent boolean recorded; failed generation's exact deadline not persisted for independent verification",
                             "policy":"Rejection only; no provider_frame_received/candidate write/ACK accepted or later capture."},
    "provider_recv_ticks":"floor/truncation int(received_at * 10000000)",
    "ready_ticks":"ceil(immutable_ready_at * 10000000)",
    "adapter_persistence_stricter":"ready<=frame<=end; ready<=begin<end; end/1e7<=received_at<=persisted_at<=accepted_at<deadline",
    "tick_unit":"100ns; positive violation margins divided by 10000 report milliseconds",
    "diagnostic_frozen_source_plan_sha256":PINNED_FROZEN_SOURCE_SHA256,
    "diagnostic_frozen_indices_1based":[1,2,11,12],
    "policy":"Classifies rejected diagnostics only. Incomplete or inconsistent provenance stays excluded; no retry, threshold change or training admission.",
}


def exact_int(value):
    return type(value) is int


def recompute(ready,frame,begin,end,recv,tol):
    """Compute exactly the original named compound predicate truth table."""
    return [name for name,bad in zip(PREDICATE_ORDER,(
        frame<ready, frame>end, begin<ready, end<begin, end>recv+tol,
    )) if bad]


def parse_structured(obj):
    """Schema1 numeric sideband; compare exact codes against pre-registered predicates."""
    keys=("ready_qpc_100ns","frame_qpc_100ns","capture_begin_qpc_100ns","capture_end_qpc_100ns",
          "parent_receive_qpc_100ns","receive_tolerance_100ns","previous_frame_qpc_100ns")
    expected={"schema_version","reason_codes",*keys}
    if not (isinstance(obj,dict) and set(obj)==expected and type(obj["schema_version"]) is int
            and obj["schema_version"]==1 and isinstance(obj["reason_codes"],list)
            and all(isinstance(x,str) for x in obj["reason_codes"])
            and all(type(obj[k]) is int for k in keys[:-1])
            and (obj[keys[-1]] is None or type(obj[keys[-1]]) is int)):
        return {"class":"invalid_structured_qpc_schema","numeric_verified":False}
    ready,frame,begin,end,recv,tol,previous=(obj[k] for k in keys)
    codes=obj["reason_codes"]
    compound=recompute(ready,frame,begin,end,recv,tol)
    if previous is not None:
        ok=tol==TOLERANCE_TICKS and codes==["frame_nonmonotonic"] and not compound and frame<=previous
        return {"class":"nonmonotonic_qpc_stamp_rejection" if ok else "inconsistent_structured_nonmonotonic_diagnostic",
                "numeric_verified":ok,"ticks":{"ready":ready,"frame":frame,"begin":begin,"end":end,"recv":recv,
                "tol":tol,"previous":previous},"claimed_predicates":codes,
                "recomputed_predicates":["frame_nonmonotonic"] if frame<=previous and not compound else compound,
                "previous_minus_frame_ms":(previous-frame)/10000}
    margins=dict(zip(PREDICATE_ORDER,(ready-frame,frame-end,ready-begin,begin-end,end-recv-tol)))
    ok=tol==TOLERANCE_TICKS and bool(compound) and codes==compound
    return {"class":"compound_qpc_rejection" if ok else "inconsistent_structured_compound_diagnostic",
            "numeric_verified":ok,"claimed_predicates":codes,"recomputed_predicates":compound,
            "ticks":{"ready":ready,"frame":frame,"begin":begin,"end":end,"recv":recv,"tol":tol},
            "signed_margins_ms":{k:v/10000 for k,v in margins.items()}}


def parse_helper_future(obj):
    """Independently audit strict helper ERROR schema; never reinterpret as received FRAME."""
    keys=("ready_qpc_100ns","last_frame_qpc_100ns","capture_begin_qpc_100ns","capture_end_qpc_100ns",
          "discarded_count","parent_receive_qpc_100ns")
    required={"schema_version","reason_code","received_after_ready_deadline",*keys}
    if not (isinstance(obj,dict) and set(obj)==required and type(obj["schema_version"]) is int
            and obj["schema_version"]==1 and obj["reason_code"]=="helper_future_frame_discard_timeout"
            and all(type(obj[k]) is int and obj[k]>=0 for k in keys)
            and type(obj["received_after_ready_deadline"]) is bool):
        return {"class":"invalid_structured_helper_future_schema","numeric_verified":False}
    ready,frame,begin,end,count,recv=(obj[k] for k in keys)
    consistent=ready<=begin<=end<frame and 1<=count<=100000
    return {"class":"helper_future_frame_discard_timeout" if consistent else "inconsistent_structured_helper_future_diagnostic",
            "numeric_verified":consistent,"rejection_family":"helper_discard_not_parent_frame",
            "ticks":{"ready":ready,"frame":frame,"begin":begin,"end":end,"recv":recv},
            "discarded_count":count,"frame_after_capture_end_ms":(frame-end)/10000,
            "received_after_ready_deadline":obj["received_after_ready_deadline"],
            "deadline_flag_independently_verified":False,
            "no_FRAME_acceptance_from_this_receipt":True}


def parse_failure(detail):
    """Strict source-format parser; no reconstruction of omitted numbers."""
    if not isinstance(detail,str):
        return {"class":"invalid_detail","numeric_verified":False}
    helper_match=HELPER_FUTURE_TEXT.search(detail)
    if helper_match:
        ready,frame,begin,end,count=map(int,helper_match.groups())
        consistency=ready<=begin<=end<frame and 1<=count<=100000
        # Text omits the parent receive ticks and deadline flag. It is a
        # consistency witness only; numeric receipt must be the sideband.
        return {"class":"helper_future_timeout_partial_text" if consistency else "inconsistent_helper_future_text",
                "numeric_verified":False,"ticks":{"ready":ready,"frame":frame,"begin":begin,"end":end},
                "discarded_count":count}
    if HELPER_FUTURE_TITLE in detail:
        return {"class":"helper_future_numeric_evidence_missing","numeric_verified":False}
    match=COMPOUND.search(detail)
    if match:
        claimed=match.group(1).split(",")
        ready,frame,begin,end,recv,tol=map(int,match.groups()[1:])
        recomputed=recompute(ready,frame,begin,end,recv,tol)
        consistent=(tol==TOLERANCE_TICKS and bool(recomputed) and claimed==recomputed)
        margins=dict(zip(PREDICATE_ORDER,(ready-frame,frame-end,ready-begin,begin-end,end-recv-tol)))
        return {"class":"compound_qpc_rejection" if consistent else "inconsistent_compound_qpc_diagnostic",
                "numeric_verified":consistent,"claimed_predicates":claimed,"recomputed_predicates":recomputed,
                "ticks":{"ready":ready,"frame":frame,"begin":begin,"end":end,"recv":recv,"tol":tol},
                "signed_margins_ms":{k:v/10000 for k,v in margins.items()}}
    if COMPOUND_TITLE in detail:
        # Could be old preinstrumentation wording or a clipped status message;
        # neither establishes which condition failed.
        return {"class":"compound_qpc_numeric_evidence_missing","numeric_verified":False}
    match=STAMP_FULL.search(detail)
    if match:
        ready,frame,begin,end,recv,tol,previous=map(int,match.groups())
        return parse_structured({"schema_version":1,"reason_codes":["frame_nonmonotonic"],
            "ready_qpc_100ns":ready,"frame_qpc_100ns":frame,"capture_begin_qpc_100ns":begin,
            "capture_end_qpc_100ns":end,"parent_receive_qpc_100ns":recv,"receive_tolerance_100ns":tol,
            "previous_frame_qpc_100ns":previous})
    match=STAMP.search(detail)
    if match:
        frame,previous=map(int,match.groups())
        ok=frame<=previous
        return {"class":"nonmonotonic_qpc_stamp_rejection" if ok else "inconsistent_nonmonotonic_diagnostic",
                "numeric_verified":ok,"ticks":{"frame":frame,"previous":previous},
                "previous_minus_frame_ms":(previous-frame)/10000}
    if STAMP_TITLE in detail:
        return {"class":"nonmonotonic_qpc_numeric_evidence_missing","numeric_verified":False}
    if ADAPTER_TITLE in detail:
        return {"class":"adapter_qpc_boundary_unresolved","numeric_verified":False}
    return {"class":"other_or_unclassified_capture_failure","numeric_verified":False}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_trace(path,kind_key):
    if not path.is_file():
        return [],"missing_trace"
    out=[]
    try:
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():continue
            x=json.loads(line)
            if not (isinstance(x,dict) and isinstance(x.get(kind_key),str) and
                    type(x.get("generation")) is int and x["generation"]>=0 and
                    type(x.get("at")) in (float,int) and math.isfinite(x["at"]) and
                    isinstance(x.get("detail"),str)):
                return [],"bad_trace_schema"
            out.append(x)
    except (OSError,ValueError,TypeError):
        return [],"invalid_trace_json"
    return out,None


def inspect_failure_trace(manifest,provider,gui):
    """Associate rejected provider transaction with its GUI fail-closed abort."""
    issues=[]
    accepted=manifest.get("accepted_frames",[])
    if not isinstance(accepted,list):
        accepted=[]
        issues.append("invalid_accepted_manifest_inventory")
    accepted_generations=[e.get("generation") for e in accepted if isinstance(e,dict)]
    if manifest.get("events")!=gui:
        issues.append("persisted_gui_trace_does_not_match_manifest")
    rejects=[x for x in provider if x["stage"]=="provider_failure"]
    aborts=[x for x in gui if x["kind"]=="abort"]
    sidebands=[x for x in provider if x["stage"]=="provider_qpc_rejection"]
    helper_sidebands=[x for x in provider if x["stage"]=="provider_helper_future_rejection"]
    if any(not any(r["generation"]==s["generation"] for r in rejects) for s in sidebands+helper_sidebands):
        issues.append("structured_rejection_without_matching_provider_failure")
    results=[]
    for failure in rejects:
        g=failure["generation"]; when=failure["at"]
        detail=failure["detail"]
        text_diag=parse_failure(detail)
        matching_sidebands=[x for x in sidebands+helper_sidebands if x["generation"]==g]
        single=matching_sidebands[0] if len(matching_sidebands)==1 else None
        helper_rejection=single is not None and single["stage"]=="provider_helper_future_rejection"
        if helper_rejection:
            diag=parse_helper_future(single.get("helper_future_rejection"))
            source="structured_provider_helper_future_rejection"
            if manifest.get("helper_sha256")!=STRICT_HELPER_SHA256:
                issues.append("strict_helper_rejection_not_bound_to_pinned_candidate")
            if COMPOUND_TITLE in detail or STAMP_TITLE in detail:
                issues.append("helper_vs_parent_rejection_type_conflict")
        elif single is not None:
            diag=parse_structured(single.get("qpc_rejection"))
            source="structured_provider_qpc_rejection"
            if HELPER_FUTURE_TITLE in detail:
                issues.append("helper_vs_parent_rejection_type_conflict")
        else:
            diag=text_diag; source="provider_failure_text"
        if len(matching_sidebands)>1:
            issues.append("duplicate_structured_rejection_sideband")
        if single is not None and not diag.get("numeric_verified"):
            issues.append("structured_qpc_rejection_invalid_or_inconsistent")
        if single is None and manifest.get("diagnostic") and (
                COMPOUND_TITLE in detail or STAMP_TITLE in detail or HELPER_FUTURE_TITLE in detail):
            issues.append("instrumented_qpc_rejection_missing_structured_sideband")
        same_abort=[x for x in aborts if x["generation"]==g and x["at"]>=when]
        starts=[x for x in provider if x["generation"]==g and x["stage"]=="provider_capture_start"
                and x["at"]<=when]
        ready_events=[x for x in gui if x["generation"]==g and x["kind"]=="ready_published"
                      and x["at"]<=when]
        failed_acks=[x for x in provider if x["generation"]==g and x["stage"]=="ack_queued"
                     and x["detail"]=="failure" and x["at"]>=when]
        later_capture=[x for x in provider if x["stage"]=="provider_capture_start" and x["at"]>when]
        bad_accept=any(type(n) is int and n>=g for n in accepted_generations)
        if len(starts)!=1 or len(ready_events)!=1 or len(same_abort)!=1 or len(failed_acks)!=1:
            issues.append("rejection_not_uniquely_linked_to_ready_capture_failure_ack_abort")
        else:
            if not ready_events[0]["at"]<=starts[0]["at"]<=when<=failed_acks[0]["at"]<=same_abort[0]["at"]:
                issues.append("rejected_transaction_event_order_mismatch")
            if len(matching_sidebands)==1 and not starts[0]["at"]<=matching_sidebands[0]["at"]<=when:
                issues.append("structured_rejection_time_outside_provider_transaction")
        if bad_accept or later_capture:
            issues.append("rejected_generation_or_later_capture_after_abort")
        helper_frame_or_candidate=helper_rejection and any(
            x["generation"]==g and (x["stage"] in ("provider_frame_received","candidate_write_start","candidate_persisted")
                or (x["stage"]=="ack_queued" and x["detail"]=="candidate")) for x in provider)
        if helper_frame_or_candidate:
            issues.append("helper_rejection_has_FRAME_or_candidate_stage")
        # The complete source receipt must agree with any downstream full,
        # numeric diagnostic. GUI/final may contain a clipped prefix.
        layers=[x["detail"] for x in same_abort]+[str(manifest.get("abort_reason",""))]
        parsed_layers=[text_diag]+[parse_failure(x) for x in layers]
        consistent_layers=True
        for parsed in parsed_layers:
            if "ticks" in parsed and (
                    "ticks" not in diag or any(diag["ticks"].get(k)!=v for k,v in parsed["ticks"].items())):
                consistent_layers=False
            if "claimed_predicates" in parsed and parsed["claimed_predicates"]!=diag.get("claimed_predicates"):
                consistent_layers=False
            if "discarded_count" in parsed and parsed["discarded_count"]!=diag.get("discarded_count"):
                consistent_layers=False
            if parsed.get("class","").startswith("inconsistent_"):
                consistent_layers=False
        if not consistent_layers:
            issues.append("numeric_rejection_disagrees_across_provider_gui_manifest")
        # Correlate numeric bounds without claiming READY publication log equals
        # the exact pre-log immutable READY timestamp in a rejected transaction.
        if diag.get("numeric_verified") and "ready" in diag.get("ticks",{}) and ready_events:
            ticks=diag["ticks"]
            if ticks["ready"]>math.ceil(ready_events[-1]["at"]*TICKS_PER_SECOND):
                issues.append("reported_ready_tick_after_gui_ready_event")
            if ticks["recv"]>int(when*TICKS_PER_SECOND):
                issues.append("reported_receive_tick_after_failure_event")
        if diag.get("numeric_verified") and diag["class"]=="nonmonotonic_qpc_stamp_rejection":
            prev=next((e.get("wgc",{}).get("qpc_frame_100ns") for e in reversed(accepted)
                       if e.get("generation")==g-1),None)
            if prev is None or prev!=diag["ticks"]["previous"]:
                issues.append("nonmonotonic_previous_stamp_not_bound_to_accepted_prefix")
        if diag["class"].startswith("inconsistent_"):
            issues.append("provider_declared_predicate_does_not_recompute")
        results.append({"generation":g,"classification":diag,"diagnostic_source":source,"failed_ack_seen":len(failed_acks)==1,
                        "gui_abort_seen":len(same_abort)==1,"accepted_rejected_or_later_generation":bad_accept,
                        "later_capture_count":len(later_capture),"layer_numeric_consistency":consistent_layers,
                        "helper_rejection_has_FRAME_or_candidate":bool(helper_frame_or_candidate),
                        "failure_event_at":when})
    if manifest.get("complete") is True and (rejects or aborts):
        issues.append("complete_manifest_contains_rejection_or_abort")
    if manifest.get("complete") is False and not aborts:
        issues.append("incomplete_manifest_without_gui_abort")
    if manifest.get("training_admissible") is not False:
        issues.append("writer_claimed_training_admission")
    return {"provider_failure_count":len(rejects),"structured_qpc_rejection_count":len(sidebands),
            "structured_helper_future_rejection_count":len(helper_sidebands),"gui_abort_count":len(aborts),
            "rejections":results,"trace_consistency_issues":issues}


def compare_hashes(root,manifest,previous):
    """Report exact overlap with specified earlier artifacts; no mixing/promotion."""
    hashes={e.get("rgb_sha256") for e in manifest.get("accepted_frames",[]) if isinstance(e,dict)}-{None}
    prior=set()
    rows=[]
    for path in previous:
        try:
            m=read_json(path/"manifest.json")
            h={e.get("rgb_sha256") for e in m.get("accepted_frames",[]) if isinstance(e,dict)}-{None}
            prior.update(h)
            rows.append({"artifact":path.name,"manifest_complete":m.get("complete"),"unique_claimed_hashes":len(h),
                         "overlap_with_current_claimed_hashes":len(hashes&h)})
        except (OSError,TypeError,ValueError):
            rows.append({"artifact":path.name,"status":"not_readable"})
    return {"comparisons":rows,"current_claimed_hashes":len(hashes),
            "exact_duplicate_hashes_across_specified_comparisons":len(hashes&prior),
            "current_claimed_hashes_not_seen_in_specified_comparisons":len(hashes-prior),
            "note":"Hash comparison only; repeated or incomplete samples are never promoted, comparison inventory not exhaustive."}


def verify_diagnostic_selection(root,manifest,source_plan,*,expected_source_sha=PINNED_FROZEN_SOURCE_SHA256):
    """The requested diagnostic replays EXACT frozen scenes 1,2,11,12; never fresh training."""
    d=manifest.get("diagnostic")
    if d is None:
        return {"status":"not_a_declared_diagnostic_selection","verified":False,"required":False}
    result={"status":"not_verified","verified":False,"required":True}
    try:
        plan=read_json(root/"planned_manifest.json")
        if not (isinstance(d,dict) and plan.get("diagnostic")==d and
                d.get("purpose")=="qpc_rejection_diagnostic_only" and
                d.get("source_scene_indices_1based")==[1,2,11,12] and
                d.get("training_admissible") is False and manifest.get("training_admissible") is False):
            return dict(result,reason="diagnostic_context_mismatch")
        if source_plan is None:
            return dict(result,reason="external_frozen_source_plan_not_supplied")
        raw=source_plan.read_bytes()
        if sha256(raw).hexdigest()!=expected_source_sha or d.get("source_plan_sha256")!=expected_source_sha:
            return dict(result,reason="source_plan_hash_mismatch")
        frozen=json.loads(raw.decode("utf-8-sig"))
        selected=[frozen["scenes"][n-1] for n in (1,2,11,12)]
        if not (len(frozen.get("scenes",[]))==16 and frozen.get("planned_count",16)==16
                and plan.get("scenes")==selected and
                [s.get("seed") for s in selected]==[82000,82001,128000,128001] and
                d.get("source_scene_ids")==[s.get("scene_id") for s in selected] and
                d.get("source_seeds")==[82000,82001,128000,128001] and plan.get("planned_count")==4 and manifest.get("planned_count")==4):
            return dict(result,reason="frozen_scene_selection_mismatch")
        return {"status":"verified_frozen_replay_only","verified":True,"required":True,
                "source_plan_sha256":d["source_plan_sha256"],"selected_indices_1based":[1,2,11,12],
                "selected_seeds":[82000,82001,128000,128001],"training_eligible_records":0}
    except (OSError,TypeError,ValueError,KeyError,IndexError):
        return dict(result,reason="malformed_or_unavailable_source_plan")


def diagnostic_audit(root,expected_sha,helper=None,previous=(),source_plan=None):
    report={"schema":SCHEMA,"preregistration":PREREGISTERED,"artifact":root.name,"training_admitted":False,
            "training_eligible_records":0}
    try:
        base=audit_path(root,expected_sha,helper)
    except (InvalidWgcRecord,InvalidPassiveRecord,ValueError,TypeError,KeyError,OSError) as exc:
        base={"status":"not_verified","faults":{str(exc):1},"complete_provenance_for_localization":False}
    report["accepted_provenance"]={
        k:base.get(k) for k in ("status","manifest_complete","declared_accepted_records",
            "verified_acknowledged_records","unique_rgb_records","orphan_frames","orphan_journals",
            "faults","helper_binary_hash_reverified","complete_provenance_for_localization",
            "visual_training_eligible_records","causal_action_pairs","causal_receipt_pairs") if k in base}
    try: manifest=read_json(root/"manifest.json")
    except (ValueError,OSError):
        report["diagnostic_status"]="missing_or_invalid_final_manifest"
        return report
    if not isinstance(manifest,dict):
        report["diagnostic_status"]="invalid_final_manifest_shape"
        return report
    report["diagnostic_selection"]=verify_diagnostic_selection(root,manifest,source_plan)
    provider,pe=read_trace(root/"provider_trace.jsonl","stage")
    gui,ge=read_trace(root/"gui_trace.jsonl","kind")
    report["trace_status"]={"provider":pe or "read","gui":ge or "read"}
    if pe or ge:
        report["diagnostic_status"]="trace_artifacts_unavailable"
    else:
        report.update(inspect_failure_trace(manifest,provider,gui))
        if report["diagnostic_selection"]["required"] and not report["diagnostic_selection"]["verified"]:
            report["trace_consistency_issues"].append("frozen_source_plan_selection_not_verified")
        report["diagnostic_status"]="consistent_trace" if not report["trace_consistency_issues"] else "inconsistent_trace"
    report["hash_comparison"]=compare_hashes(root,manifest,previous)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",required=True,type=Path)
    p.add_argument("--expected-helper-sha256",required=True)
    p.add_argument("--helper-binary",type=Path)
    p.add_argument("--compare-dataset",action="append",type=Path,default=[])
    p.add_argument("--source-plan",type=Path,help="external frozen 16-scene original plan for diagnostic replay")
    p.add_argument("--report",type=Path)
    a=p.parse_args()
    result=diagnostic_audit(a.dataset,a.expected_helper_sha256.lower(),a.helper_binary,a.compare_dataset,a.source_plan)
    text=json.dumps(result,indent=2)
    print(text)
    if a.report:a.report.write_text(text+"\n",encoding="utf-8")
    # Success here only says complete provenance AND trace consistency.
    return 0 if result["accepted_provenance"].get("complete_provenance_for_localization") and result.get("diagnostic_status")=="consistent_trace" else 1


if __name__=="__main__":
    raise SystemExit(main())
