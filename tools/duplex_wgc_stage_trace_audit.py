"""Independent P0 WGC native-stage trace audit (offline, no helper launch).

Stage-only telemetry cannot certify a frame or admit training data. This
checker validates the bounded trace protocol and distinguishes the last
confirmed native phase from GUI/transport-level deadline evidence. A missing,
stale, late, overflowed or inconsistent trace is classified UNKNOWN; a BEGIN
without END is the last observed open stage, not proof that the call itself
hung. The separate schema-2 WGC auditor validates accepted frame artifacts.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from hashlib import sha256
import json
import math
import re
from pathlib import Path
import sys

_ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(_ROOT),str(_ROOT/"tools")]
from duplex_wgc_passive_audit import audit_path,InvalidWgcRecord
from duplex_passive_audit import InvalidPassiveRecord

SCHEMA_VERSION=1
TRACE_VARIANT="wgc_stage_p0_v1"
P0_HELPER_FUTURE_SHA256="75093dea61bd0bb98ec5b0a2471de065e7d8eebec42eb3c97a51585145982029"
TICKS=10_000_000
WORK_RESERVE=500_000
MAX_TOTAL=1024
MAX_PER_GEN=128
MAX_GENS=16
RECORD_KEYS={"schema_version","trace_variant","run_id","session_id","helper_sha256","generation",
             "sequence","qpc_100ns","ready_qpc_100ns","deadline_qpc_100ns","work_deadline_qpc_100ns",
             "stage","phase","arg0","arg1","parent_received_at"}
OWNER_PREFIX=("item","device","pool_session","start_capture")
FRAME_LOOP=("frame_wait","surface","staging","copy_map","rgb_copy","frame_close")
REPEAT_FRAME_LOOP=("frame_wait","surface","copy_map","rgb_copy","frame_close")  # staging per READY only
TERMINAL=("session_close","emit_frame")
ALL_STAGES={"command","future_discard","failure",*OWNER_PREFIX,*FRAME_LOOP,*TERMINAL}


class TraceRejected(ValueError):
    pass


def need(condition,reason):
    if not condition:raise TraceRejected(reason)


def finite(x):
    return type(x) in (int,float) and math.isfinite(x)


def sha_text(x):
    return isinstance(x,str) and len(x)==64 and all(c in "0123456789abcdef" for c in x)


def stable_id(x):
    return isinstance(x,str) and 1<=len(x)<=128 and all(c.isascii() and (c.isalnum() or c in "_-") for c in x)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_jsonl(path,limit=MAX_TOTAL):
    """Bound file size/records/line length before decoding; no arbitrary payloads."""
    need(path.is_file(),"trace_file_missing")
    need(path.stat().st_size<=limit*2048,"trace_file_size_exceeds_bound")
    out=[]
    with path.open("rb") as f:
        for raw in f:
            need(len(raw)<=2048,"trace_line_exceeds_bound")
            if not raw.strip():continue
            need(len(out)<limit,"trace_record_count_exceeds_bound")
            obj=json.loads(raw.decode("utf-8"))
            need(isinstance(obj,dict),"trace_row_not_object")
            out.append(obj)
    return out


def validate_header(row,expected_hash):
    need(isinstance(row,dict) and set(row)==RECORD_KEYS,"wrong_native_trace_row_schema")
    need(type(row["schema_version"]) is int and row["schema_version"]==SCHEMA_VERSION and
         row["trace_variant"]==TRACE_VARIANT,"wrong_native_trace_version")
    need(row["helper_sha256"]==expected_hash and sha_text(expected_hash)
         and stable_id(row["run_id"]) and isinstance(row["session_id"],str)
         and len(row["session_id"])==32 and all(c in "0123456789abcdef" for c in row["session_id"]),
         "native_trace_identity_mismatch")
    for k in ("generation","sequence","qpc_100ns","ready_qpc_100ns","deadline_qpc_100ns","work_deadline_qpc_100ns","arg0","arg1"):
        need(type(row[k]) is int and 0<=row[k]<=2**64-1,"invalid_native_trace_integer_"+k)
    need(1<=row["generation"]<=MAX_GENS and row["sequence"]>=1,"native_trace_generation_or_sequence_invalid")
    r,d,w,q=(row[k] for k in ("ready_qpc_100ns","deadline_qpc_100ns","work_deadline_qpc_100ns","qpc_100ns"))
    need(0<r<w<d and d-r<=3*TICKS and d-w==WORK_RESERVE,"native_trace_READY_deadline_mismatch")
    need(r<=q<=d,"native_trace_stale_or_emitted_after_absolute_deadline")
    recv=row["parent_received_at"]
    need(finite(recv) and q<=math.ceil(recv*TICKS),"native_trace_timestamp_after_parent_receipt")
    need(recv<=d/TICKS,"native_trace_delivered_after_absolute_deadline")
    need(row["stage"] in ALL_STAGES and row["phase"] in ("B","E","X"),"unknown_native_stage_or_phase")
    if (row["stage"],row["phase"]) in (("session_close","E"),("emit_frame","B")):
        need(q<w,"native_session_close_or_emit_begin_after_work_deadline")
    if row["stage"]=="future_discard":
        need(row["phase"]=="X" and row["arg0"]>row["arg1"]>=r and q>=row["arg1"],
             "invalid_future_discard_numeric_evidence")
    else:
        need(row["arg0"]==row["arg1"]==0,"unexpected_nonzero_stage_arguments")
    return row


def pairs(names):
    return [(name,edge) for name in names for edge in ("B","E")]


def inspect_generation(records):
    """Exact ordered normal lifecycle or an interrupted prefix; no guessed stages."""
    expect=[("command","E")]+pairs(OWNER_PREFIX)+pairs(FRAME_LOOP)+pairs(TERMINAL)
    completed=[];open_stage=None;terminal="prefix";discard_count=0
    last=None
    for row in records:
        stage,phase=row["stage"],row["phase"]
        need(terminal=="prefix","native_trace_event_after_terminal")
        if (stage,phase)==("failure","X"):
            need(bool(completed) or open_stage is not None,"failure_without_command")
            terminal="failure"
            last=(stage,phase)
            continue
        if (stage,phase)==("future_discard","X"):
            need(last==("frame_close","E") and expect and expect[0]==("session_close","B")
                 ,"future_discard_outside_completed_frame_candidate")
            discard_count+=1
            expect=pairs(REPEAT_FRAME_LOOP)+pairs(TERMINAL)
            last=(stage,phase)
            continue
        need(bool(expect) and (stage,phase)==expect[0],"native_stage_lifecycle_out_of_order")
        expect.pop(0)
        if phase=="B":
            need(open_stage is None,"native_stage_nested_or_unclosed_begin")
            open_stage=stage
        elif phase=="E" and stage!="command":
            need(open_stage==stage,"native_stage_end_without_matching_begin")
            completed.append(stage);open_stage=None
        elif stage=="command":
            completed.append(stage)
        last=(stage,phase)
        if not expect:
            terminal="frame_emitted"
    return {"generation":records[0]["generation"],"record_count":len(records),
            "terminal":terminal,"last_stage":last[0] if last else None,"last_phase":last[1] if last else None,
            "last_completed_stage":completed[-1] if completed else None,
            "last_observed_open_stage":open_stage,"future_discard_records":discard_count,
            "ready_qpc_100ns":records[0]["ready_qpc_100ns"],"deadline_qpc_100ns":records[0]["deadline_qpc_100ns"],
            "work_deadline_qpc_100ns":records[0]["work_deadline_qpc_100ns"],
            "last_qpc_100ns":records[-1]["qpc_100ns"],"last_sequence":records[-1]["sequence"],
            "scope":"Recorded lifecycle prefix only; BEGIN without END is not proof of a blocked native call."}


def validate_records(records,expected_hash,*,expected_run=None,expected_session=None):
    need(isinstance(records,list) and len(records)<=MAX_TOTAL,"native_trace_total_record_cap")
    if not records:
        return [],None,None
    groups=defaultdict(list);last_seq=0;last_qpc=-1;last_parent=-float("inf");last_gen=1
    run=session=None
    for row in records:
        validate_header(row,expected_hash)
        seq,q,g=row["sequence"],row["qpc_100ns"],row["generation"]
        if run is None:run,session=row["run_id"],row["session_id"]
        need(row["run_id"]==run and row["session_id"]==session
             and (expected_run is None or run==expected_run)
             and (expected_session is None or session==expected_session),"native_trace_session_or_run_changed")
        need(seq==last_seq+1,"native_trace_sequence_gap_duplicate_or_reorder")
        need(q>=last_qpc and row["parent_received_at"]>=last_parent,"native_trace_qpc_or_receipt_reordered")
        need(g in (last_gen,last_gen+1) and (last_seq>0 or g==1),"native_trace_generation_gap_or_reorder")
        groups[g].append(row)
        need(len(groups[g])<=MAX_PER_GEN,"native_trace_generation_record_cap")
        ref=groups[g][0]
        need(all(row[k]==ref[k] for k in ("ready_qpc_100ns","deadline_qpc_100ns","work_deadline_qpc_100ns")),
             "native_trace_READY_identity_changed_within_generation")
        last_seq,last_qpc,last_parent,last_gen=seq,q,row["parent_received_at"],g
    reports=[]
    for g,rs in sorted(groups.items()):
        result=inspect_generation(rs)
        if reports:
            need(reports[-1]["terminal"]=="frame_emitted","native_trace_next_generation_after_unfinished_or_failed")
            need(result["ready_qpc_100ns"]>=reports[-1]["last_qpc_100ns"],"native_trace_READY_before_previous_terminal")
        reports.append(result)
    return reports,run,session


def load_optional_trace(path,kind_key):
    if not path.is_file():return []
    rows=read_jsonl(path,MAX_TOTAL)
    for row in rows:
        need(isinstance(row.get(kind_key),str) and type(row.get("generation")) is int
             and finite(row.get("at")) and isinstance(row.get("detail"),str),"bad_parent_trace_row")
    return rows


def parent_deadline_observation(manifest,provider,gui):
    """Correlate the actual recorded parent timeout; do not infer native phase."""
    aborts=[e for e in gui if e["kind"]=="abort"]
    if not aborts:return {"kind":"no_gui_abort"}
    if len(aborts)!=1:return {"kind":"unknown_multiple_gui_aborts"}
    abort=aborts[0];g=abort["generation"];at=abort["at"]
    ready=[e for e in gui if e["generation"]==g and e["kind"]=="ready_published"]
    starts=[e for e in provider if e["generation"]==g and e["stage"]=="provider_capture_start"]
    failures=[e for e in provider if e["generation"]==g and e["stage"]=="provider_failure"]
    frames=[e for e in provider if e["generation"]==g and e["stage"]=="provider_frame_received"]
    candidates=[e for e in provider if e["generation"]==g and e["stage"]=="candidate_persisted"]
    accepted=[e for e in manifest.get("accepted_frames",[]) if e.get("generation",0)>=g]
    later=[e for e in provider if e["stage"]=="provider_capture_start" and e["generation"]>g]
    result={"generation":g,"gui_abort_at":at,"gui_abort_reason":abort["detail"],
            "provider_failure_stages":[{"at":e["at"],"detail":e["detail"]} for e in failures],
            "provider_frame_received_count":len(frames),"persisted_candidate_count":len(candidates),
            "accepted_at_or_after_abort_generation":len(accepted),"later_capture_count":len(later)}
    if len(ready)==len(starts)==1:
        result["gui_ready_to_abort_ms"]=(at-ready[0]["at"])*1000
        result["provider_capture_start_at"]=starts[0]["at"]
    if "Capture ACK deadline" in abort["detail"] and failures and failures[0]["at"]>=at:
        result.update(kind="gui_ACK_deadline_preceded_provider_failure",
                      provider_failure_after_gui_abort_ms=(failures[0]["at"]-at)*1000)
    elif "Capture ACK deadline" in abort["detail"]:
        result["kind"]="gui_ACK_deadline"
    else:
        result["kind"]="other_GUI_abort"
    return result


def cross_bind(manifest,records,reports,provider,gui):
    """Bind accepted receipts to trace identity and close-before-frame/ACK lifecycle."""
    accepted=manifest.get("accepted_frames")
    need(isinstance(accepted,list),"invalid_accepted_inventory")
    by_gen={r["generation"]:r for r in reports}
    groups=defaultdict(list)
    for r in records:groups[r["generation"]].append(r)
    for r in reports:
        gen=r["generation"]
        ready_events=[x for x in gui if x["generation"]==gen and x["kind"]=="ready_published"]
        starts=[x for x in provider if x["generation"]==gen and x["stage"]=="provider_capture_start"]
        need(len(ready_events)==len(starts)==1,"native_trace_generation_not_bound_to_parent_READY_and_capture")
        ready=r["ready_qpc_100ns"];command=groups[gen][0]["qpc_100ns"]
        need(ready<=math.ceil(ready_events[0]["at"]*TICKS)
             and ready<=math.ceil(starts[0]["at"]*TICKS)
             and math.floor(starts[0]["at"]*TICKS)<=command,
             "native_trace_READY_or_command_time_conflicts_with_parent")
    for e in accepted:
        g=e["generation"];w=e["wgc"]
        need(g in by_gen and by_gen[g]["terminal"]=="frame_emitted","accepted_frame_without_complete_native_emission_trace")
        r=by_gen[g]
        need(r["ready_qpc_100ns"]==math.ceil(e["ready_at"]*TICKS) and
             r["deadline_qpc_100ns"]==math.floor(e["deadline"]*TICKS),"accepted_ready_or_absolute_deadline_not_bound")
        need(records[0]["run_id"]==w["run_id"] and records[0]["session_id"]==w["session_id"]
             and records[0]["helper_sha256"]==w["helper_sha256"],"accepted_provider_identity_differs_from_trace")
        rr=groups[g]
        close=[x for x in rr if (x["stage"],x["phase"])==("session_close","E")]
        emit=[x for x in rr if (x["stage"],x["phase"])==("emit_frame","B")]
        need(len(close)==len(emit)==1 and close[0]["qpc_100ns"]<=emit[0]["qpc_100ns"],
             "native_frame_emission_without_prior_session_close")
        need(w["qpc_capture_end_100ns"]<r["work_deadline_qpc_100ns"] and
             close[0]["qpc_100ns"]<r["work_deadline_qpc_100ns"],"accepted_frame_or_session_close_after_work_budget")
        pp=[x for x in provider if x["generation"]==g and x["stage"]=="provider_frame_received"]
        ack=[x for x in gui if x["generation"]==g and x["kind"]=="ack_accepted"]
        need(len(pp)==len(ack)==1 and close[0]["qpc_100ns"]<=math.ceil(pp[0]["at"]*TICKS)
             and pp[0]["at"]<=ack[0]["at"],"parent_FRAME_or_ACK_before_native_close")
        # Parent's stage transport cannot return FRAME until the verified
        # emit E row was received and durably written. Times alone cannot
        # prove the fsync at that instant, but a reversed receipt is impossible.
        emit_end=rr[-1]
        need(emit_end["parent_received_at"]<=pp[0]["at"],
             "parent_FRAME_before_native_emit_END_receipt")
        middle=[]
        for stage in ("candidate_write_start","candidate_persisted","ack_queued","accepted_journal_durable"):
            hits=[x for x in provider if x["generation"]==g and x["stage"]==stage
                  and (stage!="ack_queued" or x["detail"]=="candidate")]
            need(len(hits)==1,"accepted_parent_lifecycle_stage_missing_or_duplicate")
            middle.append(hits[0]["at"])
        need(pp[0]["at"]<=middle[0]<=middle[1]<=middle[2]<=ack[0]["at"]<=middle[3],
             "parent_candidate_ACK_journal_order_mismatch")
        closed=[x for x in provider if x["stage"]=="provider_closed" and x["at"]<ack[0]["at"]]
        need(not closed,"parent_helper_closed_before_ack")
    abort=parent_deadline_observation(manifest,provider,gui)
    need(not abort.get("accepted_at_or_after_abort_generation") and not abort.get("later_capture_count"),
         "accepted_or_later_capture_after_abort")
    if abort.get("generation") is not None:
        g=abort["generation"]
        if g in groups:
            cutoff=math.floor(abort["gui_abort_at"]*TICKS)
            if "Capture ACK deadline" in abort.get("gui_abort_reason",""):
                need(by_gen[g]["deadline_qpc_100ns"]<=cutoff,"trace_absolute_deadline_after_parent_deadline_abort")
            need(all(x["qpc_100ns"]<=cutoff and x["parent_received_at"]<=abort["gui_abort_at"] for x in groups[g]),
                 "native_trace_after_GUI_abort")
    return abort



def verify_helper_future_timeout(manifest,records,reports,provider,gui,expected_hash):
    """P0-only cross-binding of a typed helper ERROR to actual discard and failure rows.

    The legacy f43 QPC diagnostic's pin is intentionally not changed. This
    independent check is scoped to the reviewed P0 stage helper, whose
    native ledger records the failed READY's exact absolute deadline.
    """
    side=[x for x in provider if x["stage"]=="provider_helper_future_rejection"]
    typed=[x for x in provider if x["stage"]=="provider_failure" and "WgcHelperFutureTimeout" in x["detail"]]
    if not side and not typed:
        return []
    need(expected_hash==P0_HELPER_FUTURE_SHA256 and manifest.get("helper_sha256")==expected_hash,
         "P0_helper_future_rejection_wrong_reviewed_helper")
    need(len(side)==len(typed)==1 and side[0]["generation"]==typed[0]["generation"],
         "P0_helper_future_timeout_missing_duplicate_or_wrong_generation_sideband")
    e,fail=side[0],typed[0]; g=e["generation"]
    rr=[x for x in records if x["generation"]==g]
    report=next((x for x in reports if x["generation"]==g),None)
    need(bool(rr) and report is not None and report["terminal"]=="failure"
         and (rr[-1]["stage"],rr[-1]["phase"])==("failure","X"),"P0_helper_future_without_native_failure_terminal")
    discards=[x for x in rr if (x["stage"],x["phase"])==("future_discard","X")]
    need(bool(discards),"P0_helper_future_without_actual_native_discard")
    d=discards[-1];last_idx=rr.index(d)
    post_discard=rr[last_idx+1:]
    # The exact helper may expire immediately upon discarding the last
    # candidate, or enter another waiting phase and then expire.
    tail=[(x["stage"],x["phase"]) for x in post_discard]
    need(tail in [[("failure","X")],[("frame_wait","B"),("failure","X")]],
         "P0_helper_future_terminal_not_last_discard_or_next_wait")
    data=e.get("helper_future_rejection")
    keys=("ready_qpc_100ns","last_frame_qpc_100ns","capture_begin_qpc_100ns","capture_end_qpc_100ns",
          "discarded_count","parent_receive_qpc_100ns")
    need(isinstance(data,dict) and set(data)=={"schema_version","reason_code","received_after_ready_deadline",*keys}
         and type(data["schema_version"]) is int and data["schema_version"]==1
         and data["reason_code"]=="helper_future_frame_discard_timeout"
         and all(type(data[k]) is int and 0<=data[k]<=2**64-1 for k in keys)
         and type(data["received_after_ready_deadline"]) is bool,"P0_helper_future_bad_typed_numeric_schema")
    ready,frame,begin,end,count,recv=(data[k] for k in keys)
    deadline=report["deadline_qpc_100ns"];work=report["work_deadline_qpc_100ns"];terminal=rr[-1]
    need(ready==report["ready_qpc_100ns"] and ready<=begin<=end<frame
         and (frame,end)==(d["arg0"],d["arg1"]) and count==len(discards),
         "P0_helper_future_numeric_mismatch_with_native_discard")
    start_capture=next(x for x in rr if (x["stage"],x["phase"])==("start_capture","E"))
    first_wait=next(x for x in rr if (x["stage"],x["phase"])==("frame_wait","B"))
    need(last_idx>=2 and (rr[last_idx-2]["stage"],rr[last_idx-2]["phase"])==("frame_close","B")
         and (rr[last_idx-1]["stage"],rr[last_idx-1]["phase"])==("frame_close","E")
         and start_capture["qpc_100ns"]<=begin<=first_wait["qpc_100ns"]
         and rr[last_idx-2]["qpc_100ns"]<=end<=rr[last_idx-1]["qpc_100ns"],
         "P0_helper_future_capture_bounds_not_bound_to_native_stages")
    # ERROR receive timestamp is parent QPC truncated to ticks; equality
    # with floor(READY deadline) cannot distinguish the fractional boundary.
    need(terminal["qpc_100ns"]<=recv<=math.floor(e["at"]*TICKS) and recv!=deadline
         and data["received_after_ready_deadline"] is (recv>deadline),
         "P0_helper_future_ERROR_receive_or_deadline_flag_mismatch")
    starts=[x for x in provider if x["generation"]==g and x["stage"]=="provider_capture_start"]
    failures=[x for x in provider if x["generation"]==g and x["stage"]=="provider_failure"]
    failed_ack=[x for x in provider if x["generation"]==g and x["stage"]=="ack_queued" and x["detail"]=="failure"]
    aborts=[x for x in gui if x["generation"]==g and x["kind"]=="abort"]
    need(len(starts)==len(failures)==len(failed_ack)==len(aborts)==1
         and starts[0]["at"]<=e["at"]<=fail["at"]<=failed_ack[0]["at"]<=aborts[0]["at"],
         "P0_helper_future_parent_failure_ACK_abort_order_mismatch")
    # The provider, GUI and final reason retain the exact controlled numbers.
    pattern=r"ready=(\d+) frame=(\d+) begin=(\d+) end=(\d+) discarded=(\d+)"
    for detail in (fail["detail"],aborts[0]["detail"],str(manifest.get("abort_reason",""))):
        match=re.search(pattern,detail)
        need("WgcHelperFutureTimeout" in detail and match is not None
             and tuple(map(int,match.groups()))==(ready,frame,begin,end,count),
             "P0_helper_future_numeric_mismatch_between_failure_layers")
    forbidden={"provider_frame_received","candidate_write_start","candidate_persisted",
               "accepted_journal_durable","provider_qpc_rejection"}
    need(manifest.get("complete") is False and manifest.get("training_admissible") is False
         and not any(x["generation"]==g and (x["stage"] in forbidden
                     or (x["stage"]=="ack_queued" and x["detail"]!="failure")) for x in provider)
         and not any(x["generation"]>=g for x in manifest.get("accepted_frames",[]))
         and not any(x["generation"]==g and x["kind"]=="ack_accepted" for x in gui)
         and not any(x["generation"]>g and x["stage"]=="provider_capture_start" for x in provider),
         "P0_helper_future_FRAME_candidate_acceptance_or_later_generation_present")
    wait=post_discard[0] if len(post_discard)==2 else None
    return [{"generation":g,"classification":"native_helper_future_discard_timeout_verified",
             "helper_sha256":expected_hash,"native_discard_sequences":[x["sequence"] for x in discards],
             "native_failure_sequence":terminal["sequence"],"last_discard_frame_qpc_100ns":frame,
             "last_discard_capture_end_qpc_100ns":end,"capture_begin_qpc_100ns":begin,
             "future_margin_ticks":frame-end,"future_margin_ms":(frame-end)/10000,
             "discarded_count":count,"repeat_wait_begin_sequence":wait["sequence"] if wait else None,
             "repeat_wait_BEGIN_to_failure_ms":(terminal["qpc_100ns"]-wait["qpc_100ns"])/10000 if wait else None,
             "ready_qpc_100ns":ready,"work_deadline_qpc_100ns":work,"absolute_deadline_qpc_100ns":deadline,
             "native_failure_qpc_100ns":terminal["qpc_100ns"],"parent_ERROR_receive_qpc_100ns":recv,
             "failure_minus_work_deadline_ms":(terminal["qpc_100ns"]-work)/10000,
             "absolute_deadline_margin_at_ERROR_receive_ms":(deadline-recv)/10000,
             "received_after_ready_deadline":data["received_after_ready_deadline"],
             "deadline_flag_independently_verified":True,"no_FRAME_candidate_accepted_ACK_or_later_capture":True,
             "scope":"Observed strict future discard and terminal helper timeout only; no cause inferred for no next eligible frame or older gen8."}]

def classify_timeout(abort,reports,trace_valid):
    if abort.get("kind")=="no_gui_abort":
        return {"kind":"no_timeout_or_abort_observed","native_stage_known":False}
    if not trace_valid:
        return {"kind":"unknown_native_stage_due_missing_or_invalid_trace","native_stage_known":False,
                "parent_boundary":abort.get("kind")}
    target=next((r for r in reports if r["generation"]==abort.get("generation")),None)
    if target is None:
        return {"kind":"unknown_native_stage_no_trace_for_aborted_generation","native_stage_known":False,
                "parent_boundary":abort.get("kind")}
    if target["terminal"]=="frame_emitted" and not abort.get("provider_frame_received_count"):
        kind="native_frame_emission_completed_no_parent_FRAME_receipt"
    elif target["terminal"]=="frame_emitted":
        kind="native_emission_and_parent_receipt_observed_no_accepted_ACK"
    elif target["terminal"]=="failure":
        kind="native_failure_terminal_recorded"
    else:
        kind="native_recorded_prefix_ended_before_terminal"
    return {"kind":kind,"native_stage_known":True,
            "last_confirmed_native_stage":target["last_stage"],"last_confirmed_phase":target["last_phase"],
            "last_completed_stage":target["last_completed_stage"],
            "last_observed_open_stage":target["last_observed_open_stage"],
            "parent_boundary":abort.get("kind"),
            "causal_claim":"No underlying failing syscall or GPU/D3D cause established. Last stage means recorded observation only."}


def verify_trace_manifest(meta,records,raw_bytes,expected_hash,manifest,planned,source_plan,provider,gui,reports,meta_bytes):
    """Bind durable sideband and external frozen plan; incomplete EOF prefix may be diagnostic."""
    need(isinstance(meta,dict),"missing_trace_summary_manifest")
    need(type(meta.get("schema_version")) is int and meta.get("schema_version")==1 and meta.get("trace_variant")==TRACE_VARIANT
         and meta.get("helper_sha256")==expected_hash and meta.get("run_id")==manifest.get("run_id")
         and meta.get("trace_file")=="native_stage_trace.jsonl"
         and meta.get("trace_scope")=="diagnostic_only_no_pixels","trace_summary_identity_mismatch")
    need(meta.get("trace_sha256")==sha256(raw_bytes).hexdigest() and
         type(meta.get("record_count")) is int and meta.get("record_count")==len(records)
         and type(meta.get("durable_count")) is int and meta.get("durable_count")==len(records),"trace_summary_hash_count_or_durable_mismatch")
    need(meta.get("overflow") is False and meta.get("error") in ("",None) and meta.get("drained") is True,
         "trace_summary_reports_loss_error_or_undrained_stream")
    need(meta.get("last_confirmed")== (records[-1] if records else None),"trace_summary_last_record_mismatch")
    need(source_plan is not None and source_plan.is_file(),"external_predeclared_source_plan_unavailable")
    need(source_plan.stat().st_size<=1_000_000,"external_source_plan_size_exceeds_bound")
    frozen_bytes=source_plan.read_bytes()
    need(meta.get("source_plan_sha256")==sha256(frozen_bytes).hexdigest(),"trace_external_source_plan_hash_mismatch")
    frozen=json.loads(frozen_bytes.decode("utf-8-sig"))
    # The P0 collector accepts only the exact explicitly declared SceneSpecs.
    # An optional older diagnostic context can coexist, but is not the P0
    # source-plan hash or a licence to select an implicit subset.
    need(isinstance(frozen,dict) and frozen.get("stage_helper_sha256")==expected_hash
         and frozen.get("training_admissible") is False,"trace_external_plan_helper_or_training_scope_mismatch")
    selected=frozen.get("selected_specs",frozen.get("scenes"))
    need(planned.get("diagnostic")==manifest.get("diagnostic"),"trace_diagnostic_context_mismatch")
    need(isinstance(selected,list) and planned.get("scenes")==selected and
         planned.get("planned_count")==manifest.get("planned_count")==len(selected),
         "trace_frozen_plan_scene_mismatch")
    need(manifest.get("events")==gui,"parent_GUI_trace_disagrees_with_final_manifest")
    if records:
        need(meta.get("session_id")==records[0]["session_id"],"trace_summary_session_mismatch")
    expected_count=meta.get("generation_count")
    need(type(expected_count) is int and len(reports)<=expected_count<=min(MAX_GENS,len(selected))
         and expected_count-len(reports)<=1,"trace_expected_generation_inventory_mismatch")
    started=sorted({x["generation"] for x in provider if x["stage"]=="provider_capture_start"})
    need(started==list(range(1,len(started)+1)) and expected_count<=len(started)<=expected_count+1,
         "trace_expected_generation_count_not_bound_to_parent_attempts")
    terminal=[{"generation":r["generation"],"stage":"emit_frame" if r["terminal"]=="frame_emitted" else "failure",
               "sequence":r["last_sequence"]} for r in reports if r["terminal"] in ("frame_emitted","failure")]
    need(meta.get("terminal_generations")==terminal,"trace_summary_terminal_generation_mismatch")
    expected_complete=len(terminal)==expected_count
    need(meta.get("complete") is expected_complete,"trace_summary_false_completion_claim")
    if manifest.get("complete") is True:
        need(expected_complete and expected_count==len(selected) and
             all(t["stage"]=="emit_frame" for t in terminal),"complete_capture_missing_terminal_native_traces")
    expected_stage_context={"variant":TRACE_VARIANT,"source_plan_sha256":meta["source_plan_sha256"],
                            "helper_sha256":expected_hash,"trace_file":"native_stage_trace.jsonl",
                            "trace_manifest":"stage_trace_manifest.json","diagnostic_only":True,
                            "training_admissible":False}
    for inventory in (planned,manifest):
        stage=inventory.get("stage_instrumentation")
        need(isinstance(stage,dict) and stage==expected_stage_context and stage.get("diagnostic_only") is True
             and stage.get("training_admissible") is False,"parent_stage_instrumentation_context_mismatch")
    need(manifest.get("training_admissible") is False and manifest.get("diagnostic_failed") is False
         and manifest.get("worker_still_live_at_shutdown") is False,"parent_stage_diagnostic_or_shutdown_scope_invalid")
    main_summary=manifest.get("stage_trace")
    need(isinstance(main_summary,dict) and set(main_summary)=={"manifest_sha256","record_count","complete"}
         and main_summary.get("manifest_sha256")==sha256(meta_bytes).hexdigest()
         and type(main_summary.get("record_count")) is int and main_summary["record_count"]==len(records)
         and main_summary.get("complete") is expected_complete,"parent_stage_summary_hash_count_or_completion_mismatch")
    return {"trace_stream_drained":True,"trace_all_expected_generations_terminal":expected_complete,
            "expected_generation_count":expected_count,"terminal_generation_count":len(terminal),
            "source_plan_sha256":meta["source_plan_sha256"],"parent_stage_manifest_binding_verified":True}


def stage_audit(root,expected_hash,helper=None,source_plan=None):
    result={"variant":TRACE_VARIANT,"artifact":root.name,"training_eligible_records":0,
            "training_admitted":False,"scope":"offline native trace integrity, no new captures or causal action labels"}
    try:
        base=audit_path(root,expected_hash,helper)
        result["accepted_provenance"]={k:base.get(k) for k in ("manifest_complete","verified_acknowledged_records",
            "orphan_frames","orphan_journals","faults","complete_provenance_for_localization","visual_training_eligible_records",
            "helper_binary_hash_reverified") if k in base}
    except (InvalidWgcRecord,InvalidPassiveRecord,ValueError,TypeError,OSError,KeyError) as exc:
        result["accepted_provenance"]={"complete_provenance_for_localization":False,"error":str(exc)}
    try:
        manifest=read_json(root/"manifest.json")
        provider=load_optional_trace(root/"provider_trace.jsonl","stage")
        gui=load_optional_trace(root/"gui_trace.jsonl","kind")
        need(isinstance(manifest,dict),"invalid_final_manifest")
    except (TraceRejected,OSError,ValueError,TypeError) as exc:
        result.update(trace_status="unknown_final_manifest_or_parent_trace_unavailable",trace_error=str(exc),
                      timeout_classification={"kind":"unknown_native_stage","native_stage_known":False})
        return result
    abort=parent_deadline_observation(manifest,provider,gui)
    result["parent_boundary"]=abort
    trace_path=root/"native_stage_trace.jsonl";meta_path=root/"stage_trace_manifest.json"
    if not trace_path.is_file() or not meta_path.is_file():
        result.update(trace_status="missing_uninstrumented_or_incomplete_native_trace",
                      timeout_classification=classify_timeout(abort,[],False))
        return result
    try:
        need(trace_path.stat().st_size<=MAX_TOTAL*2048 and meta_path.stat().st_size<=65536,
             "native_trace_or_summary_size_exceeds_bound")
        raw=trace_path.read_bytes()
        records=read_jsonl(trace_path)
        meta_bytes=meta_path.read_bytes()
        meta=json.loads(meta_bytes.decode("utf-8-sig"))
        need(bool(records),"empty_native_trace")
        need(not result.get("accepted_provenance",{}).get("faults") and
             "error" not in result.get("accepted_provenance",{}),"accepted_provenance_integrity_faults")
        reports,run,session=validate_records(records,expected_hash,expected_run=manifest.get("run_id"))
        summary=verify_trace_manifest(meta,records,raw,expected_hash,manifest,read_json(root/"planned_manifest.json"),
                                      source_plan,provider,gui,reports,meta_bytes)
        cross_bind(manifest,records,reports,provider,gui)
        future_evidence=verify_helper_future_timeout(manifest,records,reports,provider,gui,expected_hash)
        if future_evidence:
            need(result["accepted_provenance"].get("helper_binary_hash_reverified") is True,
                 "P0_helper_future_reviewed_binary_not_reverified")
        classification=classify_timeout(abort,reports,True)
        if future_evidence:
            classification["kind"]="native_helper_future_discard_timeout_verified"
        result.update(trace_status="verified_numeric_stage_trace",trace_records=len(records),trace_summary=summary,
                      generation_reports=reports,helper_future_timeout_evidence=future_evidence,
                      timeout_classification=classification)
    except (TraceRejected,OSError,ValueError,TypeError,KeyError,AttributeError) as exc:
        result.update(trace_status="unknown_due_trace_integrity_or_lifecycle_failure",trace_error=str(exc),
                      timeout_classification=classify_timeout(abort,[],False))
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",required=True,type=Path)
    p.add_argument("--expected-helper-sha256",required=True)
    p.add_argument("--helper-binary",type=Path)
    p.add_argument("--source-plan",type=Path,help="external predeclared source scene plan bound by SHA256")
    p.add_argument("--report",type=Path)
    a=p.parse_args()
    r=stage_audit(a.dataset,a.expected_helper_sha256.lower(),a.helper_binary,a.source_plan)
    text=json.dumps(r,indent=2)
    print(text)
    if a.report:a.report.write_text(text+"\n",encoding="utf-8")
    return 0 if r.get("trace_status")=="verified_numeric_stage_trace" and r["accepted_provenance"].get("complete_provenance_for_localization") else 1


if __name__=="__main__":
    raise SystemExit(main())
