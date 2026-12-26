"""CPU-only tests for bounded P0 native stage evidence and timeout classification."""
from copy import deepcopy
from pathlib import Path
import json
import sys

import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools")]
from duplex_wgc_stage_trace_audit import (
    TraceRejected,TRACE_VARIANT,SCHEMA_VERSION,OWNER_PREFIX,FRAME_LOOP,REPEAT_FRAME_LOOP,TERMINAL,
    pairs,validate_records,cross_bind,classify_timeout,parent_deadline_observation,read_jsonl,
    verify_trace_manifest,
)

HELPER="a"*64
RUN="fixture_run"
SESSION="1"*32
NORMAL=[("command","E")]+pairs(OWNER_PREFIX)+pairs(FRAME_LOOP)+pairs(TERMINAL)


def records(events=NORMAL,gen=1,seq0=0,ready=10_000_000):
    out=[]
    for i,event in enumerate(events,1):
        stage,phase=event[:2]
        qpc=ready+100_000+i*10_000
        # A discarded candidate's last frame stamp was ahead of capture end,
        # while its diagnostic is emitted after that capture_end.
        a,b=(qpc+5_000,qpc-1_000) if stage=="future_discard" else (0,0)
        out.append({"schema_version":SCHEMA_VERSION,"trace_variant":TRACE_VARIANT,"run_id":RUN,
                    "session_id":SESSION,"helper_sha256":HELPER,"generation":gen,"sequence":seq0+i,
                    "qpc_100ns":qpc,"ready_qpc_100ns":ready,"deadline_qpc_100ns":ready+30_000_000,
                    "work_deadline_qpc_100ns":ready+29_500_000,"stage":stage,"phase":phase,
                    "arg0":a,"arg1":b,"parent_received_at":(qpc+5_000)/10_000_000})
    return out


def test_exact_normal_lifecycle_close_before_emit():
    rows=records()
    reports,run,session=validate_records(rows,HELPER)
    r=reports[0]
    assert r["terminal"]=="frame_emitted" and r["last_stage"]=="emit_frame" and r["last_phase"]=="E"
    assert r["last_observed_open_stage"] is None and r["future_discard_records"]==0
    assert run==RUN and session==SESSION
    close=next(x for x in rows if x["stage"]=="session_close" and x["phase"]=="E")
    emit=next(x for x in rows if x["stage"]=="emit_frame" and x["phase"]=="B")
    assert close["qpc_100ns"]<emit["qpc_100ns"]


def test_future_discard_repeat_excludes_staging_after_first_candidate():
    events=[("command","E")]+pairs(OWNER_PREFIX)+pairs(FRAME_LOOP)+[("future_discard","X")]+pairs(REPEAT_FRAME_LOOP)+pairs(TERMINAL)
    report=validate_records(records(events),HELPER)[0][0]
    assert report["future_discard_records"]==1 and report["terminal"]=="frame_emitted"
    wrong=[("command","E")]+pairs(OWNER_PREFIX)+pairs(FRAME_LOOP)+[("future_discard","X")]+pairs(FRAME_LOOP)+pairs(TERMINAL)
    with pytest.raises(TraceRejected,match="lifecycle_out_of_order"):
        validate_records(records(wrong),HELPER)


def test_future_discard_wrong_location_or_nonfuture_values_rejected():
    with pytest.raises(TraceRejected,match="future_discard_outside"):
        validate_records(records([("command","E"),("future_discard","X")]),HELPER)
    events=[("command","E")]+pairs(OWNER_PREFIX)+pairs(FRAME_LOOP)+[("future_discard","X")]
    rows=records(events)
    rows[-1]["arg0"]=rows[-1]["arg1"]
    with pytest.raises(TraceRejected,match="future_discard_numeric"):
        validate_records(rows,HELPER)


def test_open_stage_prefix_classifies_last_observed_not_root_cause():
    rs=records([("command","E"),("item","B"),("item","E"),("device","B")])
    r=validate_records(rs,HELPER)[0]
    out=classify_timeout({"kind":"gui_ACK_deadline","generation":1},r,True)
    assert out["kind"]=="native_recorded_prefix_ended_before_terminal" and out["native_stage_known"]
    assert out["last_observed_open_stage"]=="device" and out["last_completed_stage"]=="item"
    assert "not" in r[0]["scope"] and "No underlying" in out["causal_claim"]


def test_native_failure_terminal_distinct_from_open_prefix():
    rs=records([("command","E"),("item","B"),("failure","X")])
    r=validate_records(rs,HELPER)[0]
    out=classify_timeout({"kind":"other_GUI_abort","generation":1},r,True)
    assert out["kind"]=="native_failure_terminal_recorded" and out["last_observed_open_stage"]=="item"
    nxt=records(NORMAL,gen=2,seq0=len(rs),ready=50_000_000)
    with pytest.raises(TraceRejected,match="next_generation_after_unfinished_or_failed"):
        validate_records(rs+nxt,HELPER)


def test_native_emission_complete_without_parent_receipt_is_boundary_not_cause():
    reports=validate_records(records(),HELPER)[0]
    out=classify_timeout({"kind":"gui_ACK_deadline","generation":1,"provider_frame_received_count":0},reports,True)
    assert out["kind"]=="native_frame_emission_completed_no_parent_FRAME_receipt"
    out=classify_timeout({"kind":"gui_ACK_deadline","generation":1,"provider_frame_received_count":1},reports,True)
    assert out["kind"]=="native_emission_and_parent_receipt_observed_no_accepted_ACK"


@pytest.mark.parametrize("mut,error",[
    (lambda rs:rs[1].update(sequence=1),"sequence_gap_duplicate_or_reorder"),
    (lambda rs:rs[2].update(sequence=8),"sequence_gap_duplicate_or_reorder"),
    (lambda rs:rs[1].update(helper_sha256="b"*64),"identity_mismatch"),
    (lambda rs:rs[1].update(session_id="2"*32),"session_or_run_changed"),
    (lambda rs:rs[1].update(ready_qpc_100ns=1),"READY_deadline_mismatch"),
    (lambda rs:rs[1].update(work_deadline_qpc_100ns=39_500_001),"READY_deadline_mismatch"),
    (lambda rs:rs[1].update(qpc_100ns=9_999_999),"stale_or_emitted_after_absolute_deadline"),
    (lambda rs:rs[1].update(parent_received_at=4.01),"delivered_after_absolute_deadline"),
    (lambda rs:rs[1].update(parent_received_at=1.0),"timestamp_after_parent_receipt"),
    (lambda rs:rs[1].update(stage="unrecognized"),"unknown_native_stage_or_phase"),
    (lambda rs:rs[1].update(arg0=7),"unexpected_nonzero_stage_arguments"),
    (lambda rs:rs[1].update(stage="device"),"lifecycle_out_of_order"),
])
def test_fail_closed_stale_missing_or_wrong_identity(mut,error):
    rs=records()
    mut(rs)
    with pytest.raises(TraceRejected,match=error):
        validate_records(rs,HELPER)
    assert not classify_timeout({"kind":"gui_ACK_deadline","generation":1},[],False)["native_stage_known"]


def test_same_tick_allowed_but_qpc_rollback_rejected():
    rs=records()
    rs[1]["qpc_100ns"]=rs[0]["qpc_100ns"]
    assert validate_records(rs,HELPER)[0][0]["terminal"]=="frame_emitted"
    rs[2]["qpc_100ns"]=rs[0]["qpc_100ns"]-1
    with pytest.raises(TraceRejected,match="qpc_or_receipt_reordered"):
        validate_records(rs,HELPER)


def test_global_consecutive_generation_and_sequence():
    first=records()
    second=records(gen=2,seq0=len(first),ready=50_000_000)
    assert len(validate_records(first+second,HELPER)[0])==2
    second=records(gen=3,seq0=len(first),ready=50_000_000)
    with pytest.raises(TraceRejected,match="generation_gap_or_reorder"):
        validate_records(first+second,HELPER)


def test_caps_and_read_line_bound(tmp_path):
    with pytest.raises(TraceRejected,match="total_record_cap"):
        validate_records([{}]*1025,HELPER)
    p=tmp_path/"t.jsonl"; p.write_text("x"*2050,encoding="utf8")
    with pytest.raises(TraceRejected,match="line_exceeds_bound|file_size_exceeds_bound"):
        read_jsonl(p)


def parent_records():
    provider=[{"stage":stage,"generation":1,"at":at,"detail":"candidate" if stage=="ack_queued" else ""}
              for stage,at in (("provider_capture_start",1.01),("provider_frame_received",1.2),
                  ("candidate_write_start",1.21),("candidate_persisted",1.22),("ack_queued",1.23),
                  ("accepted_journal_durable",1.25))]
    provider.append({"stage":"provider_closed","generation":1,"at":1.3,"detail":""})
    gui=[{"kind":"ready_published","generation":1,"at":1.0,"detail":""},
         {"kind":"ack_accepted","generation":1,"at":1.24,"detail":""}]
    manifest={"accepted_frames":[{"generation":1,"ready_at":1.0,"deadline":4.0,
         "wgc":{"run_id":RUN,"session_id":SESSION,"helper_sha256":HELPER,"qpc_capture_end_100ns":10_200_000}}]}
    return manifest,provider,gui


def test_cross_bind_requires_session_close_before_FRAME_and_ACK_then_journal():
    rs=records();report=validate_records(rs,HELPER)[0];m,p,g=parent_records()
    assert cross_bind(m,rs,report,p,g)["kind"]=="no_gui_abort"
    p[-1]["at"]=1.10
    with pytest.raises(TraceRejected,match="helper_closed_before_ack"):
        cross_bind(m,rs,report,p,g)


def test_cross_bind_rejects_accepted_incomplete_native_emission():
    truncated=records(NORMAL[:-1])
    report=validate_records(truncated,HELPER)[0];m,p,g=parent_records()
    with pytest.raises(TraceRejected,match="without_complete_native_emission"):
        cross_bind(m,truncated,report,p,g)


def test_cross_bind_rejects_out_of_order_native_parent_timing():
    rs=records();report=validate_records(rs,HELPER)[0];m,p,g=parent_records()
    p[1]["at"]=1.001
    with pytest.raises(TraceRejected,match="FRAME_or_ACK_before_native_close"):
        cross_bind(m,rs,report,p,g)


def test_old_GUI_first_timeout_with_no_native_trace_stays_unknown():
    provider=[{"stage":"provider_capture_start","generation":8,"at":1131.8113405,"detail":""},
              {"stage":"provider_failure","generation":8,"at":1134.8350742,"detail":"Owned WGC helper deadline exceeded"}]
    gui=[{"kind":"ready_published","generation":8,"at":1131.8110596,"detail":""},
         {"kind":"abort","generation":8,"at":1134.8116336,"detail":"TimeoutError: Capture ACK deadline"}]
    abort=parent_deadline_observation({"accepted_frames":[]},provider,gui)
    assert abort["kind"]=="gui_ACK_deadline_preceded_provider_failure"
    assert abort["provider_failure_after_gui_abort_ms"]==pytest.approx(23.4406)
    c=classify_timeout(abort,[],False)
    assert c["kind"]=="unknown_native_stage_due_missing_or_invalid_trace"
    assert c["native_stage_known"] is False


def make_ledger_fixture(tmp_path,events=NORMAL,expected=1,drained=True):
    import hashlib
    from openskydive.duplex.wgc_owned_stage_provider import StageTraceLedger
    source=tmp_path/"predeclared.json"
    scenes=[{"scene_id":f"fixture-{i}","seed":100+i} for i in range(expected)]
    source.write_text(json.dumps({"selected_specs":scenes,"stage_helper_sha256":HELPER,
                                  "training_admissible":False}),encoding="utf8")
    digest=hashlib.sha256(source.read_bytes()).hexdigest()
    trace_root=tmp_path/"trace"
    trace_root.mkdir()
    ledger=StageTraceLedger(trace_root,RUN,HELPER,digest)
    ledger.bind_session(SESSION)
    rs=records(events)
    ledger.expect(1,10_000_000,40_000_000,39_500_000)
    for x in rs:
        line=("P0TRACE 1 "+" ".join(str(x[k]) for k in
            ("generation","sequence","qpc_100ns","ready_qpc_100ns","deadline_qpc_100ns",
             "work_deadline_qpc_100ns","stage","phase","arg0","arg1"))+"\n").encode("ascii")
        ledger.accept_line(line,x["parent_received_at"])
    if events==NORMAL and expected==2:
        # Simulate next command issued before any stage lines appear, then EOF.
        ledger.expect(2,50_000_000,80_000_000,79_500_000)
    meta=ledger.finish(drained)
    raw=(trace_root/"native_stage_trace.jsonl").read_bytes()
    actual=read_jsonl(trace_root/"native_stage_trace.jsonl")
    reports=validate_records(actual,HELPER)[0]
    context={"variant":TRACE_VARIANT,"source_plan_sha256":digest,"helper_sha256":HELPER,
             "trace_file":"native_stage_trace.jsonl","trace_manifest":"stage_trace_manifest.json",
             "diagnostic_only":True,"training_admissible":False}
    planned={"planned_count":expected,"scenes":scenes,"stage_instrumentation":context}
    provider=[{"stage":"provider_capture_start","generation":i+1,"at":1.+4*i,"detail":""} for i in range(expected)]
    gui=[{"kind":"ready_published","generation":i+1,"at":1.+4*i,"detail":""} for i in range(expected)]
    meta_bytes=(trace_root/"stage_trace_manifest.json").read_bytes()
    manifest={"run_id":RUN,"planned_count":expected,"complete":False,"events":gui,"accepted_frames":[],
              "stage_instrumentation":dict(context),"training_admissible":False,"diagnostic_failed":False,
              "worker_still_live_at_shutdown":False,
              "stage_trace":{"manifest_sha256":hashlib.sha256(meta_bytes).hexdigest(),
                             "record_count":len(actual),"complete":meta["complete"]}}
    return meta,actual,raw,source,planned,manifest,provider,gui,reports

def verify_fixture(meta,rs,raw,helper,m,p,source,provider,gui,reports,raw_meta=None):
    if raw_meta is None and source is not None:
        raw_meta=(source.parent/"trace"/"stage_trace_manifest.json").read_bytes()
    return verify_trace_manifest(meta,rs,raw,helper,m,p,source,provider,gui,reports,raw_meta or b"")



def test_actual_producer_ledger_durable_complete_trace_cpu(tmp_path):
    meta,rs,raw,source,p,m,provider,gui,reports=make_ledger_fixture(tmp_path)
    summary=verify_fixture(meta,rs,raw,HELPER,m,p,source,provider,gui,reports)
    assert summary["trace_stream_drained"] and summary["trace_all_expected_generations_terminal"]
    assert summary["expected_generation_count"]==summary["terminal_generation_count"]==1


def test_drained_incomplete_open_stage_is_diagnostic_not_capture_complete(tmp_path):
    ev=[("command","E"),("item","B"),("item","E"),("device","B")]
    meta,rs,raw,source,p,m,provider,gui,reports=make_ledger_fixture(tmp_path,ev)
    summary=verify_fixture(meta,rs,raw,HELPER,m,p,source,provider,gui,reports)
    assert summary["trace_stream_drained"] and not summary["trace_all_expected_generations_terminal"]
    assert meta["complete"] is False and summary["terminal_generation_count"]==0
    out=classify_timeout({"kind":"gui_ACK_deadline","generation":1},reports,True)
    assert out["native_stage_known"] and out["last_observed_open_stage"]=="device"


def test_missing_entire_final_attempt_remains_unknown_for_that_generation(tmp_path):
    meta,rs,raw,source,p,m,provider,gui,reports=make_ledger_fixture(tmp_path,expected=2)
    summary=verify_fixture(meta,rs,raw,HELPER,m,p,source,provider,gui,reports)
    assert summary["expected_generation_count"]==2 and summary["terminal_generation_count"]==1
    out=classify_timeout({"kind":"gui_ACK_deadline","generation":2},reports,True)
    assert not out["native_stage_known"] and out["kind"]=="unknown_native_stage_no_trace_for_aborted_generation"


@pytest.mark.parametrize("change,err",[
    (lambda x:x.update(trace_sha256="f"*64),"hash_count_or_durable"),
    (lambda x:x.update(durable_count=0),"hash_count_or_durable"),
    (lambda x:x.update(overflow=True),"loss_error_or_undrained"),
    (lambda x:x.update(drained=False),"loss_error_or_undrained"),
    (lambda x:x.update(error="trace_parse_failed"),"loss_error_or_undrained"),
    (lambda x:x.update(last_confirmed=None),"last_record_mismatch"),
    (lambda x:x.update(terminal_generations=[]),"terminal_generation_mismatch"),
    (lambda x:x.update(source_plan_sha256="b"*64),"external_source_plan_hash_mismatch"),
    (lambda x:x.update(complete=False),"false_completion_claim"),
])
def test_summary_integrity_and_loss_fail_closed(tmp_path,change,err):
    meta,rs,raw,source,p,m,provider,gui,reports=make_ledger_fixture(tmp_path)
    change(meta)
    with pytest.raises(TraceRejected,match=err):
        verify_fixture(meta,rs,raw,HELPER,m,p,source,provider,gui,reports)


def test_external_plan_required_and_exact_scene_match(tmp_path):
    meta,rs,raw,source,p,m,provider,gui,reports=make_ledger_fixture(tmp_path)
    with pytest.raises(TraceRejected,match="source_plan_unavailable"):
        verify_fixture(meta,rs,raw,HELPER,m,p,None,provider,gui,reports)
    p["scenes"][0]["seed"]=999
    with pytest.raises(TraceRejected,match="frozen_plan_scene_mismatch"):
        verify_fixture(meta,rs,raw,HELPER,m,p,source,provider,gui,reports)


def test_abort_trace_bound_to_absolute_deadline_and_no_late_rows():
    ev=[("command","E"),("item","B")]
    rs=records(ev)
    reports=validate_records(rs,HELPER)[0]
    manifest={"accepted_frames":[]}
    provider=[{"stage":"provider_capture_start","generation":1,"at":1.01,"detail":""}]
    gui=[{"kind":"ready_published","generation":1,"at":1.0,"detail":""},
         {"kind":"abort","generation":1,"at":4.01,"detail":"TimeoutError: Capture ACK deadline"}]
    assert cross_bind(manifest,rs,reports,provider,gui)["generation"]==1
    gui[1]["at"]=3.99
    with pytest.raises(TraceRejected,match="deadline_after_parent"):
        cross_bind(manifest,rs,reports,provider,gui)


def test_parent_frame_receipt_must_follow_emit_end_receipt():
    rs=records();report=validate_records(rs,HELPER)[0];m,p,g=parent_records()
    p[1]["at"]=rs[-2]["parent_received_at"]
    with pytest.raises(TraceRejected,match="FRAME_before_native_emit_END_receipt"):
        cross_bind(m,rs,report,p,g)


@pytest.mark.parametrize("change,error",[
    (lambda p,m:p["stage_instrumentation"].update(diagnostic_only=False),"instrumentation_context_mismatch"),
    (lambda p,m:m["stage_instrumentation"].update(training_admissible=0),"instrumentation_context_mismatch"),
    (lambda p,m:m.update(training_admissible=True),"diagnostic_or_shutdown_scope_invalid"),
    (lambda p,m:m.update(worker_still_live_at_shutdown=True),"diagnostic_or_shutdown_scope_invalid"),
    (lambda p,m:m.update(diagnostic_failed=True),"diagnostic_or_shutdown_scope_invalid"),
    (lambda p,m:m["stage_trace"].update(manifest_sha256="f"*64),"summary_hash_count_or_completion_mismatch"),
    (lambda p,m:m["stage_trace"].update(record_count=0),"summary_hash_count_or_completion_mismatch"),
    (lambda p,m:m["stage_trace"].update(complete=False),"summary_hash_count_or_completion_mismatch"),
])
def test_main_manifest_binding_fail_closed(tmp_path,change,error):
    meta,rs,raw,source,p,m,provider,gui,reports=make_ledger_fixture(tmp_path)
    change(p,m)
    with pytest.raises(TraceRejected,match=error):
        verify_fixture(meta,rs,raw,HELPER,m,p,source,provider,gui,reports)


def test_primary_manifest_binds_exact_trace_summary_raw_bytes(tmp_path):
    meta,rs,raw,source,p,m,provider,gui,reports=make_ledger_fixture(tmp_path)
    actual=(source.parent/"trace"/"stage_trace_manifest.json").read_bytes()
    assert verify_fixture(meta,rs,raw,HELPER,m,p,source,provider,gui,reports,actual)["parent_stage_manifest_binding_verified"]
    with pytest.raises(TraceRejected,match="summary_hash_count_or_completion_mismatch"):
        verify_fixture(meta,rs,raw,HELPER,m,p,source,provider,gui,reports,actual+b"\n")


def test_predeclared_stage_plan_binds_helper_and_diagnostic_only(tmp_path):
    import hashlib
    meta,rs,raw,source,p,m,provider,gui,reports=make_ledger_fixture(tmp_path)
    frozen=json.loads(source.read_bytes())
    frozen["stage_helper_sha256"]="b"*64
    source.write_text(json.dumps(frozen),encoding="utf8")
    meta["source_plan_sha256"]=hashlib.sha256(source.read_bytes()).hexdigest()
    with pytest.raises(TraceRejected,match="external_plan_helper_or_training_scope_mismatch"):
        verify_fixture(meta,rs,raw,HELPER,m,p,source,provider,gui,reports)


@pytest.mark.parametrize("stage,phase",[("session_close","E"),("emit_frame","B")])
def test_close_and_emit_begin_must_precede_work_budget(stage,phase):
    rs=records()
    row=next(x for x in rs if (x["stage"],x["phase"])==(stage,phase))
    q=row["work_deadline_qpc_100ns"]
    for r in rs[row["sequence"]-1:]:
        r["qpc_100ns"]=q;r["parent_received_at"]=(q+1)/10_000_000
    with pytest.raises(TraceRejected,match="work_deadline"):
        validate_records(rs,HELPER)


def helper_future_fixture(*,repeat_wait=True,two_discards=False):
    from duplex_wgc_stage_trace_audit import P0_HELPER_FUTURE_SHA256
    event=[("command","E")]+pairs(OWNER_PREFIX)+pairs(FRAME_LOOP)+[("future_discard","X")]
    if two_discards:
        event+=pairs(REPEAT_FRAME_LOOP)+[("future_discard","X")]
    if repeat_wait:event.append(("frame_wait","B"))
    event.append(("failure","X"))
    rs=records(event)
    for i,x in enumerate(rs):
        x["helper_sha256"]=P0_HELPER_FUTURE_SHA256
        if x["stage"]=="future_discard":
            x["arg1"]=rs[i-1]["qpc_100ns"]-1
            x["arg0"]=x["arg1"]+16_042
    ds=[x for x in rs if x["stage"]=="future_discard"];last=ds[-1]
    first=next(x for x in rs if (x["stage"],x["phase"])==("frame_wait","B"))
    ready=rs[0]["ready_qpc_100ns"];begin=first["qpc_100ns"]-1;recv=rs[-1]["qpc_100ns"]+30_000
    data={"schema_version":1,"reason_code":"helper_future_frame_discard_timeout","ready_qpc_100ns":ready,
          "last_frame_qpc_100ns":last["arg0"],"capture_begin_qpc_100ns":begin,"capture_end_qpc_100ns":last["arg1"],
          "discarded_count":len(ds),"parent_receive_qpc_100ns":recv,"received_after_ready_deadline":False}
    detail=f"WgcHelperFutureTimeout: Owned strict WGC helper discarded future frame(s) until deadline: ready={ready} frame={last['arg0']} begin={begin} end={last['arg1']} discarded={len(ds)}"
    at=(recv+10_000)/10_000_000
    provider=[{"stage":"provider_capture_start","generation":1,"at":1.01,"detail":""},
              {"stage":"provider_helper_future_rejection","generation":1,"at":at,"detail":"numeric","helper_future_rejection":data},
              {"stage":"provider_failure","generation":1,"at":at+.001,"detail":detail},
              {"stage":"ack_queued","generation":1,"at":at+.002,"detail":"failure"}]
    gui=[{"kind":"ready_published","generation":1,"at":1.0,"detail":""},
         {"kind":"abort","generation":1,"at":at+.003,"detail":detail}]
    manifest={"helper_sha256":P0_HELPER_FUTURE_SHA256,"accepted_frames":[],"complete":False,
              "training_admissible":False,"abort_reason":detail}
    reports=validate_records(rs,P0_HELPER_FUTURE_SHA256)[0]
    return manifest,rs,reports,provider,gui,P0_HELPER_FUTURE_SHA256


@pytest.mark.parametrize("repeat_wait,two_discards",[(True,False),(False,False),(True,True)])
def test_p0_helper_future_timeout_exact_native_cross_binding(repeat_wait,two_discards):
    from duplex_wgc_stage_trace_audit import verify_helper_future_timeout
    fixture=helper_future_fixture(repeat_wait=repeat_wait,two_discards=two_discards)
    cross_bind(*fixture[:-1])
    e=verify_helper_future_timeout(*fixture)[0]
    assert e["future_margin_ticks"]==16_042 and e["future_margin_ms"]==1.6042
    assert e["discarded_count"]==(2 if two_discards else 1)
    assert e["deadline_flag_independently_verified"] and not e["received_after_ready_deadline"]
    assert bool(e["repeat_wait_begin_sequence"]) is repeat_wait


@pytest.mark.parametrize("mutate,error",[
    (lambda m,r,t,p,g:p.pop(1),"missing_duplicate_or_wrong_generation"),
    (lambda m,r,t,p,g:p.insert(1,deepcopy(p[1])),"missing_duplicate_or_wrong_generation"),
    (lambda m,r,t,p,g:m.update(helper_sha256="b"*64),"wrong_reviewed_helper"),
    (lambda m,r,t,p,g:p[1]["helper_future_rejection"].update(discarded_count=2),"numeric_mismatch"),
    (lambda m,r,t,p,g:p[1]["helper_future_rejection"].update(last_frame_qpc_100ns=1),"numeric_mismatch"),
    (lambda m,r,t,p,g:p[1]["helper_future_rejection"].update(capture_begin_qpc_100ns=10_000_000),"capture_bounds"),
    (lambda m,r,t,p,g:p[1]["helper_future_rejection"].update(ready_qpc_100ns=10_000_001),"numeric_mismatch"),
    (lambda m,r,t,p,g:p[1]["helper_future_rejection"].update(received_after_ready_deadline=True),"ERROR_receive_or_deadline"),
    (lambda m,r,t,p,g:p[1]["helper_future_rejection"].update(parent_receive_qpc_100ns=1),"ERROR_receive_or_deadline"),
    (lambda m,r,t,p,g:g[-1].update(detail="WgcHelperFutureTimeout: ready=1 frame=2 begin=1 end=1 discarded=1"),"numeric_mismatch_between_failure_layers"),
    (lambda m,r,t,p,g:p.append({"stage":"provider_frame_received","generation":1,"at":p[-1]["at"],"detail":""}),"FRAME_candidate_acceptance"),
    (lambda m,r,t,p,g:m.update(accepted_frames=[{"generation":1}]),"FRAME_candidate_acceptance"),
    (lambda m,r,t,p,g:p.append({"stage":"provider_capture_start","generation":2,"at":p[-1]["at"],"detail":""}),"later_generation_present"),
    (lambda m,r,t,p,g:t[0].update(terminal="prefix"),"without_native_failure_terminal"),
])
def test_p0_helper_future_fail_closed_on_mismatch(mutate,error):
    from duplex_wgc_stage_trace_audit import verify_helper_future_timeout
    m,r,t,p,g,h=helper_future_fixture()
    mutate(m,r,t,p,g)
    with pytest.raises(TraceRejected,match=error):
        verify_helper_future_timeout(m,r,t,p,g,h)


def test_p0_future_recoveries_without_typed_ERROR_not_reclassified():
    from duplex_wgc_stage_trace_audit import verify_helper_future_timeout
    m,r,t,p,g,h=helper_future_fixture()
    assert verify_helper_future_timeout(m,r,t,[],[],h)==[]
