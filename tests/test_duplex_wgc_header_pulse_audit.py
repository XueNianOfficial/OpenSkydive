"""Independent CPU-only P2 diagnostic tests. Never launch Tk or a helper."""
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools")]
from duplex_wgc_header_pulse_audit import (
    BASE_COLORS,BLOCKS,COLORS,P2_HELPER_SHA256,MAX_RECORDS,VARIANT,SOURCE_FILES,PulseRejected,
    codeword,decode_header,pulse_policy,read_pulse_trace,validate_context,verify_summary,
    verify_requests,verify_observation,compare_semantic_rgb,pulse_audit,
)
from duplex_passive_audit import InvalidPassiveRecord,canonical

HELPER=P2_HELPER_SHA256
RUN="p2_fixture_run"
SESSION="1"*32
SPEC={"scene_id":"fixture-train-101","split":"train","seed":101,"layout_family":"left_narrow","font_family":"Tahoma",
      "app":"none","state":"unfocused","page":0,"theme":0,"slider_value":47,"toggles":[False,True,False]}
ORACLE={"scene_id":SPEC["scene_id"],"app":SPEC["app"],"state":SPEC["state"],"page":SPEC["page"],
        "layout_family":SPEC["layout_family"],"font_family":SPEC["font_family"],
        "targets":[{"name":"app_notepad","xyxy":[18.0,116.0,192.0,188.0]}],"content_size":[960,600]}
DIGEST=hashlib.sha256(canonical({"spec":SPEC,"oracle":ORACLE})).hexdigest()
WITNESS="d30001"+DIGEST[:6]
ERROR=(PulseRejected,InvalidPassiveRecord)


def header(pulse=0):
    bits=[int(x) for x in f"{int(WITNESS,16):048b}"]
    row=np.repeat(np.asarray([BASE_COLORS[x] for x in bits],np.uint8),20,axis=0)
    a=np.repeat(row[None,:,:],24,axis=0)
    if pulse:
        for bit,(x0,y0,x1,y1) in zip(codeword(pulse),BLOCKS):
            a[y0:y1,x0:x1]=COLORS[bit]
    return a


@pytest.mark.parametrize("pid",range(9))
def test_independent_header_decodes_baseline_and_all_eight_active_ids(pid):
    d=decode_header(header(pid),WITNESS)
    assert d["pulse_id"]==pid and d["immutable_marker_verified"] and d["pulse_mask_outside_crop"]
    assert d["nonpulse_header_pixels_nonexact"]==0 and d["declared_pulse_mask_pixels"]==256


def test_codebook_distance_four_no_error_correction():
    for a in range(1,9):
        for b in range(a+1,9):
            assert sum(x!=y for x,y in zip(codeword(a),codeword(b)))==4
    h=header(1);x0,y0,x1,y1=BLOCKS[3];h[y0:y1,x0:x1]=COLORS[1]
    with pytest.raises(PulseRejected,match="checksum"):
        decode_header(h,WITNESS)


def test_partial_or_nonpulse_pixel_mutation_rejected():
    h=header(2);x0,y0,x1,y1=BLOCKS[0]
    h[y0:y1,x0:x1]=header()[y0:y1,x0:x1]
    with pytest.raises(PulseRejected,match="mixed"):
        decode_header(h,WITNESS)
    h=header(2);h[0,95]=(0,0,0)
    with pytest.raises(PulseRejected,match="nonpulse_header"):
        decode_header(h,WITNESS)
    h=header(2);h[1,2]=(0,0,0)
    with pytest.raises(PulseRejected,match="partial_active"):
        decode_header(h,WITNESS)
    h=header(2);h[8,6]=(0,0,0)
    with pytest.raises(ERROR):
        decode_header(h,WITNESS)


def fixtures(n=1):
    tr={"stage":"future_discard","phase":"X","generation":1,"run_id":RUN,"session_id":SESSION,"helper_sha256":HELPER,
        "sequence":23,"ready_qpc_100ns":10_000_000,"deadline_qpc_100ns":40_000_000,"work_deadline_qpc_100ns":39_500_000,
        "qpc_100ns":10_800_010,"arg0":10_900_000,"arg1":10_800_000,"parent_received_at":1.081}
    stage=[tr]
    rows=[]
    for i in range(n):
        at=1.12+i*.126
        rows.append({"schema_version":1,"run_id":RUN,"session_id":SESSION,"helper_sha256":HELPER,"generation":1,"pulse_id":i+1,
                    "ready_spec":deepcopy(SPEC),"ready_oracle":deepcopy(ORACLE),"scene_digest":DIGEST,
                    "ready_qpc_100ns":tr["ready_qpc_100ns"],"deadline_qpc_100ns":tr["deadline_qpc_100ns"],
                    "work_deadline_qpc_100ns":tr["work_deadline_qpc_100ns"],"trigger_sequence":tr["sequence"],
                    "trigger_qpc_100ns":tr["qpc_100ns"],"rejected_frame_qpc_100ns":tr["arg0"],
                    "rejected_capture_end_qpc_100ns":tr["arg1"],"requested_at":at,"requested_qpc_100ns":math.ceil(at*1e7),
                    "bits":codeword(i+1)})
    entry={"generation":1,"ready_at":1.0,"deadline":4.0,"spec":deepcopy(SPEC),"oracle":deepcopy(ORACLE),
           "scene_digest":DIGEST,"witness_hex":WITNESS,
           "wgc":{"run_id":RUN,"session_id":SESSION,"helper_sha256":HELPER,"qpc_frame_100ns":12_000_000,
                  "qpc_capture_end_100ns":12_100_000}}
    manifest={"run_id":RUN,"helper_sha256":HELPER,"accepted_frames":[entry],"training_admissible":False}
    plan={"scenes":[deepcopy(SPEC)]}
    gui=[{"kind":"ready_published","generation":1,"at":1.0,"detail":""},
         {"kind":"ack_accepted","generation":1,"at":3.0,"detail":""}]
    return rows,stage,manifest,plan,gui,HELPER


def test_valid_requests_bound_first_discard_and_cadence():
    rows,stage,m,p,g,h=fixtures(8)
    requests,stats=verify_requests(rows,stage,m,p,g,h)
    assert len(requests)==8 and stats["native_future_discard_generations"]==[1]
    assert stats["request_count_per_generation"]=={"1":8}
    assert stats["triggered_generations_without_request"]==[]


@pytest.mark.parametrize("mutate,err",[
    (lambda a,b,c,d,e:b.clear(),"missing_first_validated"),
    (lambda a,b,c,d,e:b.insert(0,{**b[0],"sequence":22}),"missing_first_validated"),
    (lambda a,b,c,d,e:a[0].update(session_id="2"*32),"run_session"),
    (lambda a,b,c,d,e:a[0].update(work_deadline_qpc_100ns=39_000_000),"numeric_trigger"),
    (lambda a,b,c,d,e:a[0].update(requested_at=1.085,requested_qpc_100ns=10_850_000),"before_trigger"),
    (lambda a,b,c,d,e:a[0].update(requested_at=1.08,requested_qpc_100ns=10_800_000),"before_trigger"),
    (lambda a,b,c,d,e:a[0].update(requested_at=3.75,requested_qpc_100ns=37_500_000),"after_work_tail"),
    (lambda a,b,c,d,e:a[0].update(requested_qpc_100ns=1),"before_trigger"),
    (lambda a,b,c,d,e:a[0]["ready_spec"].update(seed=999),"not_exact_frozen"),
    (lambda a,b,c,d,e:a[0]["ready_oracle"].update(layout_family="right_narrow"),"oracle_semantics"),
    (lambda a,b,c,d,e:a[0].update(scene_digest="f"*64),"digest_recomputation"),
    (lambda a,b,c,d,e:e[-1].update(at=1.1),"after_terminal_cancel"),
    (lambda a,b,c,d,e:e.append({"kind":"ready_published","generation":2,"at":1.1,"detail":""}),"stale_READY"),
])
def test_invalid_requests_fail_closed(mutate,err):
    a,b,c,d,e,h=fixtures()
    mutate(a,b,c,d,e)
    with pytest.raises(ERROR,match=err):
        verify_requests(a,b,c,d,e,h)


def test_duplicate_id_too_close_and_too_many_requests_rejected():
    a,b,c,d,e,h=fixtures(2)
    a[1].update(pulse_id=1,bits=codeword(1))
    with pytest.raises(PulseRejected,match="duplicate_out_of_order"):
        verify_requests(a,b,c,d,e,h)
    a,b,c,d,e,h=fixtures(2)
    a[1].update(requested_at=1.121,requested_qpc_100ns=math.ceil(1.121*1e7))
    with pytest.raises(PulseRejected,match="cadence"):
        verify_requests(a,b,c,d,e,h)
    a,b,c,d,e,h=fixtures(8)
    a.append({**a[-1],"pulse_id":9})
    with pytest.raises(PulseRejected,match="invalid_pulse_id"):
        verify_requests(a,b,c,d,e,h)
    with pytest.raises(PulseRejected,match="count_cap"):
        verify_requests([{}]*(MAX_RECORDS+1),b,c,d,e,h)


def test_failed_generation_digest_and_requests_verified_without_pixels():
    a,b,c,d,e,h=fixtures()
    c["accepted_frames"]=[];e[-1]["kind"]="abort"
    requests,stats=verify_requests(a,b,c,d,e,h)
    assert len(requests)==1 and "not proof of uncaptured pixels" in stats["failed_generation_READY_digest_scope"]
    requests,stats=verify_requests([],b,c,d,e,h)
    assert not requests and stats["triggered_generations_without_request"]==[1]


def test_no_trigger_and_no_requests_not_positive():
    a,b,c,d,e,h=fixtures(0)
    requests,stats=verify_requests([],[],c,d,e,h)
    assert not requests and stats["native_future_discard_generations"]==[]
    baseline={"pulse_id":0,"requested_qpc_100ns":None,"trigger_sequence":None,
              "frame_qpc_100ns":12_000_000,"post_discard_pulse_correlated":False}
    assert not verify_observation(c["accepted_frames"][0],header(),baseline,requests)["post_discard_pulse_correlated"]


def test_positive_captured_pulse_vs_baseline_after_request():
    a,b,c,d,e,h=fixtures()
    requests,_=verify_requests(a,b,c,d,e,h)
    entry=c["accepted_frames"][0]
    positive={"pulse_id":1,"requested_qpc_100ns":a[0]["requested_qpc_100ns"],"trigger_sequence":23,
              "frame_qpc_100ns":12_000_000,"post_discard_pulse_correlated":True}
    assert verify_observation(entry,header(1),positive,requests)["post_discard_pulse_correlated"]
    baseline={"pulse_id":0,"requested_qpc_100ns":None,"trigger_sequence":None,
              "frame_qpc_100ns":12_000_000,"post_discard_pulse_correlated":False}
    assert not verify_observation(entry,header(0),baseline,requests)["post_discard_pulse_correlated"]
    with pytest.raises(PulseRejected,match="observation_disagrees"):
        verify_observation(entry,header(0),positive,requests)
    with pytest.raises(PulseRejected,match="not_issued"):
        verify_observation(entry,header(2),{**positive,"pulse_id":2},requests)
    entry["wgc"]["qpc_frame_100ns"]=a[0]["requested_qpc_100ns"]-1
    with pytest.raises(PulseRejected,match="not_new_strict"):
        verify_observation(entry,header(1),{**positive,"frame_qpc_100ns":entry["wgc"]["qpc_frame_100ns"]},requests)


def context_fixture(tmp_path):
    pins={}
    for ref in SOURCE_FILES:
        src=tmp_path/ref;src.parent.mkdir(parents=True,exist_ok=True);src.write_bytes(b"frozen\n")
        pins[ref]=hashlib.sha256(src.read_bytes()).hexdigest()
    policy=pulse_policy();plan={"header_pulse_policy":policy,"stage_helper_sha256":HELPER,
            "source_sha256":pins,
            "training_admissible":False,"selected_specs":[SPEC]}
    p=tmp_path/"plan.json";p.write_text(json.dumps(plan),encoding="utf8")
    ph=hashlib.sha256(p.read_bytes()).hexdigest()
    ctx={"source_plan_sha256":ph,"helper_sha256":HELPER,**policy}
    planned={"planned_count":1,"scenes":[SPEC],"stage_instrumentation":{"source_plan_sha256":ph},
             "header_pulse_instrumentation":ctx}
    m={"planned_count":1,"helper_sha256":HELPER,"stage_instrumentation":{"source_plan_sha256":ph},
       "header_pulse_instrumentation":deepcopy(ctx),"training_admissible":False,"diagnostic_failed":False,
       "worker_still_live_at_shutdown":False}
    return m,planned,p,src


def test_pinned_context_and_binary_policy(tmp_path):
    m,p,plan,src=context_fixture(tmp_path)
    assert validate_context(m,p,plan,HELPER,tmp_path)["source_pins_verified"]==22
    with pytest.raises(PulseRejected,match="wrong_reviewed_helper"):
        validate_context(m,p,plan,"a"*64,tmp_path)
    m["header_pulse_instrumentation"]["period_ms"]=100
    with pytest.raises(PulseRejected,match="context_not_pinned"):
        validate_context(m,p,plan,HELPER,tmp_path)
    m["header_pulse_instrumentation"]["period_ms"]=125
    src.write_text("changed")
    with pytest.raises(PulseRejected,match="source_pin_mismatch"):
        validate_context(m,p,plan,HELPER,tmp_path)


def test_empty_trace_allowed_but_hash_durable_and_bounds_required(tmp_path):
    path=tmp_path/"header_pulse_trace.jsonl";path.write_bytes(b"")
    raw,rows=read_pulse_trace(path)
    m={"header_pulse_trace":{"sha256":hashlib.sha256(raw).hexdigest(),"record_count":0,"durable_count":0}}
    verify_summary(m,raw,rows)
    m["header_pulse_trace"]["durable_count"]=1
    with pytest.raises(PulseRejected,match="durable_mismatch"):
        verify_summary(m,raw,rows)
    path.write_bytes(b"{}")
    with pytest.raises(PulseRejected,match="not_terminated"):
        read_pulse_trace(path)
    path.write_bytes(b"x"*8193+b"\n")
    with pytest.raises(PulseRejected,match="line_or_count_cap"):
        read_pulse_trace(path)


def test_same_scene_content_comparison_not_cross_scene_or_inferred(tmp_path):
    from hashlib import sha256
    root=tmp_path/"prior";(root/"frames").mkdir(parents=True)
    rgb=np.ones((600,960,3),np.uint8)
    p=root/"frames/generation-00001.npz"
    meta={"spec":deepcopy(SPEC),"oracle":deepcopy(ORACLE),"scene_digest":DIGEST}
    np.savez_compressed(p,rgb=rgb,witness_rgb=header(),meta=np.asarray(json.dumps(meta)))
    e={"generation":1,**meta,"witness_hex":WITNESS,"frame_ref":"frames/generation-00001.npz",
       "file_sha256":sha256(p.read_bytes()).hexdigest(),"rgb_sha256":sha256(rgb.tobytes()).hexdigest()}
    (root/"manifest.json").write_text(json.dumps({"accepted_frames":[e]}),encoding="utf8")
    assert compare_semantic_rgb(tmp_path,e,rgb,[root])[0]["same_exact_RGB"]
    assert not compare_semantic_rgb(tmp_path,{**e,"spec":{**SPEC,"seed":999}},rgb,[root])
    np.savez_compressed(p,rgb=rgb,witness_rgb=header(),meta=np.asarray(json.dumps({**meta,"spec":{**SPEC,"seed":999}})))
    e["file_sha256"]=sha256(p.read_bytes()).hexdigest()
    (root/"manifest.json").write_text(json.dumps({"accepted_frames":[e]}),encoding="utf8")
    with pytest.raises(PulseRejected,match="true_SceneSpec"):
        compare_semantic_rgb(tmp_path,e,rgb,[root])


def test_actual_pure_producer_PulsePump_requests_match_independent_schema():
    from openskydive.duplex.passive_scene_runner import SceneSpec,SceneOracle,TargetBox,ReadyScene
    from openskydive.duplex.passive_scene_wgc_pulse import FutureDiscardInbox,PulsePump
    a,b,c,d,e,h=fixtures()
    spec=SceneSpec(**{**SPEC,"toggles":tuple(SPEC["toggles"])})
    oracle=SceneOracle(**{**ORACLE,"targets":tuple(TargetBox(x["name"],tuple(x["xyxy"])) for x in ORACLE["targets"]),
                          "content_size":tuple(ORACLE["content_size"])})
    ready=ReadyScene(1,spec,oracle,DIGEST,WITNESS,1.,4.)
    inbox=FutureDiscardInbox();now=[1.12];painted=[];live=[True]
    pump=PulsePump(RUN,HELPER,inbox,lambda:now[0],lambda:ready,lambda:live[0],lambda:None,
                   lambda r,pid:painted.append(pid))
    pump.pump();assert not painted
    inbox.notify(b[0]);pump.pump();assert painted==[1]
    now[0]=1.2;pump.pump();assert painted==[1]
    now[0]=1.246;pump.pump();assert painted==[1,2]
    live[0]=False;now[0]=1.5;pump.pump();assert painted==[1,2]
    rows=json.loads(json.dumps([asdict(x) for x in pump.records]))
    requests,stats=verify_requests(rows,b,c,d,e,h)
    assert len(requests)==2 and stats["request_count_per_generation"]=={"1":2}


def test_request_cannot_be_issued_after_provider_ACK_queue():
    a,b,c,d,e,h=fixtures()
    provider=[{"stage":"ack_queued","generation":1,"at":1.1,"detail":"candidate"}]
    with pytest.raises(PulseRejected,match="after_provider_ACK_queue"):
        verify_requests(a,b,c,d,e,h,provider)


def test_pure_producer_stale_signal_or_cancel_after_guard_no_paint():
    from openskydive.duplex.passive_scene_runner import SceneSpec,SceneOracle,TargetBox,ReadyScene
    from openskydive.duplex.passive_scene_wgc_pulse import FutureDiscardInbox,PulsePump
    a,b,c,d,e,h=fixtures()
    spec=SceneSpec(**{**SPEC,"toggles":tuple(SPEC["toggles"])})
    oracle=SceneOracle(**{**ORACLE,"targets":tuple(TargetBox(x["name"],tuple(x["xyxy"])) for x in ORACLE["targets"]),
                          "content_size":tuple(ORACLE["content_size"])})
    one=ReadyScene(1,spec,oracle,DIGEST,WITNESS,1.,4.)
    two=ReadyScene(2,spec,oracle,DIGEST,WITNESS,1.,4.)
    current=[two];painted=[];live=[True];inbox=FutureDiscardInbox()
    pump=PulsePump(RUN,HELPER,inbox,lambda:1.12,lambda:current[0],lambda:live[0],lambda:None,
                   lambda r,pid:painted.append(pid))
    inbox.notify(b[0]);pump.pump()
    assert not painted and not pump.records
    current[0]=one;inbox=FutureDiscardInbox()
    pump=PulsePump(RUN,HELPER,inbox,lambda:1.12,lambda:current[0],lambda:live[0],lambda:live.__setitem__(0,False),
                   lambda r,pid:painted.append(pid))
    inbox.notify(b[0]);pump.pump()
    assert not painted and not pump.records


def test_stage_failure_or_no_reverified_helper_cannot_be_rescued_by_P2(monkeypatch,tmp_path):
    import duplex_wgc_header_pulse_audit as audit
    for status,helper_verified in [("unknown_due_trace_integrity",True),("verified_numeric_stage_trace",False)]:
        monkeypatch.setattr(audit,"stage_audit",lambda *args:{"trace_status":status,
            "accepted_provenance":{"helper_binary_hash_reverified":helper_verified}})
        result=audit.pulse_audit(tmp_path,HELPER,tmp_path/"helper",tmp_path/"plan")
        assert result["pulse_trace_status"].startswith("unknown")
        assert result["positive_captured_post_discard_correlated_count"]==0 and result["training_eligible_records"]==0
