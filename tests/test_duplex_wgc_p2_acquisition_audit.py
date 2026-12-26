"""Synthetic schema3 acquisition artifacts; no real helper/GUI/GPU/training."""
from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
import json
import math
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools")]
import duplex_wgc_p2_acquisition_audit as audit
from duplex_passive_audit import canonical
from duplex_shard_audit import MINIMUM,assignment_for
from duplex_wgc_stage_trace_audit import OWNER_PREFIX,FRAME_LOOP,REPEAT_FRAME_LOOP,TERMINAL,pairs,TRACE_VARIANT
from duplex_wgc_header_pulse_audit import BASE_COLORS,BLOCKS,COLORS,codeword,pulse_policy
from openskydive.duplex.passive_scene_runner import SceneSpec


def sha(x):return sha256(x).hexdigest()
def js(x):return json.loads(json.dumps(x))
def write(path,obj):path.write_bytes(canonical(obj)+b"\n")
def read(path):return json.loads(path.read_bytes())
def jsonl(path,rows):path.write_bytes(b"".join(canonical(x)+b"\n" for x in rows))


def marker_header(marker,pid=0):
    header=np.empty((24,960,3),np.uint8)
    for i,b in enumerate(f"{int(marker,16):048b}"):header[:,i*20:(i+1)*20]=BASE_COLORS[int(b)]
    if pid:
        for bit,(x0,y0,x1,y1) in zip(codeword(pid),BLOCKS):header[y0:y1,x0:x1]=COLORS[bit]
    return header


def fixture(tmp_path,monkeypatch,*,positive=True):
    # Reviewed binary hash is patched to a *synthetic* byte fixture only for
    # these CPU tests. No Windows executable is opened or run.
    helper=tmp_path/"openskydive_wgc_owned.exe";helper.write_bytes(b"fake-reviewed-helper-not-executable")
    helper_sha=sha(helper.read_bytes());monkeypatch.setattr(audit,"P2_HELPER_SHA256",helper_sha)
    src=tmp_path/"source";pins={}
    for ref in audit.SOURCE_FILES:
        path=src/ref;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(ref.encode())
        pins[ref]=sha(path.read_bytes())
    bundle={"schema":audit.SOURCE_SCHEMA,"source_sha256":pins};source_sha=sha(canonical(bundle))
    registry={"schema":audit.REGISTRY_SCHEMA,"registry_id":"cpu-registry-v2","domain":audit.DOMAIN,
              "capture_backend":audit.BACKEND,"input_backend":audit.INPUT_BACKEND,"purpose":audit.PURPOSE,
              "helper_sha256":helper_sha,"source_bundle_sha256":source_sha,"coverage_policy":dict(MINIMUM),"shards":[]}
    for fold,base,layout,font in (("train",10000,"left_narrow","Tahoma"),("val",20000,"right_narrow","Arial")):
        for j in range(6):
            specs=[js(asdict(SceneSpec(f"{fold}-{base+4*j+i}",fold,base+4*j+i,layout,font,
                                      "none","unfocused",i%2,i%3))) for i in range(4)]
            registry["shards"].append({"shard_id":f"{fold}-{j+1:02d}","run_id":f"fixture-{fold}-{j+1:02d}",
                                        "fold":fold,"scenes":specs})
    # Synthetic reviewed draft pins only for the fixture; actual production
    # tool requires the fixed historical draft and template hashes.
    template={**deepcopy(registry),"schema":"duplex_wgc_whole_run_fold_registry_v1",
              "domain":"native_singlewindow_wgc_passive_v1","helper_sha256":None,"source_bundle_sha256":None}
    draft=src/audit.DRAFT_PATH;draft.parent.mkdir(parents=True,exist_ok=True)
    write(draft,{"registry_template":template,"history":{"seed_ranges":[list(x) for x in audit.HISTORICAL_SEED_RANGES]}})
    monkeypatch.setattr(audit,"DRAFT_RAW_SHA256",sha(draft.read_bytes()))
    monkeypatch.setattr(audit,"DRAFT_TEMPLATE_SHA256",sha(canonical(template)))
    reg_sha=sha(canonical(registry));shard=registry["shards"][0];assign=assignment_for(registry,shard,reg_sha)
    root=tmp_path/audit.NAMESPACE/registry["registry_id"]/shard["shard_id"]
    (root/"frames").mkdir(parents=True);(root/"ack_journal").mkdir()
    source_plan=tmp_path/"capture_plan.json"
    write(source_plan,{"schema":audit.CAPTURE_PLAN_SCHEMA,"selected_specs":shard["scenes"],"stage_helper_sha256":helper_sha,
        "header_pulse_policy":pulse_policy(),"training_admissible":False,"shard_assignment":assign,
        "source_sha256":pins,"max_seconds":14})
    plan_sha=sha(source_plan.read_bytes());run=shard["run_id"];session="1"*32
    ctx={"schema_version":3,"run_id":run,"domain":audit.DOMAIN,"capture_backend":audit.BACKEND,
         "input_backend":audit.INPUT_BACKEND,"helper_sha256":helper_sha,"coordinate_transform":audit.TRANSFORM,
         "pair_provenance":"none_passive_localization","causal_transition_pairs":0,"receipt_pairs":0,
         "capture_generation_proof":"one-slot immutable READY + actual WGC marker/QPC + exact owner/provider session binding",
         "journal_policy":"Durable accepted-ACK files are diagnostic without a verified complete final manifest; incomplete runs are not training data",
         "diagnostic_only":False,"training_admissible":False,"shard_assignment":assign}
    stage_ctx={"variant":TRACE_VARIANT,"source_plan_sha256":plan_sha,"helper_sha256":helper_sha,
               "trace_file":"native_stage_trace.jsonl","trace_manifest":"stage_trace_manifest.json",
               "diagnostic_only":True,"training_admissible":False}
    pulse_ctx={"source_plan_sha256":plan_sha,"helper_sha256":helper_sha,**pulse_policy()}
    planned={**ctx,"planned_count":4,"scenes":shard["scenes"],"stage_instrumentation":stage_ctx,"header_pulse_instrumentation":pulse_ctx}
    owner={"hwnd":100,"pid":200,"tid":300,"creation_filetime":9000,"left":80,"top":56,"width":960,"height":624,"input_tick":400}
    entries=[];gui=[];provider=[];native=[];pulses=[];term=[]
    for g,spec in enumerate(shard["scenes"],1):
        ready=float(g*10);rq=int(ready*1e7);deadline=ready+3.;dq=int(deadline*1e7);work=dq-500_000
        oracle={k:spec[k] for k in ("scene_id","app","state","page","layout_family","font_family")}
        oracle.update(targets=[{"name":"app_notepad","xyxy":[18.,116.,192.,188.]}],content_size=[960,600])
        digest=sha(canonical({"spec":spec,"oracle":oracle}));marker=f"d3{g:04x}"+digest[:6]
        rgb=np.full((600,960,3),g*20,np.uint8);rgb[120:150,30:70]=255-g*10
        pid=1 if positive and g==2 else 0
        events=[("command","E")]+pairs(OWNER_PREFIX)+pairs(FRAME_LOOP)
        if pid:events+=[("future_discard","X")]+pairs(REPEAT_FRAME_LOOP)
        events+=pairs(TERMINAL)
        gr=[]
        for i,(stage,phase) in enumerate(events,1):
            q=rq+100_000+i*20_000
            if stage=="future_discard":
                end=gr[-1]["qpc_100ns"]-1;stamp=end+16_042
            else:stamp=end=0
            gr.append({"schema_version":1,"trace_variant":TRACE_VARIANT,"run_id":run,"session_id":session,
                       "helper_sha256":helper_sha,"generation":g,"sequence":len(native)+i,
                       "qpc_100ns":q,"ready_qpc_100ns":rq,"deadline_qpc_100ns":dq,"work_deadline_qpc_100ns":work,
                       "stage":stage,"phase":phase,"arg0":stamp,"arg1":end,"parent_received_at":(q+100)/1e7})
        native+=gr;term.append({"generation":g,"stage":"emit_frame","sequence":gr[-1]["sequence"]})
        first_wait=next(x for x in gr if (x["stage"],x["phase"])==("frame_wait","B"))
        last_wait=[x for x in gr if (x["stage"],x["phase"])==("frame_wait","E")][-1]
        last_close=[x for x in gr if (x["stage"],x["phase"])==("frame_close","E")][-1]
        begin=first_wait["qpc_100ns"]-1;frame=last_wait["qpc_100ns"]+1000;end=last_close["qpc_100ns"]-1
        hdr=marker_header(marker,pid)
        obs={"pulse_id":pid,"requested_qpc_100ns":None,"trigger_sequence":None,"frame_qpc_100ns":frame,
             "post_discard_pulse_correlated":False}
        if pid:
            tr=next(x for x in gr if x["stage"]=="future_discard");at=(tr["qpc_100ns"]+5000)/1e7;req=math.ceil(at*1e7)
            pulses.append({"schema_version":1,"run_id":run,"session_id":session,"helper_sha256":helper_sha,
                           "generation":g,"pulse_id":pid,"scene_digest":digest,"ready_spec":spec,"ready_oracle":oracle,
                           "ready_qpc_100ns":rq,"deadline_qpc_100ns":dq,"work_deadline_qpc_100ns":work,
                           "trigger_sequence":tr["sequence"],"trigger_qpc_100ns":tr["qpc_100ns"],
                           "rejected_frame_qpc_100ns":tr["arg0"],"rejected_capture_end_qpc_100ns":tr["arg1"],
                           "requested_at":at,"requested_qpc_100ns":req,"bits":codeword(pid)})
            obs.update(requested_qpc_100ns=req,trigger_sequence=tr["sequence"],post_discard_pulse_correlated=True)
        w={"run_id":run,"session_id":session,"helper_sha256":helper_sha,"owner":owner,"ready_generation":g,
           "ready_digest":digest,"ready_published_at":ready,"ready_deadline":deadline,"qpc_frame_100ns":frame,
           "qpc_capture_start_100ns":begin,"qpc_capture_end_100ns":end,"received_at":ready+.13,
           "witness_sha256":sha(hdr.tobytes()),"full_rgb_sha256":sha(hdr.tobytes()+rgb.tobytes())}
        e={"generation":g,"spec":spec,"oracle":oracle,"scene_digest":digest,"witness_hex":marker,
           "frame_ref":f"frames/generation-{g:05d}.npz","rgb_sha256":sha(rgb.tobytes()),
           "capture_start":begin/1e7,"capture_end":end/1e7,"persisted_at":ready+.15,"before_generation":g,
           "after_generation":g,"ready_at":ready,"deadline":deadline,"accepted_at":ready+.16,
           "wgc":w,"shard_assignment":assign,"training_admissible":False}
        metadata={**ctx,**{k:e[k] for k in ("generation","spec","oracle","scene_digest","witness_hex","rgb_sha256",
                  "capture_start","capture_end","ready_at","deadline","wgc")},"header_pulse_observation":obs}
        from duplex_passive_audit import expected_arrays
        fp=root/e["frame_ref"]
        np.savez_compressed(fp,rgb=rgb,witness_rgb=hdr,meta=np.asarray(json.dumps(metadata)),**expected_arrays(oracle))
        e["file_sha256"]=sha(fp.read_bytes());jr=f"ack_journal/generation-{g:05d}.json"
        write(root/jr,{**ctx,"accepted":e});e["ack_journal_ref"]=jr;e["ack_journal_sha256"]=sha((root/jr).read_bytes())
        entries.append(e)
        gui += [{"kind":kind,"generation":g,"at":ready+offset,"detail":""} for kind,offset in (
                 ("render_applied",-.2),("witness_rendered",-.1),("ready_published",.001),("ack_accepted",.161))]
        provider += [{"stage":stage,"generation":g,"at":ready+offset,"detail":"candidate" if stage=="ack_queued" else ""}
                     for stage,offset in (("provider_capture_start",.005),("provider_frame_received",.131),
                     ("candidate_write_start",.135),("candidate_persisted",.15),("ack_queued",.151),
                     ("accepted_journal_durable",.18))]
    gui.append({"kind":"complete","generation":4,"at":40.2,"detail":""})
    provider.append({"stage":"provider_closed","generation":4,"at":40.2,"detail":""})
    jsonl(root/"native_stage_trace.jsonl",native);jsonl(root/"header_pulse_trace.jsonl",pulses)
    jsonl(root/"gui_trace.jsonl",gui);jsonl(root/"provider_trace.jsonl",provider)
    sm={"schema_version":1,"trace_variant":TRACE_VARIANT,"run_id":run,"session_id":session,"helper_sha256":helper_sha,
        "source_plan_sha256":plan_sha,"trace_file":"native_stage_trace.jsonl","trace_sha256":sha((root/"native_stage_trace.jsonl").read_bytes()),
        "record_count":len(native),"durable_count":len(native),"generation_count":4,"drained":True,"complete":True,
        "overflow":False,"error":"","last_confirmed":native[-1],"terminal_generations":term,
        "trace_scope":"diagnostic_only_no_pixels"}
    write(root/"stage_trace_manifest.json",sm)
    final={**ctx,"planned_count":4,"complete":True,"abort_reason":"","training_admissible":False,
           "training_admissibility":"Requires separate independent audit and sufficient qualified coverage",
           "accepted_frames":entries,"accepted_count":4,"ack_journal_count":4,"train_frames":4,"val_frames":0,
           "worker_still_live_at_shutdown":False,"diagnostic_failed":False,"events":gui,
           "stage_instrumentation":stage_ctx,"header_pulse_instrumentation":pulse_ctx,
           "stage_trace":{"manifest_sha256":sha((root/"stage_trace_manifest.json").read_bytes()),
                          "record_count":len(native),"complete":True},
           "header_pulse_trace":{"sha256":sha((root/"header_pulse_trace.jsonl").read_bytes()),
                                 "record_count":len(pulses),"durable_count":len(pulses)}}
    write(root/"planned_manifest.json",planned);write(root/"manifest.json",final)
    return (root,registry,shard,reg_sha,helper_sha,source_sha,helper,bundle,src,source_plan)


@pytest.mark.parametrize("positive",[False,True])
def test_complete_schema3_whole_run_fake_is_candidate_only(tmp_path,monkeypatch,positive):
    args=fixture(tmp_path,monkeypatch,positive=positive)
    out=audit.audit_acquisition(*args)
    assert out["candidate_run_valid"],out
    rows=out["verified_rows"]
    assert len(rows)==4 and {r["fold"] for r in rows}=={"train"}
    assert len({r["rgb_sha256"] for r in rows})==4 and out["unique_RGB_records"]==4
    assert out["telemetry"]["stage_record_count"]==(111 if positive else 100)
    assert out["telemetry"]["positive_post_discard_correlated_count"]==int(positive)
    assert not out["training_admitted"] and out["training_eligible_records"]==0
    assert rows[0]["owner_process"]==[200,9000] and rows[0]["frame_ref"]=="frames/generation-00001.npz"


def change_meta(root,g,change):
    final=read(root/"manifest.json");entry=final["accepted_frames"][g-1];path=root/entry["frame_ref"]
    with np.load(path,allow_pickle=False) as z:arrays={k:z[k].copy() for k in z.files}
    meta=json.loads(str(arrays["meta"].item()));change(meta)
    arrays["meta"]=np.asarray(json.dumps(meta));np.savez_compressed(path,**arrays)
    entry["file_sha256"]=sha(path.read_bytes())
    jp=root/entry["ack_journal_ref"];journal=read(jp)
    journal["accepted"]={k:v for k,v in entry.items() if k not in ("ack_journal_ref","ack_journal_sha256")}
    write(jp,journal);entry["ack_journal_sha256"]=sha(jp.read_bytes());write(root/"manifest.json",final)


@pytest.mark.parametrize("key,value,err",[
    ("schema_version",2,"legacy_diagnostic"),
    ("diagnostic_only",True,"legacy_diagnostic"),
    ("complete",False,"incomplete_or_failed"),
    ("train_frames",3,"single_fold"),
    ("training_admissible",True,"legacy_diagnostic"),
    ("worker_still_live_at_shutdown",True,"unsafe_shutdown"),
])
def test_schema3_final_mutations_fail_closed(tmp_path,monkeypatch,key,value,err):
    args=fixture(tmp_path,monkeypatch);root=args[0];m=read(root/"manifest.json");m[key]=value;write(root/"manifest.json",m)
    out=audit.audit_acquisition(*args)
    assert not out["candidate_run_valid"] and not out["verified_rows"]
    assert any(err in x for x in out["faults"])


def test_assignment_missing_in_any_layer_rejected_even_rehashed(tmp_path,monkeypatch):
    args=fixture(tmp_path,monkeypatch);root=args[0]
    change_meta(root,1,lambda m:m.pop("shard_assignment"))
    out=audit.audit_acquisition(*args)
    assert not out["candidate_run_valid"] and any("shard_assignment" in f for f in out["faults"])
    # Missing pulse observation independently rejected after hashes are repaired.
    change_meta(root,1,lambda m:m.update(shard_assignment=read(root/"manifest.json")["shard_assignment"]))
    change_meta(root,2,lambda m:m.pop("header_pulse_observation"))
    out=audit.audit_acquisition(*args)
    assert not out["candidate_run_valid"] and any("observation" in f for f in out["faults"])


def test_orphan_and_unacknowledged_prefix_not_candidate(tmp_path,monkeypatch):
    args=fixture(tmp_path,monkeypatch);root=args[0]
    (root/"frames"/"unacknowledged.tmp").write_bytes(b"candidate")
    out=audit.audit_acquisition(*args)
    assert not out["candidate_run_valid"] and any("orphan" in f for f in out["faults"])
    (root/"frames"/"unacknowledged.tmp").unlink()
    final=read(root/"manifest.json");final["accepted_frames"].pop();final.update(complete=False,accepted_count=3,ack_journal_count=3)
    write(root/"manifest.json",final)
    out=audit.audit_acquisition(*args)
    assert not out["candidate_run_valid"] and out["verified_rows"]==[]


def test_stage_and_pulse_durable_hashes_required(tmp_path,monkeypatch):
    args=fixture(tmp_path,monkeypatch);root=args[0];m=read(root/"manifest.json")
    m["header_pulse_trace"]["durable_count"]=0;write(root/"manifest.json",m)
    result=audit.audit_acquisition(*args)
    assert not result["candidate_run_valid"] and any("durable_mismatch" in f for f in result["faults"])
    m["header_pulse_trace"]["durable_count"]=1;m["stage_trace"]["record_count"]=100;write(root/"manifest.json",m)
    result=audit.audit_acquisition(*args)
    assert not result["candidate_run_valid"] and any("summary_hash_count" in f for f in result["faults"])


def test_source_registry_external_plan_and_helper_pins_fail_closed(tmp_path,monkeypatch):
    args=fixture(tmp_path,monkeypatch);root,reg,shard,regsha,h,ss,helper,bundle,src,ext=args
    different=deepcopy(reg);different["registry_id"]="renamed"
    out=audit.audit_acquisition(root,different,shard,regsha,h,ss,helper,bundle,src,ext)
    assert not out["candidate_run_valid"] and any("preregistered_hash" in f for f in out["faults"])
    ext.write_bytes(ext.read_bytes()+b"\n")
    out=audit.audit_acquisition(*args)
    assert not out["candidate_run_valid"] and any("external_plan_not_exact" in f for f in out["faults"])
    ext.write_bytes(ext.read_bytes()[:-1])
    key=next(iter(bundle["source_sha256"]));(src/key).write_bytes(b"tamper")
    out=audit.audit_acquisition(*args)
    assert not out["candidate_run_valid"] and any("source_file_pin" in f for f in out["faults"])
    helper.write_bytes(b"tamper")
    out=audit.audit_acquisition(*args)
    assert not out["candidate_run_valid"] and any("helper_binary_hash" in f for f in out["faults"])


def test_old_diagnostic_run_cannot_be_relabelled_by_new_registry_metadata(tmp_path,monkeypatch):
    args=fixture(tmp_path,monkeypatch);root=args[0];p=read(root/"planned_manifest.json")
    p.update(schema_version=2,domain="native_singlewindow_wgc_passive_v1")
    write(root/"planned_manifest.json",p)
    out=audit.audit_acquisition(*args)
    assert not out["candidate_run_valid"] and any("legacy_diagnostic" in f for f in out["faults"])


def repair_npz_and_journal(root,g,mutate):
    final=read(root/"manifest.json");entry=final["accepted_frames"][g-1];path=root/entry["frame_ref"]
    with np.load(path,allow_pickle=False) as z:arrays={k:z[k].copy() for k in z.files}
    meta=json.loads(str(arrays["meta"].item()))
    mutate(entry,arrays,meta)
    arrays["meta"]=np.asarray(json.dumps(meta));np.savez_compressed(path,**arrays)
    entry["file_sha256"]=sha(path.read_bytes())
    jp=root/entry["ack_journal_ref"];journal=read(jp)
    journal["accepted"]={k:v for k,v in entry.items() if k not in ("ack_journal_ref","ack_journal_sha256")}
    write(jp,journal);entry["ack_journal_sha256"]=sha(jp.read_bytes());write(root/"manifest.json",final)


def test_rehashed_duplicate_RGB_within_whole_run_never_candidate(tmp_path,monkeypatch):
    args=fixture(tmp_path,monkeypatch);root=args[0]
    with np.load(root/"frames/generation-00001.npz",allow_pickle=False) as z:first=z["rgb"].copy()
    def mutate(e,a,m):
        a["rgb"]=first
        e["rgb_sha256"]=m["rgb_sha256"]=sha(first.tobytes())
        e["wgc"]["full_rgb_sha256"]=m["wgc"]["full_rgb_sha256"]=sha(a["witness_rgb"].tobytes()+first.tobytes())
    repair_npz_and_journal(root,2,mutate)
    out=audit.audit_acquisition(*args)
    assert not out["candidate_run_valid"] and any("duplicate_or_wrong_single_fold" in f for f in out["faults"])


def test_rehashed_wrong_witness_still_fails_actual_pixels(tmp_path,monkeypatch):
    args=fixture(tmp_path,monkeypatch);root=args[0]
    def mutate(e,a,m):
        a["witness_rgb"][8:16,6:14]=0
        e["wgc"]["witness_sha256"]=m["wgc"]["witness_sha256"]=sha(a["witness_rgb"].tobytes())
        e["wgc"]["full_rgb_sha256"]=m["wgc"]["full_rgb_sha256"]=sha(a["witness_rgb"].tobytes()+a["rgb"].tobytes())
    repair_npz_and_journal(root,1,mutate)
    out=audit.audit_acquisition(*args)
    assert not out["candidate_run_valid"] and any("witness" in f for f in out["faults"])


def test_explicit_no_training_in_each_intermediate(tmp_path,monkeypatch):
    args=fixture(tmp_path,monkeypatch);root=args[0]
    change_meta(root,1,lambda m:m.pop("training_admissible"))
    out=audit.audit_acquisition(*args)
    assert not out["candidate_run_valid"] and any("training_admissible" in f for f in out["faults"])
    change_meta(root,1,lambda m:m.update(training_admissible=False))
    final=read(root/"manifest.json");e=final["accepted_frames"][0];jp=root/e["ack_journal_ref"]
    j=read(jp);j["training_admissible"]=True;write(jp,j);e["ack_journal_sha256"]=sha(jp.read_bytes())
    write(root/"manifest.json",final)
    out=audit.audit_acquisition(*args)
    assert not out["candidate_run_valid"] and any("journal" in f for f in out["faults"])


def test_forged_pulse_metadata_cannot_admit_acquisition(tmp_path,monkeypatch):
    args=fixture(tmp_path,monkeypatch,positive=False);root=args[0]
    def mutate(m):m["header_pulse_observation"].update(pulse_id=1,post_discard_pulse_correlated=True,
                                                     requested_qpc_100ns=1,trigger_sequence=1)
    change_meta(root,1,mutate)
    result=audit.audit_acquisition(*args)
    assert not result["candidate_run_valid"] and any("observation_disagrees" in f for f in result["faults"])


def test_new_acquisition_registry_requires_exact_twelve_whole_four_runs(tmp_path,monkeypatch):
    args=fixture(tmp_path,monkeypatch);root,registry,shard,regsha,h,ss,helper,bundle,src,ext=args
    smaller=deepcopy(registry);smaller["shards"].pop()
    result=audit.audit_acquisition(root,smaller,shard,sha(canonical(smaller)),h,ss,helper,bundle,src,ext)
    assert not result["candidate_run_valid"] and result["verified_rows"]==[]


def test_reviewed_draft_and_exact_template_are_required(tmp_path,monkeypatch):
    args=fixture(tmp_path,monkeypatch);root,reg,shard,regsha,h,ss,helper,bundle,src,ext=args
    altered=deepcopy(reg);altered["shards"][0]["scenes"][0]["seed"]=10099
    result=audit.audit_acquisition(root,altered,altered["shards"][0],sha(canonical(altered)),h,ss,helper,bundle,src,ext)
    assert not result["candidate_run_valid"] and any("reviewed_draft_template" in f for f in result["faults"])
    draft=src/audit.DRAFT_PATH;draft.write_bytes(draft.read_bytes()+b"\n")
    result=audit.audit_acquisition(*args)
    assert not result["candidate_run_valid"] and any("draft_raw_hash" in f for f in result["faults"])


def test_actual_producer_schema_context_and_capture_plan_match_independent(tmp_path,monkeypatch):
    from openskydive.duplex import passive_scene_wgc_shard as producer
    from openskydive.duplex.passive_scene_wgc import context as producer_context
    args=fixture(tmp_path,monkeypatch);root,registry,shard,regsha,h,ss,helper,bundle,src,ext=args
    monkeypatch.setattr(producer,"HELPER_SHA256",h)
    monkeypatch.setattr(producer,"ROOT",src)
    monkeypatch.setattr(producer,"DRAFT_RAW_SHA256",audit.DRAFT_RAW_SHA256)
    monkeypatch.setattr(producer,"DRAFT_TEMPLATE_SHA256",audit.DRAFT_TEMPLATE_SHA256)
    assert producer.validate_registry(registry,regsha,h,ss)==registry["shards"]
    assign=producer.assignment_for(registry,shard,regsha)
    assert assign.json()==read(root/"manifest.json")["shard_assignment"]
    producer.verify_source_bundle(bundle,ss)
    assert set(producer.ACQUISITION_SOURCE_FILES)==audit.SOURCE_FILES
    assert producer.capture_plan_value(shard,assign,bundle)==read(ext)
    assert producer_context(shard["run_id"],h,assign)==audit.acquisition_context(read(root/"planned_manifest.json"),
              read(root/"manifest.json"),assign.json(),h)


def test_rehashed_duplicate_JSON_trace_keys_are_not_acquisition_evidence(tmp_path,monkeypatch):
    args=fixture(tmp_path,monkeypatch);root=args[0]
    p=root/"header_pulse_trace.jsonl";raw=p.read_bytes()
    assert b'"pulse_id":1' in raw
    raw=raw.replace(b'"pulse_id":1',b'"pulse_id":1,"pulse_id":1',1);p.write_bytes(raw)
    m=read(root/"manifest.json");m["header_pulse_trace"]["sha256"]=sha(raw);write(root/"manifest.json",m)
    out=audit.audit_acquisition(*args)
    assert not out["candidate_run_valid"] and any("duplicate_JSON_key" in f for f in out["faults"])
