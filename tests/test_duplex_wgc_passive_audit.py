"""Pure fake WGC artifacts. Never start a device, helper, HWND, or Tk."""
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
import json
import sys
import threading

import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools")]
from duplex_passive_audit import canonical,digest
from duplex_wgc_passive_audit import audit,audit_path,InvalidWgcRecord
from openskydive.duplex import TARGET_INDEX
from openskydive.duplex.passive_scene_runner import (
    TargetBox,SceneOracle,SceneSpec,ReadyScene,AcceptedScene,SceneEvent,CollectionResult,
    manifest_scenes,oracle_arrays,
)
from openskydive.duplex.passive_scene_wgc import (
    context,prepare_output,WgcWriterSession,AckJournal,write_result,
)
from openskydive.duplex.wgc_owned_provider import WgcOwnedFrame,WindowAttestation

RUN="mock_cpu_wgc_fixture"
HELPER_SHA="a"*64
SESSION="1"*32
OWNER=WindowAttestation(101,102,103,10000,80,56,960,624,500)
CTX=context(RUN,HELPER_SHA)


def js(o):return json.loads(json.dumps(o))


def header(marker):
    arr=np.empty((24,960,3),np.uint8)
    for i,bit in enumerate(f"{int(marker,16):048b}"):
        arr[:,i*20:(i+1)*20]=(24,232,208) if bit=="1" else (224,32,176)
    return arr


def scene(spec,g):
    boxes=[TargetBox("app_calc",(10.,20.,100.,60.)),TargetBox("slider_knob",(400.,300.,420.,330.))]
    o=SceneOracle(spec.scene_id,spec.app,spec.state,spec.page,spec.layout_family,spec.font_family,
                  tuple(sorted(boxes,key=lambda b: TARGET_INDEX[b.name])))
    sha=digest(canonical({"spec":js(asdict(spec)),"oracle":js(asdict(o))}))
    t=10.*g
    return ReadyScene(g,spec,o,sha,"d3"+f"{g:04x}"+sha[:6],t,t+2)


def evs_for(ready,accepted):
    t=ready.published_at
    return [SceneEvent(k,ready.generation,at) for k,at in
            (("render_applied",t-.2),("witness_rendered",t-.1),("ready_published",t+.001),
             ("ack_accepted",accepted+.001))]


def proof_for(ready,rgb,hdr):
    ticks=int(ready.published_at*10_000_000)
    return {"run_id":RUN,"session_id":SESSION,"helper_sha256":HELPER_SHA,
            "owner":asdict(OWNER),"ready_generation":ready.generation,
            "ready_digest":ready.scene_digest,"ready_published_at":ready.published_at,
            "ready_deadline":ready.deadline,"qpc_frame_100ns":ticks+200_000,
            "qpc_capture_start_100ns":ticks+100_000,"qpc_capture_end_100ns":ticks+300_000,
            "received_at":ready.published_at+.04,"witness_sha256":digest(hdr.tobytes()),
            "full_rgb_sha256":digest(hdr.tobytes()+rgb.tobytes())}


def journal_write(root,entry):
    g=entry["generation"]
    ref=f"ack_journal/generation-{g:05d}.json"
    record={k:v for k,v in entry.items() if k not in ("ack_journal_ref","ack_journal_sha256")}
    path=root/ref
    path.write_text(json.dumps({**CTX,"accepted":record},indent=2),encoding="utf-8")
    entry["ack_journal_ref"]=ref
    entry["ack_journal_sha256"]=digest(path.read_bytes())


def make_record(root,ready):
    rgb=np.full((600,960,3),ready.generation*20,np.uint8)
    hdr=header(ready.witness_hex)
    w=proof_for(ready,rgb,hdr)
    spec,oracle=js(asdict(ready.spec)),js(asdict(ready.oracle))
    g,t=ready.generation,ready.published_at
    ref=f"frames/generation-{g:05d}.npz"
    e={"generation":g,"spec":spec,"oracle":oracle,"scene_digest":ready.scene_digest,
       "witness_hex":ready.witness_hex,"frame_ref":ref,"rgb_sha256":digest(rgb.tobytes()),
       "capture_start":w["qpc_capture_start_100ns"]/10_000_000,
       "capture_end":w["qpc_capture_end_100ns"]/10_000_000,
       "persisted_at":t+.05,"before_generation":g,"after_generation":g,"ready_at":t,
       "deadline":ready.deadline,"accepted_at":t+.06,"wgc":w}
    meta={**CTX,**{k:e[k] for k in ("generation","spec","oracle","scene_digest","witness_hex","rgb_sha256",
                                    "capture_start","capture_end","ready_at","deadline","wgc")}}
    path=root/ref
    np.savez_compressed(path,rgb=rgb,witness_rgb=hdr,meta=np.asarray(json.dumps(meta)),
                        **oracle_arrays(ready.oracle))
    e["file_sha256"]=digest(path.read_bytes())
    journal_write(root,e)
    return e


def dataset(tmp_path):
    specs=manifest_scenes(2,2)
    (tmp_path/"frames").mkdir()
    (tmp_path/"ack_journal").mkdir()
    readies=[scene(s,g+1) for g,s in enumerate(specs)]
    entries=[make_record(tmp_path,r) for r in readies]
    evs=[asdict(e) for ready,row in zip(readies,entries) for e in evs_for(ready,row["accepted_at"])]
    evs.append(asdict(SceneEvent("complete",4,entries[-1]["accepted_at"]+.1)))
    plan={**CTX,"planned_count":len(specs),"scenes":[js(asdict(s)) for s in specs]}
    m={**CTX,"planned_count":len(specs),"complete":True,"abort_reason":"",
       "training_admissible":False,
       "training_admissibility":"Requires separate independent audit and sufficient qualified coverage",
       "accepted_frames":entries,"accepted_count":len(entries),"ack_journal_count":len(entries),
       "train_frames":2,"val_frames":2,"worker_still_live_at_shutdown":False,"diagnostic_failed":False,
       "events":evs}
    return m,plan


def rewrite_record(root,e,mutate_entry=lambda e:None,mutate_arrays=lambda x:None):
    # Rehash the file and journal after tampering; shouldn't defeat visual,
    # temporal, owner or schema evidence checks.
    mutate_entry(e)
    path=root/e["frame_ref"]
    with np.load(path,allow_pickle=False) as f: arr={k:f[k].copy() for k in f.files}
    mutate_arrays(arr)
    meta=json.loads(arr["meta"].item())
    for k in ("generation","spec","oracle","scene_digest","witness_hex","rgb_sha256",
              "ready_at","deadline","capture_start","capture_end","wgc"):
        meta[k]=e[k]
    arr["meta"]=np.asarray(json.dumps(meta))
    np.savez_compressed(path,**arr)
    e["file_sha256"]=digest(path.read_bytes())
    journal_write(root,e)


def test_mock_complete_wgc_provenance_not_training_admission(tmp_path):
    m,p=dataset(tmp_path)
    r=audit(tmp_path,m,p,HELPER_SHA)
    assert r["verified_acknowledged_records"]==r["unique_rgb_records"]==4 and not r["faults"]
    assert r["complete_provenance_for_localization"] and not r["training_admitted_by_auditor"]
    assert r["visual_training_eligible_records"]==0 and not r["meets_minimum_candidate_training_coverage"]
    assert not any(r["group_overlap"].values()) and not r["run_disjoint_holdout"]


def test_expected_hash_not_from_manifest(tmp_path):
    m,p=dataset(tmp_path)
    with pytest.raises(InvalidWgcRecord,match="unreviewed_helper"):
        audit(tmp_path,m,p,"b"*64)


@pytest.mark.parametrize("change,err",[
    (lambda e:e["wgc"].update(helper_sha256="b"*64),"provider_run_session_helper_mismatch"),
    (lambda e:e["wgc"].update(run_id="foreign_run"),"provider_run_session_helper_mismatch"),
    (lambda e:e["wgc"].update(ready_generation=2),"provider_ready_digest_generation_mismatch"),
    (lambda e:e["wgc"].update(qpc_frame_100ns=1),"stale_or_out_of_bounds_wgc_qpc"),
    (lambda e:e["wgc"].update(received_at=e["capture_end"]-.0001),"stale_or_out_of_bounds_wgc_qpc"),
    (lambda e:e["wgc"].update(qpc_capture_start_100ns=e["wgc"]["qpc_capture_start_100ns"]+20),"capture_timestamps_not_bound_to_qpc"),
    (lambda e:e["wgc"].update(full_rgb_sha256="f"*64),"wgc_full_raster_hash_mismatch"),
    (lambda e:e["wgc"]["owner"].update(top=80),"invalid_owner_extent_or_identity"),
])
def test_rehash_does_not_hide_provider_proof_faults(tmp_path,change,err):
    m,p=dataset(tmp_path)
    rewrite_record(tmp_path,m["accepted_frames"][0],change)
    r=audit(tmp_path,m,p,HELPER_SHA)
    assert r["faults"][err]==1 and not r["complete_provenance_for_localization"]


@pytest.mark.parametrize("change",[
    lambda e:e["wgc"].update(session_id="2"*32),
    lambda e:e["wgc"]["owner"].update(hwnd=999),
    lambda e:e["wgc"]["owner"].update(creation_filetime=99999),
    lambda e:e["wgc"]["owner"].update(input_tick=501),
])
def test_immutable_session_and_exact_window_owner(tmp_path,change):
    m,p=dataset(tmp_path)
    rewrite_record(tmp_path,m["accepted_frames"][1],change)
    r=audit(tmp_path,m,p,HELPER_SHA)
    assert r["faults"]["wgc_session_or_exact_owner_changed"]==1


def test_witness_pixels_even_when_hashes_recomputed(tmp_path):
    m,p=dataset(tmp_path)
    e=m["accepted_frames"][0]
    hdr=header(m["accepted_frames"][1]["witness_hex"])
    rgb=np.full((600,960,3),20,np.uint8)
    rewrite_record(tmp_path,e,lambda e:e["wgc"].update(
        witness_sha256=digest(hdr.tobytes()),full_rgb_sha256=digest(hdr.tobytes()+rgb.tobytes())),
        lambda arr:arr.update(witness_rgb=hdr))
    r=audit(tmp_path,m,p,HELPER_SHA)
    assert r["faults"]["actual_wgc_visual_witness_mismatch"]==1


def test_missing_journal_and_unacknowledged_artifacts(tmp_path):
    m,p=dataset(tmp_path)
    (tmp_path/m["accepted_frames"][0]["ack_journal_ref"]).unlink()
    (tmp_path/"ack_journal"/"generation-00005.json").write_text("{}",encoding="utf8")
    r=audit(tmp_path,m,p,HELPER_SHA)
    assert r["faults"]["missing_or_external_ack_journal"]==1
    assert r["orphan_journals"]==1 and not r["complete_provenance_for_localization"]


def test_journal_hash_and_exact_accepted_receipt_must_agree(tmp_path):
    m,p=dataset(tmp_path)
    e=m["accepted_frames"][0]
    jp=tmp_path/e["ack_journal_ref"]
    raw=json.loads(jp.read_text(encoding="utf8"))
    raw["accepted"]["ready_at"]+=.01
    jp.write_text(json.dumps(raw),encoding="utf8")
    r=audit(tmp_path,m,p,HELPER_SHA)
    assert r["faults"]["ack_journal_hash_mismatch"]==1
    e["ack_journal_sha256"]=digest(jp.read_bytes())
    r=audit(tmp_path,m,p,HELPER_SHA)
    assert r["faults"]["ack_journal_record_or_context_mismatch"]==1


def test_duplicate_and_reordered_generation(tmp_path):
    m,p=dataset(tmp_path)
    m["accepted_frames"][1],m["accepted_frames"][2]=m["accepted_frames"][2],m["accepted_frames"][1]
    r=audit(tmp_path,m,p,HELPER_SHA)
    assert r["faults"]["duplicate_reordered_or_nonprefix_generation"]==2
    m["accepted_frames"][2]=deepcopy(m["accepted_frames"][1])
    r=audit(tmp_path,m,p,HELPER_SHA)
    assert r["faults"]["duplicate_reordered_or_nonprefix_generation"] or not r["complete_provenance_for_localization"]


def test_missing_final_manifest_journal_diagnostic_only(tmp_path):
    m,p=dataset(tmp_path)
    r=audit_path(tmp_path,HELPER_SHA)
    assert r["status"]=="missing_final_manifest" and r["diagnostic_journal_files"]==4
    assert r["visual_training_eligible_records"]==0


def test_incomplete_final_never_admits(tmp_path):
    m,p=dataset(tmp_path)
    m["complete"]=False
    m["abort_reason"]="mock crash; final explicitly incomplete"
    r=audit(tmp_path,m,p,HELPER_SHA)
    assert r["verified_acknowledged_records"]==4
    assert r["provenance_verified_localization_records"]==0 and r["visual_training_eligible_records"]==0


def test_printwindow_schema_not_relabelled_and_false_training_rejected(tmp_path):
    m,p=dataset(tmp_path)
    m["training_admissible"]=True
    r=audit(tmp_path,m,p,HELPER_SHA)
    assert r["faults"]["premature_writer_training_admission"]==1
    m["capture_backend"]="owned_hwnd_printwindow"
    with pytest.raises(InvalidWgcRecord,match="schema_domain_backend"):
        audit(tmp_path,m,p,HELPER_SHA)


def test_helper_binary_optional_hash_verification_never_executes(tmp_path):
    helper=tmp_path/"openskydive_wgc_owned.exe"
    helper.write_bytes(b"synthetic fake binary, not executable")
    with pytest.raises(InvalidWgcRecord,match="helper_binary_hash_mismatch"):
        audit_path(tmp_path,HELPER_SHA,helper)


def test_actual_writer_schema_integration_fake_provider_only(tmp_path):
    root=tmp_path/"mock_capture"
    specs=manifest_scenes(2,2)
    prepare_output(root,RUN,HELPER_SHA,specs)
    class Clock:
        t=0.
        def __call__(self):return self.t
    clock=Clock()
    class MockProvider:
        def arm(self):pass
        def close(self):pass
        def capture_ready(self,ready):
            rgb=np.full((600,960,3),ready.generation*20,np.uint8)
            hdr=header(ready.witness_hex)
            q=proof_for(ready,rgb,hdr)
            clock.t=q["received_at"]
            return WgcOwnedFrame(
                rgb,hdr,digest(rgb.tobytes()),q["witness_sha256"],q["full_rgb_sha256"],
                ready.witness_hex,q["qpc_frame_100ns"],q["qpc_capture_start_100ns"],q["qpc_capture_end_100ns"],
                q["received_at"],RUN,SESSION,HELPER_SHA,OWNER,ready.generation,ready.scene_digest,
                ready.published_at,ready.deadline)
    session=WgcWriterSession(MockProvider(),root,RUN,HELPER_SHA,lambda:None,threading.Event(),
                             lambda *args:None,clock)
    session.arm()
    accepted,events=[],[]
    for i,s in enumerate(specs,1):
        ready=scene(s,i)
        clock.t=ready.published_at+.005
        ack=session.persist(ready)
        t=ready.published_at+.06
        accepted.append(AcceptedScene(ready,ack,t))
        events.extend(evs_for(ready,t))
    session.close()
    events.append(SceneEvent("complete",4,accepted[-1].accepted_at+.1))
    j=AckJournal(root,RUN,HELPER_SHA)
    write_result(root,RUN,HELPER_SHA,specs,CollectionResult(True,"",tuple(accepted),tuple(events)),j)
    r=audit_path(root,HELPER_SHA)
    assert r["complete_provenance_for_localization"] and r["verified_acknowledged_records"]==4
    assert not r["faults"] and not r["training_admitted_by_auditor"]

def test_witness_leak_in_model_crop_fails_even_with_rehashed_pixels(tmp_path):
    m,p=dataset(tmp_path)
    e=m["accepted_frames"][0]
    hdr=header(e["witness_hex"])
    rgb=np.full((600,960,3),20,np.uint8)
    rgb[:24]=hdr
    def change(e):
        e["rgb_sha256"]=digest(rgb.tobytes())
        e["wgc"]["full_rgb_sha256"]=digest(hdr.tobytes()+rgb.tobytes())
    rewrite_record(tmp_path,e,change,lambda arr:arr.update(rgb=rgb))
    r=audit(tmp_path,m,p,HELPER_SHA)
    assert r["faults"]["visual_witness_present_inside_model_crop"]==1


def test_direct_cli_from_outside_repo_without_pythonpath(tmp_path):
    import os
    import subprocess
    env=dict(os.environ)
    env["PYTHONPATH"]=""
    result=subprocess.run([sys.executable,"-B",str(ROOT/"tools"/"duplex_wgc_passive_audit.py"),
                           "--dataset",str(tmp_path),"--expected-helper-sha256",HELPER_SHA],
                          cwd=tmp_path,env=env,capture_output=True,text=True,timeout=10)
    assert result.returncode==1
    out=json.loads(result.stdout)
    assert out["status"]=="missing_final_manifest" and out["visual_training_eligible_records"]==0