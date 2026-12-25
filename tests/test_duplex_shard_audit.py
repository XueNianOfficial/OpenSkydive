"""Pure synthetic artifact tests. No native window, capture, helper launch, GPU, or training."""
from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools")]
from duplex_passive_audit import canonical,digest
from duplex_wgc_passive_audit import audit as audit_wgc
from duplex_shard_audit import (
    DOMAIN,BACKEND,INPUT_BACKEND,SCHEMA,PURPOSE,MINIMUM,InvalidShard,
    assignment_for,audit_shards,registry_digest,validate_registry,
)
from openskydive.duplex import APP_CODES,APP_TO_TARGET,FOREGROUND_APPS,STATES,TARGET_INDEX
from openskydive.duplex.passive_scene_runner import SceneSpec,SceneOracle,TargetBox,oracle_arrays
from openskydive.duplex.passive_scene_wgc import context

SOURCE_SHA="b"*64


def js(o):
    return json.loads(json.dumps(o))


def write(p,o):
    p.write_text(json.dumps(o,ensure_ascii=False),encoding="utf8")


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def registry_fixture(tmp_path, per_fold_runs=1, run_size=4):
    helper=tmp_path/"openskydive_wgc_owned.exe"
    helper.write_bytes(b"synthetic hash fixture only; never executes")
    helper_sha=digest(helper.read_bytes())
    reg={"schema":SCHEMA,"registry_id":"cpu-preregistered","domain":DOMAIN,
         "capture_backend":BACKEND,"input_backend":INPUT_BACKEND,"purpose":PURPOSE,
         "helper_sha256":helper_sha,"source_bundle_sha256":SOURCE_SHA,
         "coverage_policy":dict(MINIMUM),"shards":[]}
    for split in ("train","val"):
        base=10000 if split=="train" else 20000
        for k in range(per_fold_runs):
            specs=[]
            for j in range(run_size):
                i=k*run_size+j
                spec=SceneSpec(f"{split}-{base+i}",split,base+i,
                    ("left" if split=="train" else "right")+("_wide" if i%2 else "_narrow"),
                    ("Segoe UI","Tahoma")[i%2] if split=="train" else ("Arial","Calibri")[i%2],
                    FOREGROUND_APPS[i%len(FOREGROUND_APPS)],STATES[i%len(STATES)],i%2,i%3)
                specs.append(js(asdict(spec)))
            reg["shards"].append({"shard_id":f"{split}-{k+1:02d}",
                "run_id":f"cpu-{split}-{k+1:02d}","fold":split,"scenes":specs})
    root=tmp_path/"shards";root.mkdir()
    return root,reg,helper


def rgb_seed(seed):
    rgb=np.empty((600,960,3),np.uint8)
    rgb[:]=((seed%241)+1,(seed//241)%255,(seed//(241*255))%255)
    # Explicit unique content bytes, never real captured data.
    rgb[100,100]=((seed>>16)&255,(seed>>8)&255,seed&255)
    return rgb


def header(marker):
    arr=np.empty((24,960,3),np.uint8)
    for i,bit in enumerate(f"{int(marker,16):048b}"):
        arr[:,i*20:(i+1)*20]=(24,232,208) if bit=="1" else (224,32,176)
    return arr


def oracle_for(s):
    names=[APP_TO_TARGET[a] for a in APP_CODES[4*s.page:4*s.page+4]]+["page_flip"]
    if s.state=="modal":
        names+=["modal_dismiss"]
    elif s.app in ("calc","settings"):
        names+=["slider_start","slider_end","slider_knob"]
    boxes=tuple(TargetBox(name,(10.+i*30,50.,30.+i*30,75.)) for i,name in
                enumerate(sorted(names,key=TARGET_INDEX.__getitem__)))
    return SceneOracle(s.scene_id,s.app,s.state,s.page,s.layout_family,s.font_family,boxes)


def make_shard(root,reg,shard,identity,*,duplicate_seed=None):
    path=root/shard["shard_id"];path.mkdir();(path/"frames").mkdir();(path/"ack_journal").mkdir()
    a=assignment_for(reg,shard,registry_digest(reg))
    ctx={**context(shard["run_id"],reg["helper_sha256"]),"shard_assignment":a}
    entries=[];events=[]
    for g,raw in enumerate(shard["scenes"],1):
        s=SceneSpec(**{**raw,"toggles":tuple(raw["toggles"])})
        o=oracle_for(s);oracle=js(asdict(o))
        scene_sha=digest(canonical({"spec":raw,"oracle":oracle}))
        marker="d3"+f"{g:04x}"+scene_sha[:6]
        rgb=rgb_seed(duplicate_seed if g==1 and duplicate_seed is not None else s.seed)
        hdr=header(marker)
        t=10.*g
        ticks=int(t*10_000_000)
        w={"run_id":shard["run_id"],"session_id":f"{identity:032x}",
           "helper_sha256":reg["helper_sha256"],
           "owner":{"hwnd":1000+identity,"pid":2000+identity,"tid":3000+identity,
                    "creation_filetime":10000+identity,"left":80,"top":56,
                    "width":960,"height":624,"input_tick":500},
           "ready_generation":g,"ready_digest":scene_sha,"ready_published_at":t,
           "ready_deadline":t+2,"qpc_frame_100ns":ticks+200_000,
           "qpc_capture_start_100ns":ticks+100_000,"qpc_capture_end_100ns":ticks+300_000,
           "received_at":t+.04,"witness_sha256":digest(hdr.tobytes()),
           "full_rgb_sha256":digest(hdr.tobytes()+rgb.tobytes())}
        e={"generation":g,"spec":raw,"oracle":oracle,"scene_digest":scene_sha,
           "witness_hex":marker,"frame_ref":f"frames/generation-{g:05d}.npz",
           "rgb_sha256":digest(rgb.tobytes()),"capture_start":w["qpc_capture_start_100ns"]/10_000_000,
           "capture_end":w["qpc_capture_end_100ns"]/10_000_000,"persisted_at":t+.05,
           "before_generation":g,"after_generation":g,"ready_at":t,"deadline":t+2,
           "accepted_at":t+.06,"wgc":w,"shard_assignment":a}
        meta={**ctx,**{k:e[k] for k in ("generation","spec","oracle","scene_digest","witness_hex",
                    "rgb_sha256","capture_start","capture_end","ready_at","deadline","wgc")}}
        fp=path/e["frame_ref"]
        np.savez_compressed(fp,rgb=rgb,witness_rgb=hdr,meta=np.asarray(json.dumps(meta)),**oracle_arrays(o))
        e["file_sha256"]=digest(fp.read_bytes())
        journal_ref=f"ack_journal/generation-{g:05d}.json"
        jp=path/journal_ref
        write(jp,{**ctx,"accepted":dict(e)})
        e["ack_journal_ref"]=journal_ref;e["ack_journal_sha256"]=digest(jp.read_bytes())
        entries.append(e)
        events += [dict(kind=k,generation=g,at=at,detail="") for k,at in
                   (("render_applied",t-.2),("witness_rendered",t-.1),
                    ("ready_published",t+.001),("ack_accepted",t+.061))]
    n=len(entries);events.append(dict(kind="complete",generation=n,at=10.*n+.2,detail=""))
    plan={**ctx,"planned_count":n,"scenes":shard["scenes"]}
    final={**ctx,"planned_count":n,"complete":True,"abort_reason":"","accepted_frames":entries,
           "accepted_count":n,"ack_journal_count":n,"training_admissible":False,
           "training_admissibility":"Requires separate independent audit and sufficient qualified coverage",
           "train_frames":n if shard["fold"]=="train" else 0,
           "val_frames":n if shard["fold"]=="val" else 0,
           "worker_still_live_at_shutdown":False,"diagnostic_failed":False,"events":events}
    write(path/"planned_manifest.json",plan);write(path/"manifest.json",final)
    return path


def materialize(root,reg,**options):
    for i,s in enumerate(reg["shards"],1):
        make_shard(root,reg,s,i,**options.get(s["shard_id"],{}))


def run(root,reg,helper,**kw):
    args=dict(expected_registry_sha256=registry_digest(reg),
              expected_helper_sha256=reg["helper_sha256"],
              expected_source_bundle_sha256=SOURCE_SHA,helper_binary=helper)
    return audit_shards(root,reg,**(args|kw))


def test_homogeneous_runs_reuse_record_integrity_not_legacy_mixed_fold_flag(tmp_path):
    root,reg,helper=registry_fixture(tmp_path)
    materialize(root,reg)
    shard=root/reg["shards"][0]["shard_id"]
    r=audit_wgc(shard,read(shard/"manifest.json"),read(shard/"planned_manifest.json"),reg["helper_sha256"])
    assert r["verified_acknowledged_records"]==4 and not r["faults"]
    assert not r["complete_provenance_for_localization"]  # legacy per-run both-fold criterion
    whole=run(root,reg,helper)
    assert whole["all_preregistered_runs_integrity_pass"]
    assert whole["verified_complete_runs"]==2 and whole["verified_records_before_global_gate"]==8
    assert whole["run_disjoint_folds_within_same_renderer_source"]
    assert not whole["candidate_coverage_met"] and whole["candidate_index"]==[]


def test_synthetic_12_complete_short_runs_meet_candidate_data_floor_not_training(tmp_path):
    root,reg,helper=registry_fixture(tmp_path,per_fold_runs=6)
    materialize(root,reg)
    whole=run(root,reg,helper)
    assert whole["all_preregistered_runs_integrity_pass"],whole["faults"]
    assert whole["candidate_coverage_met"],whole["coverage"]
    assert whole["verified_complete_runs"]==12 and whole["candidate_index_records"]==48
    assert all(whole["coverage"][f]["unique_records"]==24 for f in ("train","val"))
    assert all(whole["coverage"][f]["runs"]==6 for f in ("train","val"))
    assert len({e["rgb_sha256"] for e in whole["candidate_index"]})==48
    assert not whole["training_admitted"] and whole["visual_training_eligible_records"]==0
    assert whole["causal_action_pairs"]==whole["causal_receipt_pairs"]==0


@pytest.mark.parametrize("fault",["incomplete","diagnostic","missing_assignment","missing_final"])
def test_a_bad_run_excludes_whole_registry_from_candidate_index(tmp_path,fault):
    root,reg,helper=registry_fixture(tmp_path)
    materialize(root,reg)
    shard=root/reg["shards"][1]["shard_id"]
    p=shard/"manifest.json";m=read(p)
    if fault=="incomplete":m.update(complete=False,abort_reason="fixture deadline")
    elif fault=="diagnostic":m["diagnostic"]={"status":"frozen_replay_only"}
    elif fault=="missing_assignment":m.pop("shard_assignment")
    else:p.unlink()
    if fault!="missing_final":write(p,m)
    whole=run(root,reg,helper)
    assert not whole["all_preregistered_runs_integrity_pass"]
    assert whole["verified_complete_runs"]==1 and whole["candidate_index"]==[]
    assert whole["runs"][1]["records"]==0


def test_cross_fold_identical_rgb_rejects_indivisible_later_run(tmp_path):
    root,reg,helper=registry_fixture(tmp_path)
    one,two=reg["shards"]
    make_shard(root,reg,one,1)
    make_shard(root,reg,two,2,duplicate_seed=one["scenes"][0]["seed"])
    r=run(root,reg,helper)
    assert r["faults"]=={"identical_rgb_across_whole_runs":1}
    assert not r["run_disjoint_folds_within_same_renderer_source"] and not r["candidate_index"]


def test_run_disjoint_holdout_requires_distinct_provider_session_and_owner(tmp_path):
    root,reg,helper=registry_fixture(tmp_path)
    for s in reg["shards"]:make_shard(root,reg,s,1)
    r=run(root,reg,helper)
    assert r["faults"]=={"provider_session_or_owner_process_reused_across_runs":1}
    assert not r["candidate_index"]


def test_assignment_must_be_bound_in_npz_and_journal_not_just_final_metadata(tmp_path):
    root,reg,helper=registry_fixture(tmp_path)
    materialize(root,reg)
    p=root/reg["shards"][1]["shard_id"];mf=p/"manifest.json";m=read(mf);e=m["accepted_frames"][0]
    fp=p/e["frame_ref"]
    with np.load(fp,allow_pickle=False) as f:arr={k:f[k].copy() for k in f.files}
    meta=json.loads(arr["meta"].item());meta.pop("shard_assignment")
    arr["meta"]=np.asarray(json.dumps(meta))
    np.savez_compressed(fp,**arr);e["file_sha256"]=digest(fp.read_bytes())
    jp=p/e["ack_journal_ref"];j=read(jp)
    j["accepted"]={k:v for k,v in e.items() if k not in ("ack_journal_ref","ack_journal_sha256")}
    write(jp,j);e["ack_journal_sha256"]=digest(jp.read_bytes());write(mf,m)
    # Old record verifier is intentionally unaware of new assignment key.
    old=audit_wgc(p,m,read(p/"planned_manifest.json"),reg["helper_sha256"])
    assert not old["faults"]
    r=run(root,reg,helper)
    assert r["faults"]=={"assignment_not_bound_to_npz_and_ack_journal":1}
    assert not r["candidate_index"]


@pytest.mark.parametrize("change,reason",[
    (lambda r:r["shards"][1]["scenes"][0].update(split="train"),"mixed_or_reassigned_fold"),
    (lambda r:r["shards"][1]["scenes"][0].update(seed=r["shards"][0]["scenes"][0]["seed"]),"duplicate_scene_or_seed"),
    (lambda r:r["shards"][1]["scenes"][0].update(layout_family=r["shards"][0]["scenes"][0]["layout_family"]),"fold_overlap_layout"),
    (lambda r:r["shards"][1]["scenes"][0].update(font_family="segoe ui"),"fold_overlap_font"),
    (lambda r:r["coverage_policy"].update(min_unique_frames_per_fold=4),"coverage_policy_below"),
])
def test_invalid_preregistration_rejected_before_any_dataset_reads(tmp_path,change,reason):
    root,reg,helper=registry_fixture(tmp_path)
    change(reg)
    with pytest.raises(InvalidShard,match=reason):
        validate_registry(reg,registry_digest(reg),reg["helper_sha256"],SOURCE_SHA)


def test_external_registry_helper_source_pins_and_actual_helper_bytes_required(tmp_path):
    root,reg,helper=registry_fixture(tmp_path)
    with pytest.raises(InvalidShard,match="preregistered_hash"):
        run(root,reg,helper,expected_registry_sha256="a"*64)
    with pytest.raises(InvalidShard,match="helper_or_source_pin"):
        run(root,reg,helper,expected_source_bundle_sha256="c"*64)
    helper.write_bytes(b"changed unreviewed helper")
    with pytest.raises(InvalidShard,match="helper_binary_hash"):
        run(root,reg,helper)
