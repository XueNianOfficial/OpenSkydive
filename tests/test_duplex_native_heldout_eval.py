"""CPU-only synthetic heldout evaluator tests. Never open actual val pixels/GPU."""
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools")]
import duplex_native_heldout_eval as ev
from duplex_passive_audit import canonical,expected_arrays
from duplex_shard_audit import P2_SCHEMA,P2_DOMAIN,assignment_for
from openskydive.duplex import TARGETS,FOREGROUND_APPS,STATES
from openskydive.duplex.passive_scene_runner import SceneSpec
from dataclasses import asdict


def sha(raw):return sha256(raw).hexdigest()
def write(path,obj):path.write_bytes(canonical(obj)+b"\n")
def read(path):return json.loads(path.read_bytes())


def disabled_target():
    return {"threshold":ev.DISABLED,"enabled":False,"accepted":0,"correct":0,"false_accepted":0,
            "accepted_run_groups":0,"one_sided_95_lower":0.,"visible":4,"true_absent":4,
            "positive_runs":2,"absent_runs":2}


def disabled_context():
    return {"threshold":ev.DISABLED,"enabled":False,"accepted":0,"correct":0,"false_accepted":0,
            "accepted_run_groups":0,"one_sided_95_lower":0.,"true_examples":4,"other_examples":4,
            "true_runs":2,"other_runs":2}


def gates(*,enabled=True):
    g={"targets":{t:disabled_target() for t in TARGETS},
       "foreground":{t:disabled_context() for t in FOREGROUND_APPS},
       "state":{t:disabled_context() for t in STATES},
       "scope":"tiny train-only calibration research; no deployment release",
       "confidence_bound_caveat":"frame-level bound is not a run-independent guarantee","runtime_release":False}
    for section,names in (("foreground",FOREGROUND_APPS),("state",STATES)):
        for i,name in enumerate(names):
            p=4 if i<2 else 0
            g[section][name].update(true_examples=p,other_examples=8-p,true_runs=2 if p else 0,other_runs=2)
    if enabled:
        for name in (TARGETS[0],"slider_knob"):
            g["targets"][name].update(threshold=.55,enabled=True,accepted=3,correct=3,accepted_run_groups=2,
                                       one_sided_95_lower=ev.exact_lower(3,3))
        for section,names in (("foreground",FOREGROUND_APPS),("state",STATES)):
            g[section][names[0]].update(threshold=.55,enabled=True,accepted=2,correct=2,accepted_run_groups=2,
                                       one_sided_95_lower=ev.exact_lower(2,2))
    return g


def synthetic_predictions():
    n=4;k=len(TARGETS)
    p=np.zeros((n,k),bool);xy=np.full((n,k,2),-1.,np.float32);boxes=np.zeros((n,k,4),np.float32)
    target=0;slider=TARGETS.index("slider_knob")
    p[:3,target]=True;xy[:3,target]=(100,100);boxes[:3,target]=(50,50,150,150)
    p[:2,slider]=True;xy[:2,slider]=(200,200);boxes[:2,slider]=(180,180,220,220)
    pred={"scores":np.zeros((n,k),np.float32),"margins":np.ones((n,k),np.float32)*.2,
          "coords":np.zeros((n,k,2),np.float32),"fg":np.array([0,1,0,1],np.int64),
          "fg_scores":np.ones(n,np.float32)*.9,"fg_margin":np.ones(n,np.float32)*.2,
          "state":np.array([0,0,0,1],np.int64),"state_scores":np.ones(n,np.float32)*.9,
          "state_margin":np.ones(n,np.float32)*.2}
    pred["scores"][:,target]=.9;pred["coords"][:,target]=[(100,100),(800,500),(140,100),(100,100)]
    pred["scores"][:2,slider]=.9;pred["coords"][:2,slider]=[(200,200),(209,200)]
    fg=np.asarray([0,0,1,1],np.int64);st=np.asarray([0,0,1,1],np.int64)
    return pred,p,xy,boxes,fg,st,["run-a","run-a","run-b","run-b"]


def test_independent_strict_precision_coverage_FP_off_ROI_and_catastrophic():
    args=synthetic_predictions();g=gates()
    report=ev.score_heldout(*args,g)
    first=report["per_target"][TARGETS[0]]
    for mode in ("raw","gated"):
        row=first[mode]
        assert row["accepted"]==4 and row["strict_correct"]==1 and row["strict_precision"]==.25
        assert row["strict_coverage"]==1/3 and row["false_positive_absent"]==1
        assert row["present_off_ROI"]==1 and row["present_in_ROI_center_miss"]==1
        assert row["catastrophic_accepted"]==2 and row["false_accepted"]==3
    slider=report["per_target"]["slider_knob"]["gated"]
    assert slider["accepted"]==2 and slider["strict_correct"]==1 and slider["present_in_ROI_center_miss"]==1
    assert report["per_target"][TARGETS[0]]["weak_holdout_support"]
    assert report["per_run"]["run-a"]["frames"]==2 and report["per_run"]["run-b"]["frames"]==2
    assert report["per_run"]["run-a"]["per_target"][TARGETS[0]]["gated"]["strict_correct"]==1


def test_context_confusions_abstention_and_joint_errors():
    r=ev.score_heldout(*synthetic_predictions(),gates())
    fg=r["foreground"];st=r["state"]
    assert fg["raw_confusion"][0][0]==1 and fg["raw_confusion"][0][1]==1
    assert fg["gated_confusion"][0][-1]==1 and fg["gated_confusion"][1][0]==1
    assert fg["gated_accepted"]==2 and fg["gated_correct"]==1 and fg["gated_false_accepted"]==1
    assert st["gated_accepted"]==3 and st["gated_correct"]==2
    assert r["joint"]["accepted"]==3 and r["joint"]["strict_correct_with_context"]==2
    assert r["joint"]["catastrophic_accepted"]==1
    assert r["per_run"]["run-a"]["foreground"]["gated_confusion"][0][-1]==1
    assert r["page_flip_absence_qualification"] is False


def test_disabled_gates_never_invent_precision_or_coverage():
    r=ev.score_heldout(*synthetic_predictions(),gates(enabled=False))
    assert r["raw"]["accepted"]==6 and r["gated"]["accepted"]==0
    assert r["gated"]["strict_precision"] is None and r["gated"]["strict_coverage"]==0
    assert r["foreground"]["gated_accepted"]==0 and r["foreground"]["gated_precision"] is None
    assert r["joint"]["strict_precision"] is None


def test_raw_off_arena_is_wrong_but_gated_rejects_and_float32_threshold_preserved():
    args=list(synthetic_predictions());p=args[0]
    p["coords"][1,0]=(-1,100);p["scores"][0,0]=np.float32(.55)
    r=ev.score_heldout(*args,gates())
    t=r["per_target"][TARGETS[0]]
    assert t["raw"]["off_arena_accepted"]==1 and t["raw"]["catastrophic_accepted"]==2
    assert t["gated"]["off_arena_accepted"]==0 and t["gated"]["accepted"]==3
    assert t["gated"]["strict_correct"]==1  # exact float32 threshold equality


def test_score_margin_and_context_margin_abstain_without_new_thresholds():
    args=list(synthetic_predictions());p=args[0]
    p["margins"][0,0]=.049;p["fg_margin"][0]=.099
    r=ev.score_heldout(*args,gates())
    assert r["per_target"][TARGETS[0]]["gated"]["strict_correct"]==0
    assert r["foreground"]["gated_correct"]==0


@pytest.mark.parametrize("key,value",[
    ("scores",np.nan),("coords",np.inf),("margins",1.01),("fg",999),
])
def test_invalid_predictions_fail_closed(key,value):
    a=list(synthetic_predictions());a[0][key].flat[0]=value
    with pytest.raises(ev.HeldoutRejected):
        ev.score_heldout(*a,gates())


@pytest.mark.parametrize("mutate",[
    lambda g:g["targets"][TARGETS[0]].update(threshold=.54),
    lambda g:g["targets"][TARGETS[0]].update(positive_runs=1),
    lambda g:g["targets"][TARGETS[0]].update(false_accepted=1),
    lambda g:g["targets"][TARGETS[0]].update(one_sided_95_lower=.99),
    lambda g:g["targets"][TARGETS[0]].update(visible=2,true_absent=6),
    lambda g:g["targets"][TARGETS[-1]].update(threshold=.55),
    lambda g:g.update(runtime_release=True),
])
def test_unfrozen_weak_or_release_gate_rejected(mutate):
    table=gates();mutate(table)
    with pytest.raises(ev.HeldoutRejected):
        ev.validate_gate_table(table)


def test_independent_exact_bound_matches_small_closed_form():
    assert ev.exact_lower(0,0)==0 and ev.exact_lower(0,4)==0
    assert ev.exact_lower(4,4)==pytest.approx(.05**.25,abs=1e-12)


def fit_fixture(tmp_path):
    fit=tmp_path/"native_whole4_localizer_fixture";fit.mkdir()
    runs=[f"wgc-whole4-candidate-v1-train-{i:02d}-run" for i in range(1,7)]
    groups={"folds":[{"fold_id":f"cv{i+1:02d}","fit_run_ids":[x for x in runs if x not in runs[2*i:2*i+2]],
                     "dev_run_ids":runs[2*i:2*i+2]} for i in range(3)]}
    meta={"train_index":[{"fold":"train","generation":i} for i in range(24)],
          "heldout_index_sha256":"a"*64,"group_plan":groups}
    pins=ev.EvalPins(ev.REGISTRY_SHA,ev.SOURCE_SHA,ev.HELPER_SHA,ev.GROUP_SHA,"b"*64,"c"*64,"d"*64,"e"*64,
                     ev.eval_policy_sha(),"f"*64)
    prov={"schema":ev.PROVENANCE_SCHEMA,"registry_sha256":pins.registry_sha256,"source_bundle_sha256":pins.source_bundle_sha256,
          "helper_sha256":pins.helper_sha256,"group_plan_sha256":pins.group_plan_sha256,"aggregate_report_sha256":pins.aggregate_report_sha256,
          "train_candidate_index_sha256":sha(canonical(meta["train_index"])),"heldout_candidate_index_sha256":meta["heldout_index_sha256"],
          "group_plan":groups,"heldout_records_committed":24,"heldout_files_opened":0,"heldout_accessed":False,
          "heldout_used_for_selection":False,"train_records":24,"train_runs":6,"training_authorized":False,
          "passive_localization_only":True,"causal_action_pairs":0,"causal_receipt_pairs":0,"page_flip_absence_qualification":False}
    records=[];frozen=[]
    for group in groups["folds"]:
        f=group["fold_id"]
        for arm in ev.ARMS:
            ck=[]
            for step in (40,80,120):
                name=f"{f}_{arm}_step_{step:03d}.pt";data=name.encode();(fit/name).write_bytes(data)
                ck.append({"file":name,"sha256":sha(data),"step":step})
            records.append({"fold":f,"arm":arm,"fit_run_ids":group["fit_run_ids"],"dev_run_ids":group["dev_run_ids"],
                "schedule_sha256":sha(f.encode()),"steps":120,"trainable_parameters":100,"checkpoints":ck,
                "dev_raw":{"frames":8},"dev_raw_per_run":{rid:{"frames":4} for rid in group["dev_run_ids"]},
                "losses":[{"step":i} for i in (40,80,120)]})
            if f=="cv01":
                name=f"frozen_{arm}.pt";data=name.encode();(fit/name).write_bytes(data);g=gates()
                cm={"calibrated_research":{"target_accepted":6,"target_correct":6,"target_false_accepted":0,
                    "foreground_accepted":2,"foreground_false_accepted":0,"state_accepted":2,"state_false_accepted":0,
                    "target_precision_lower_95":ev.exact_lower(6,6),"runtime_release":False}}
                frozen.append({"arm":arm,"file":name,"sha256":sha(data),"fit_run_ids":group["fit_run_ids"],
                    "calibration_run_ids":group["dev_run_ids"],"calibration_gates":g,"calibration_metrics":cm})
    report={"schema":ev.TRAIN_SCHEMA,"complete":True,"protocol_sha256":pins.training_protocol_sha256,
            "dataset_provenance":prov,"primary_arm":ev.PRIMARY_ARM,"final_fit_fold":"cv01","frozen_candidates":frozen,
            "paired_oof_runs":records,"oof_used_for_selection":False,"heldout_accessed":False,"heldout_used_for_selection":False,
            "runtime_release":False,"deployment_qualified":False,"causal_verifier_trained":False,"refit_after_calibration":False,
            "seconds":20.,"pooled_oof_descriptive":{a:{"frames":24} for a in ev.ARMS}}
    return fit,meta,pins,report


def test_frozen_fit_exact_arms_groups_steps_and_gate_hashes(tmp_path):
    fit,meta,pins,report=fit_fixture(tmp_path)
    out=ev.verify_fit_manifest(report,meta,pins,fit)
    assert list(out)==list(ev.ARMS)
    assert out["transfer_heads"]["fit_run_ids"][-1].endswith("06-run")
    assert out["transfer_heads"]["calibration_run_ids"][0].endswith("01-run")
    assert out["transfer_heads"]["gate_sha256"]==sha(canonical(report["frozen_candidates"][0]["calibration_gates"]))
    assert out["transfer_heads"]["cv01_step120_file"]=="cv01_transfer_heads_step_120.pt"


@pytest.mark.parametrize("mutate,error",[
    (lambda r:r.update(heldout_accessed=True),"incomplete_selected_refit"),
    (lambda r:r.update(refit_after_calibration=True),"incomplete_selected_refit"),
    (lambda r:r.update(primary_arm="reinit_heads"),"incomplete_selected_refit"),
    (lambda r:r["dataset_provenance"].update(heldout_candidate_index_sha256="0"*64),"wrong_group_commitment"),
    (lambda r:r["dataset_provenance"].update(heldout_files_opened=1),"wrong_group_commitment"),
    (lambda r:r["paired_oof_runs"][1].update(schedule_sha256="0"*64),"schedule_or_budget_drift"),
    (lambda r:r["paired_oof_runs"][0].update(steps=80),"step_or_schedule_mismatch"),
    (lambda r:r["frozen_candidates"].pop(),"missing_both_frozen"),
    (lambda r:r["frozen_candidates"][0].update(calibration_run_ids=[]),"calibration_group_mismatch"),
    (lambda r:r["frozen_candidates"][0]["calibration_metrics"]["calibrated_research"].update(target_accepted=5),"summary_gate_count"),
])
def test_fit_metadata_never_accepts_leakage_new_selection_or_missing_pair(tmp_path,mutate,error):
    fit,meta,pins,report=fit_fixture(tmp_path);mutate(report)
    with pytest.raises(ev.HeldoutRejected,match=error):
        ev.verify_fit_manifest(report,meta,pins,fit)


def test_checkpoint_raw_hash_required(tmp_path):
    fit,meta,pins,report=fit_fixture(tmp_path)
    (fit/"frozen_transfer_heads.pt").write_bytes(b"changed")
    with pytest.raises(ev.HeldoutRejected,match="frozen_arm_actual_hash"):
        ev.verify_fit_manifest(report,meta,pins,fit)


def test_supervisor_receipt_and_exact_child_log_pins(tmp_path):
    fit,meta,pins,report=fit_fixture(tmp_path)
    log=fit.with_name(fit.name+".supervisor.log");log.write_bytes(b"synthetic clean supervisor log")
    receipt={"schema":"duplex_native_fit_supervisor_receipt_v1","fit_report_sha256":pins.frozen_fit_report_sha256,
        "supervisor_log_sha256":sha(log.read_bytes()),"protocol_sha256":pins.training_protocol_sha256,
        "aggregate_report_sha256":pins.aggregate_report_sha256,"exit_code":0,"outer_timeout":False,
        "exact_job_closed":True,"heldout_accessed":False,"runtime_release":False}
    path=fit/"supervisor_receipt.json";write(path,receipt);pins=replace(pins,supervisor_receipt_sha256=sha(path.read_bytes()))
    assert ev.verify_supervisor_receipt(fit,pins)["exact_job_closed"]
    log.write_bytes(b"altered")
    with pytest.raises(ev.HeldoutRejected,match="log_hash_mismatch"):
        ev.verify_supervisor_receipt(fit,pins)
    log.write_bytes(b"synthetic clean supervisor log")
    receipt["outer_timeout"]=True;write(path,receipt);pins=replace(pins,supervisor_receipt_sha256=sha(path.read_bytes()))
    with pytest.raises(ev.HeldoutRejected,match="not_clean_completed"):
        ev.verify_supervisor_receipt(fit,pins)


def test_one_attempt_reservation_cannot_retry_same_val_with_other_output(tmp_path):
    _,meta,pins,_=fit_fixture(tmp_path)
    ctx={"out_root":tmp_path.resolve(),"dataset":meta}
    out,marker=ev.reserve_once(ctx,pins,tmp_path/"native_whole4_heldout_first")
    assert marker.is_file() and (out/"heldout_attempt.json").is_file()
    assert read(marker)["state"]=="attempt_reserved_before_val_file_access"
    with pytest.raises(FileExistsError):
        ev.reserve_once(ctx,pins,tmp_path/"native_whole4_heldout_second")
    assert not (tmp_path/"native_whole4_heldout_second").exists()


def test_default_preflight_never_calls_val_reader_or_reservation(tmp_path,monkeypatch):
    fit,meta,pins,report=fit_fixture(tmp_path)
    frozen=ev.verify_fit_manifest(report,meta,pins,fit)
    ctx={"out_root":tmp_path,"dataset":meta,"frozen":frozen}
    monkeypatch.setattr(ev,"preflight",lambda *a:ctx)
    def forbidden(*a,**k):raise AssertionError("heldout read or reservation attempted in metadata mode")
    monkeypatch.setattr(ev,"load_val_after_reservation",forbidden)
    monkeypatch.setattr(ev,"reserve_once",forbidden)
    result=ev.run_once(None,pins,None,execute=False)
    assert result["heldout_files_opened"]==0 and result["heldout_accessed"] is False


def test_execute_reserves_before_any_val_reader_and_never_retry(tmp_path,monkeypatch):
    fit,meta,pins,report=fit_fixture(tmp_path);ctx={"out_root":tmp_path.resolve(),"dataset":meta,"frozen":{}}
    monkeypatch.setattr(ev,"preflight",lambda *a:ctx)
    monkeypatch.setattr(ev,"load_frozen_models",lambda *a:(None,None))
    called=[]
    def reader(paths,pins,ctx,res):
        assert res.is_file() and read(res)["state"]=="attempt_reserved_before_val_file_access"
        called.append(res)
        raise ev.HeldoutRejected("simulated incomplete val audit")
    monkeypatch.setattr(ev,"load_val_after_reservation",reader)
    with pytest.raises(ev.HeldoutRejected,match="simulated"):
        ev.run_once(None,pins,tmp_path/"native_whole4_heldout_first",execute=True)
    assert len(called)==1
    with pytest.raises(FileExistsError):
        ev.run_once(None,pins,tmp_path/"native_whole4_heldout_retry",execute=True)
    assert len(called)==1


def test_synthetic_val_record_exact_bytes_only_cropped_RGB_and_labels(tmp_path):
    root=tmp_path;sid="val-fake-01";rid="val-fake-01-run";runpath=root/sid
    (runpath/"frames").mkdir(parents=True);(runpath/"ack_journal").mkdir()
    spec=json.loads(json.dumps(asdict(SceneSpec("val-fake-scene","val",760100,"right_narrow","Arial","none","ready",0,0))))
    oracle={k:spec[k] for k in ("scene_id","app","state","page","layout_family","font_family")}
    oracle.update(content_size=[960,600],targets=[{"name":"app_notepad","xyxy":[10.,20.,40.,60.]}])
    shard={"shard_id":sid,"run_id":rid,"fold":"val","scenes":[spec]}
    registry={"schema":P2_SCHEMA,"registry_id":"fake-reg","helper_sha256":ev.HELPER_SHA,"source_bundle_sha256":ev.SOURCE_SHA}
    pin="a"*64;assign=assignment_for(registry,shard,pin)
    context={"schema_version":3,"run_id":rid,"domain":P2_DOMAIN,"capture_backend":"owned_hwnd_wgc_createforwindow",
             "input_backend":"passive_only_no_input","helper_sha256":ev.HELPER_SHA,
             "coordinate_transform":{"full_hwnd_size":[960,624],"crop_xyxy":[0,24,960,624],"content_size":[960,600]},
             "pair_provenance":"none_passive_localization","causal_transition_pairs":0,"receipt_pairs":0,
             "diagnostic_only":False,"training_admissible":False,"shard_assignment":assign}
    rgb=np.full((600,960,3),17,np.uint8);hdr=np.full((24,960,3),255,np.uint8);digest=sha(canonical({"spec":spec,"oracle":oracle}));session="1"*32
    wgc={"session_id":session};meta={**context,"generation":1,"spec":spec,"oracle":oracle,"scene_digest":digest,"rgb_sha256":sha(rgb.tobytes()),"wgc":wgc}
    fp=runpath/"frames/generation-00001.npz";np.savez_compressed(fp,rgb=rgb,witness_rgb=hdr,meta=np.asarray(json.dumps(meta)),**expected_arrays(oracle))
    acc={"generation":1,"spec":spec,"oracle":oracle,"frame_ref":"frames/generation-00001.npz",
         "shard_assignment":assign,"training_admissible":False,"scene_digest":digest,"rgb_sha256":sha(rgb.tobytes()),
         "file_sha256":sha(fp.read_bytes()),"wgc":wgc}
    jp=runpath/"ack_journal/generation-00001.json";write(jp,{**context,"accepted":acc})
    index={"shard_id":sid,"run_id":rid,"session_id":session,"fold":"val","generation":1,
           "frame_ref":f"{sid}/frames/generation-00001.npz","rgb_sha256":acc["rgb_sha256"],"file_sha256":acc["file_sha256"],
           "ack_journal_sha256":sha(jp.read_bytes()),"scene_digest":digest}
    verified={**index,"spec":spec,"ack_journal_ref":"ack_journal/generation-00001.json",
              "visible_targets":["app_notepad"],"valid_boxes":["app_notepad"]}
    result=ev.decode_val_record(root,registry,shard,verified,index,pin)
    assert len(result)==6 and result[0].shape==(600,960,3) and np.array_equal(result[0],rgb)
    assert not any(a.shape==(24,960,3) for a in result)
    fp.write_bytes(fp.read_bytes()+b"tamper")
    with pytest.raises(ev.HeldoutRejected,match="frame_file_hash_changed"):
        ev.decode_val_record(root,registry,shard,verified,index,pin)


def test_fake_prediction_counts_agree_with_preregistered_trainer_on_CPU():
    import torch
    from openskydive.duplex.native_whole4_train import score_predictions
    pred,p,xy,boxes,fg,state,run_ids=synthetic_predictions();g=gates()
    independent=ev.score_heldout(pred,p,xy,boxes,fg,state,run_ids,g)
    shared=score_predictions({k:torch.from_numpy(v.copy()) for k,v in pred.items()},
               torch.from_numpy(p),torch.from_numpy(xy),torch.from_numpy(boxes),torch.from_numpy(fg),torch.from_numpy(state),g)
    assert independent["raw"]["false_positive_absent"]==shared["raw_false_present"]
    assert independent["raw"]["strict_correct"]==shared["strict_correct_detected"]
    assert independent["gated"]["accepted"]==shared["calibrated_research"]["target_accepted"]
    assert independent["gated"]["false_accepted"]==shared["calibrated_research"]["target_false_accepted"]
    assert independent["joint"]["false_accepted"]==shared["calibrated_research"]["joint_false_accepted"]


def test_direct_val_reader_without_exact_reservation_rejected(tmp_path):
    _,meta,pins,_=fit_fixture(tmp_path)
    ctx={"dataset":meta,"out_root":tmp_path.resolve()}
    wrong=tmp_path/"fake_reservation.json";write(wrong,{"state":"attempt_reserved_before_val_file_access"})
    with pytest.raises(ev.HeldoutRejected,match="exact_durable_reservation"):
        ev.load_val_after_reservation(None,pins,ctx,wrong)


def test_fake_CPU_frozen_checkpoint_must_equal_CV01_step120_weights(tmp_path,monkeypatch):
    import torch
    from torch import nn
    from openskydive.duplex import native_whole4_train as trainer
    fit,meta,pins,report=fit_fixture(tmp_path)
    frozen=ev.verify_fit_manifest(report,meta,pins,fit)
    monkeypatch.setattr(trainer,"load_fixed_synthetic",lambda:nn.Identity())
    monkeypatch.setattr(trainer,"new_heads",lambda trunk,arm:nn.Linear(2,2))
    for arm,f in frozen.items():
        state={k:torch.full_like(v,2.) for k,v in nn.Linear(2,2).state_dict().items()}
        candidate_meta={"schema":ev.TRAIN_SCHEMA,"arm":arm,"primary":arm==ev.PRIMARY_ARM,"final_fit_fold":ev.FINAL_FOLD,
            "fit_run_ids":f["fit_run_ids"],"calibration_run_ids":f["calibration_run_ids"],
            "protocol_sha256":pins.training_protocol_sha256,"synthetic_checkpoint_sha256":ev.SYNTHETIC_SHA,
            "dataset_provenance":report["dataset_provenance"],"calibration_gates":f["gates"],"heldout_accessed":False,
            "refit_after_calibration":False,"causal_verifier_trained":False,"runtime_release":False,"deployment_qualified":False}
        source_meta={"schema":ev.TRAIN_SCHEMA,"arm":arm,"fold":ev.FINAL_FOLD,"step":120,
            "protocol_sha256":pins.training_protocol_sha256,"synthetic_checkpoint_sha256":ev.SYNTHETIC_SHA,
            "schedule_sha256":f["cv01_schedule_sha256"],"intermediate_not_for_holdout":True,
            "runtime_release":False,"causal_verifier_trained":False}
        fp=fit/f["frozen_file"];sp=fit/f["cv01_step120_file"]
        torch.save({"heads":state,"metadata":candidate_meta},fp);torch.save({"heads":state,"metadata":source_meta},sp)
        f["frozen_sha256"]=sha(fp.read_bytes());f["cv01_step120_sha256"]=sha(sp.read_bytes())
    ctx={"fit_dir":fit,"frozen":frozen,"fit_report":report}
    _,models=ev.load_frozen_models(ctx,pins)
    assert set(models)==set(ev.ARMS) and all(not p.requires_grad for m in models.values() for p in m.parameters())
    a=frozen["transfer_heads"];p=fit/a["frozen_file"]
    obj=torch.load(p,map_location="cpu",weights_only=True);obj["heads"]["weight"]+=1
    torch.save(obj,p);a["frozen_sha256"]=sha(p.read_bytes())
    with pytest.raises(ev.HeldoutRejected,match="not_exact_CV01"):
        ev.load_frozen_models(ctx,pins)
