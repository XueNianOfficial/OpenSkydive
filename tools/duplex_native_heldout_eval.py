"""One-time independent held-out evaluator for the native whole4 localizer.

Default is metadata-only preflight. The actual held-out pixel reader is gated
by explicit execute authorization and a durable, exclusive reservation keyed
to the committed val index, before any validation frame file is touched.

CPU inference only; both CV01 heads frozen before validation, same exact
synthetic trunk, raw RGB only. No fit, calibration, threshold selection,
augmentation, deployment, causal verifier or GUI input.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass,asdict
from hashlib import sha256
import io
import json
import math
import os
from pathlib import Path
import stat
import sys
from typing import Sequence

import numpy as np

_ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(_ROOT),str(_ROOT/"tools")]
from openskydive.duplex import TARGETS,FOREGROUND_APPS,STATES,ARENA_SHAPE,ARENA_W,ARENA_H
from duplex_passive_audit import canonical,expected_arrays
from duplex_shard_audit import P2_DOMAIN,P2_SCHEMA,assignment_for,validate_registry,verify_p2_shard
from duplex_p2_shard_bind import verify_helper_binary,verify_source_bundle
from duplex_wgc_p2_acquisition_audit import verify_reviewed_draft,NAMESPACE
from duplex_native_train_data import (
    INDEX_KEYS,ARRAY_KEYS,DatasetPins,PROVENANCE_SCHEMA,_validate_aggregate,
    prospective_group_plan,group_plan_digest,_report_fold_coverage,
)

EVAL_SCHEMA="duplex_native_whole4_heldout_one_time_v1"
TRAIN_SCHEMA="duplex_wgc_schema3_localizer_research_v1"
ARMS=("transfer_heads","reinit_heads")
PRIMARY_ARM="transfer_heads"
FINAL_FOLD="cv01"
THRESHOLDS=(.35,.45,.55,.65,.75,.85,.90,.95,.98)
DISABLED=1.01
RAW_THRESHOLD=.45
TARGET_MARGIN=.05
CONTEXT_MARGIN=.10
MAX_METADATA=4_000_000
MAX_NPZ=32_000_000
MAX_CHECKPOINT=128_000_000
N_VAL=24
N_RUNS=6
REGISTRY_SHA="f0b66211ec85ae88c4d1b4cdbe5c2d22ed84505ee5ae8e888a6c69795777ed59"
SOURCE_SHA="d47949ef859e0ef6fd5755bccf756e8fe15c489d91427dd6b6049009715e03e7"
HELPER_SHA="75093dea61bd0bb98ec5b0a2471de065e7d8eebec42eb3c97a51585145982029"
GROUP_SHA="2262f32864da85c79f1538350ecf543b1c3ec9ceeba007ff9a245460cdea9556"
SYNTHETIC_SHA="9bdd7ab3889c16c671e7aafdc8eb7395f7eb55e1ff996b555522c19d7df16db6"
TRAIN_PROTOCOL_NAME="duplex_native_whole4_training_protocol.json"
RESERVATION_DIR="native_whole4_heldout_reservations"
RUN_PREFIX="wgc-whole4-candidate-v1-"
SLIDERS=np.asarray([t.startswith("slider_") for t in TARGETS],dtype=bool)


class HeldoutRejected(ValueError):
    pass


def need(ok,msg):
    if not ok:raise HeldoutRejected(msg)


def is_sha(x,n=64):
    return isinstance(x,str) and len(x)==n and all(c in "0123456789abcdef" for c in x)


def digest(raw):return sha256(raw).hexdigest()


def _pairs(pairs):
    out={}
    for k,v in pairs:
        need(k not in out,"duplicate_heldout_metadata_JSON_key")
        out[k]=v
    return out


def _bad_constant(_):raise HeldoutRejected("nonfinite_heldout_metadata_JSON")


def decode_json(raw):
    return json.loads(raw,object_pairs_hook=_pairs,parse_constant=_bad_constant)


def ordinary(path,*,directory=False):
    p=Path(path).absolute();st=p.lstat()
    need(p.resolve()==p and not p.is_symlink()
         and not(getattr(st,"st_file_attributes",0)&getattr(stat,"FILE_ATTRIBUTE_REPARSE_POINT",0))
         and (stat.S_ISDIR(st.st_mode) if directory else stat.S_ISREG(st.st_mode)),"heldout_nonordinary_or_link_path")
    return p


def read_bounded(path,cap=MAX_METADATA):
    p=ordinary(path)
    with p.open("rb") as f:raw=f.read(cap+1)
    need(len(raw)<=cap,"heldout_file_size_cap")
    return raw


def sha_file(path,cap=MAX_CHECKPOINT):
    return digest(read_bounded(path,cap))


def canonical_file(path):
    raw=read_bounded(path);obj=decode_json(raw)
    need(raw==canonical(obj)+b"\n","noncanonical_frozen_registry_or_bundle")
    return obj


def eval_policy():
    return {"schema":EVAL_SCHEMA,"scope":"one-time CPU native passive localization evaluation, no selection or deployment",
            "arms":list(ARMS),"primary_arm":PRIMARY_ARM,"final_fit_fold":FINAL_FOLD,
            "heldout_count":N_VAL,"heldout_run_count":N_RUNS,"frames_per_run":4,
            "input":"unaugmented cropped RGB uint8 only; same frozen trunk/features and frozen heads for both arms",
            "raw_target_score_threshold":RAW_THRESHOLD,
            "target_margin":TARGET_MARGIN,"context_margin":CONTEXT_MARGIN,
            "frozen_candidate_thresholds":list(THRESHOLDS),"disabled_threshold":DISABLED,
            "strict_localization":"visible AND finite in arena AND in exact ROI AND center error <= min(24,max(8,.25*min(box width,height))); slider<=8px",
            "false_positive_absent":"accepted prediction for an absent target",
            "present_off_roi":"accepted visible target with coordinate outside exact oracle ROI or arena",
            "catastrophic":"accepted absent or accepted visible off-ROI; joint context mismatch also catastrophic",
            "weak_support":"target visible<3 or absent<3 or positive/absent runs<2; context class examples<2 or supporting runs<2",
            "confidence_bounds":"one-sided exact 95% frame-level binomial descriptive only, not run-independent",
            "metrics":["pooled","per-run","per-target","foreground/state raw and gated confusion","joint target-context gate"],
            "reservation":"exclusive durable single attempt keyed to registry and opaque val index hash BEFORE any heldout file reads; no automatic retry",
            "training_admitted":False,"causal_verifier":False,"runtime_release":False,"deployment_qualified":False}


def eval_policy_sha():return digest(canonical(eval_policy()))


@dataclass(frozen=True)
class EvalPins:
    registry_sha256:str
    source_bundle_sha256:str
    helper_sha256:str
    group_plan_sha256:str
    aggregate_report_sha256:str
    training_protocol_sha256:str
    frozen_fit_report_sha256:str
    supervisor_receipt_sha256:str
    evaluator_policy_sha256:str
    evaluator_source_sha256:str

    def validate(self):
        need(all(is_sha(x) for x in asdict(self).values()),"all_external_heldout_pins_required")
        need((self.registry_sha256,self.source_bundle_sha256,self.helper_sha256,self.group_plan_sha256)==
             (REGISTRY_SHA,SOURCE_SHA,HELPER_SHA,GROUP_SHA),"wrong_preregistered_holdout_corpus_pins")
        need(self.evaluator_policy_sha256==eval_policy_sha()
             and self.evaluator_source_sha256==sha_file(Path(__file__)),"evaluator_policy_or_source_not_externally_frozen")


@dataclass(frozen=True)
class EvalPaths:
    data_root:Path
    registry_path:Path
    source_bundle_path:Path
    helper_path:Path
    source_root:Path
    external_plan_root:Path
    aggregate_report_path:Path
    training_protocol_path:Path
    fit_directory:Path


def verify_training_protocol(path,source_root,expected_sha):
    from openskydive.duplex.native_whole4_train import policy as trainer_policy,SYNTHETIC_CHECKPOINT
    from tools.duplex_native_train import TRAIN_SOURCE_FILES,protocol_value
    p=ordinary(path);root=ordinary(source_root,directory=True)
    need(p==root/"research"/TRAIN_PROTOCOL_NAME,"wrong_fixed_training_protocol_path")
    raw=read_bounded(p,1_000_000);need(digest(raw)==expected_sha,"training_protocol_external_hash_mismatch")
    o=decode_json(raw);pins=o.get("source_sha256")
    need(isinstance(pins,dict) and set(pins)==set(TRAIN_SOURCE_FILES) and o==protocol_value(pins)
         and o.get("policy")==trainer_policy() and o.get("synthetic_checkpoint_sha256")==SYNTHETIC_SHA
         and o.get("heldout_read_by_trainer") is False and o.get("training_authorized_by_file") is False,
         "training_protocol_policy_or_source_inventory_changed")
    for ref,h in pins.items():
        fp=(root/ref).resolve()
        need(fp.is_relative_to(root) and is_sha(h) and sha_file(fp)==h,"training_protocol_source_pin_mismatch")
    need(sha_file(SYNTHETIC_CHECKPOINT)==SYNTHETIC_SHA,"frozen_synthetic_trunk_hash_mismatch")
    return o


def verify_dataset_metadata(paths,pins):
    # Intentionally metadata only: no validation shard path is stat'ed,
    # opened, or independently reaudited at this stage.
    registry=canonical_file(paths.registry_path);bundle=canonical_file(paths.source_bundle_path)
    need(registry.get("schema")==P2_SCHEMA and registry.get("domain")==P2_DOMAIN,"wrong_heldout_acquisition_schema")
    shards=validate_registry(registry,pins.registry_sha256,pins.helper_sha256,pins.source_bundle_sha256)
    root=ordinary(paths.source_root,directory=True)
    verify_helper_binary(ordinary(paths.helper_path),pins.helper_sha256)
    verify_source_bundle(root,bundle,pins.source_bundle_sha256);verify_reviewed_draft(registry,root)
    groups=prospective_group_plan(registry,pins.registry_sha256)
    need(group_plan_digest(groups)==pins.group_plan_sha256,"heldout_preregistered_group_plan_pin_mismatch")
    raw=read_bounded(paths.aggregate_report_path)
    need(digest(raw)==pins.aggregate_report_sha256,"heldout_complete_aggregate_external_pin_mismatch")
    report=decode_json(raw)
    train_index,heldout_sha=_validate_aggregate(report,registry,shards,
        DatasetPins(pins.registry_sha256,pins.source_bundle_sha256,pins.helper_sha256,pins.aggregate_report_sha256,pins.group_plan_sha256))
    val_index=[x for x in report["candidate_index"] if x["fold"]=="val"]
    need(len(val_index)==N_VAL and digest(canonical(val_index))==heldout_sha
         and len({x["run_id"] for x in val_index})==N_RUNS,"heldout_opaque_index_commitment_mismatch")
    dataset_root=ordinary(paths.data_root,directory=True)
    need(dataset_root.name==registry["registry_id"] and dataset_root.parent.name==NAMESPACE,
         "wrong_heldout_schema3_whole_run_namespace")
    ordinary(paths.external_plan_root,directory=True)
    return {"registry":registry,"bundle":bundle,"shards":shards,"group_plan":groups,
            "train_index":train_index,"val_index":val_index,"heldout_index_sha256":heldout_sha,"aggregate":report}


def exact_lower(correct,total,alpha=.05):
    need(type(correct) is int and type(total) is int and 0<=correct<=total,"bad_binomial_counts")
    if not correct or not total:return 0.
    lo,hi=0.,1.
    for _ in range(48):
        mid=(lo+hi)/2
        tail=sum(math.comb(total,k)*mid**k*(1-mid)**(total-k) for k in range(correct,total+1))
        if tail<alpha:lo=mid
        else:hi=mid
    return (lo+hi)/2


def ratio(a,b):return a/b if b else None


def validate_gate_table(gates):
    need(isinstance(gates,dict) and set(gates)=={"targets","foreground","state","scope","confidence_bound_caveat","runtime_release"}
         and gates.get("runtime_release") is False
         and gates.get("scope")=="tiny train-only calibration research; no deployment release"
         and gates.get("confidence_bound_caveat")=="frame-level bound is not a run-independent guarantee",
         "unfrozen_or_release_qualified_calibration_gate")
    common={"threshold","enabled","accepted","correct","false_accepted","accepted_run_groups","one_sided_95_lower"}
    for section,names,ts in (("targets",TARGETS,True),("foreground",FOREGROUND_APPS,False),("state",STATES,False)):
        table=gates[section]
        need(isinstance(table,dict) and set(table)==set(names),"frozen_calibration_class_inventory_mismatch")
        for name in names:
            row=table[name]
            pos,neg,pr,nr=(("visible","true_absent","positive_runs","absent_runs") if ts else
                           ("true_examples","other_examples","true_runs","other_runs"))
            need(isinstance(row,dict) and set(row)==common|{pos,neg,pr,nr} and type(row["enabled"]) is bool
                 and all(type(row[k]) is int for k in ("accepted","correct","false_accepted","accepted_run_groups",pos,neg,pr,nr)),
                 "invalid_frozen_calibration_row")
            a,c,f,ar,p,n,pg,ng=(row[k] for k in ("accepted","correct","false_accepted","accepted_run_groups",pos,neg,pr,nr))
            need(0<=c<=a<=8 and 0<=p<=8 and p+n==8 and 0<=pg<=2 and 0<=ng<=2
                 and 0<=ar<=2 and pg<=p and ng<=n and (pg>0)==(p>0) and (ng>0)==(n>0)
                 and f==a-c and type(row["one_sided_95_lower"]) in (int,float)
                 and math.isfinite(row["one_sided_95_lower"])
                 and abs(row["one_sided_95_lower"]-exact_lower(c,a))<=1e-10,
                 "invalid_frozen_calibration_support_or_bound")
            if row["enabled"]:
                minimum=3 if ts else 2
                need(type(row["threshold"]) in (int,float) and row["threshold"] in THRESHOLDS
                     and p>=minimum and n>=minimum and pg>=2 and ng>=2 and c>=minimum
                     and c<=p and a==c and f==0 and ar==2 and c/p>=.5,
                     "enabled_gate_without_preregistered_train_calibration_support")
            else:
                need(type(row["threshold"]) in (int,float) and row["threshold"]==DISABLED
                     and a==c==f==ar==0,"disabled_gate_not_abstaining")
        if not ts:
            need(sum(row["true_examples"] for row in table.values())==8,
                 "frozen_context_calibration_class_support_not_exact8")
    return digest(canonical(gates))


def verify_train_provenance(prov,meta,pins):
    need(isinstance(prov,dict) and prov.get("schema")==PROVENANCE_SCHEMA
         and tuple(prov.get(k) for k in ("registry_sha256","source_bundle_sha256","helper_sha256","group_plan_sha256","aggregate_report_sha256"))==
            (pins.registry_sha256,pins.source_bundle_sha256,pins.helper_sha256,pins.group_plan_sha256,pins.aggregate_report_sha256),
         "frozen_fit_dataset_pins_mismatch")
    need(prov.get("train_candidate_index_sha256")==digest(canonical(meta["train_index"]))
         and prov.get("heldout_candidate_index_sha256")==meta["heldout_index_sha256"]
         and prov.get("group_plan")==meta["group_plan"]
         and prov.get("heldout_records_committed")==24 and prov.get("heldout_files_opened")==0
         and prov.get("heldout_accessed") is False and prov.get("heldout_used_for_selection") is False
         and prov.get("train_records")==24 and prov.get("train_runs")==6
         and prov.get("training_authorized") is False and prov.get("passive_localization_only") is True
         and prov.get("causal_action_pairs")==0 and prov.get("causal_receipt_pairs")==0
         and prov.get("page_flip_absence_qualification") is False,
         "frozen_fit_contains_holdout_access_or_wrong_group_commitment")


def _false_flags(value,*keys):
    return all(value.get(k) is False for k in keys)


def verify_fit_manifest(report,meta,pins,fit_directory,*,hash_checkpoints=True):
    need(isinstance(report,dict) and report.get("schema")==TRAIN_SCHEMA and report.get("complete") is True
         and report.get("protocol_sha256")==pins.training_protocol_sha256 and report.get("primary_arm")==PRIMARY_ARM
         and report.get("final_fit_fold")==FINAL_FOLD and type(report.get("seconds")) in (int,float)
         and math.isfinite(report["seconds"]) and 0<=report["seconds"]<=180.
         and _false_flags(report,"oof_used_for_selection","heldout_accessed",
             "heldout_used_for_selection","runtime_release","deployment_qualified","causal_verifier_trained","refit_after_calibration"),
         "fit_report_incomplete_selected_refit_or_released")
    prov=report.get("dataset_provenance");verify_train_provenance(prov,meta,pins)
    fold_map={x["fold_id"]:x for x in meta["group_plan"]["folds"]}
    need(list(fold_map)==["cv01","cv02","cv03"],"wrong_frozen_train_fold_inventory")
    records=report.get("paired_oof_runs")
    need(isinstance(records,list) and len(records)==6 and [(x.get("fold"),x.get("arm")) for x in records]==
         [(fold,arm) for fold in fold_map for arm in ARMS],"incomplete_paired_fold_fit_inventory")
    pooled=report.get("pooled_oof_descriptive")
    need(isinstance(pooled,dict) and set(pooled)==set(ARMS)
         and all(pooled[a].get("frames")==24 for a in ARMS),"frozen_pooled_OOF_inventory_not_exact24_per_arm")
    checkpoints={}
    for row in records:
        f,a=row["fold"],row["arm"];group=fold_map[f]
        need(row.get("fit_run_ids")==group["fit_run_ids"] and row.get("dev_run_ids")==group["dev_run_ids"]
             and row.get("steps")==120 and type(row.get("trainable_parameters")) is int and row["trainable_parameters"]>0
             and is_sha(row.get("schedule_sha256")),"paired_fit_group_step_or_schedule_mismatch")
        dev=row.get("dev_raw_per_run")
        losses=row.get("losses")
        need(isinstance(dev,dict) and set(dev)==set(group["dev_run_ids"])
             and all(x.get("frames")==4 for x in dev.values()) and row.get("dev_raw",{}).get("frames")==8
             and isinstance(losses,list) and [x.get("step") for x in losses]==[40,80,120],
             "paired_OOF_or_fit_record_inventory_incomplete")
        ck=row.get("checkpoints")
        need(isinstance(ck,list) and len(ck)==3,"missing_paired_checkpoint_inventory")
        for item,step in zip(ck,(40,80,120)):
            name=f"{f}_{a}_step_{step:03d}.pt"
            need(isinstance(item,dict) and set(item)=={"file","sha256","step"} and item["file"]==name
                 and item["step"]==step and is_sha(item["sha256"]),"paired_checkpoint_path_step_or_pin_mismatch")
            if hash_checkpoints:need(sha_file(Path(fit_directory)/name)==item["sha256"],"paired_checkpoint_actual_hash_mismatch")
        checkpoints[(f,a)]=ck[-1]
    for f in fold_map:
        pair=[x for x in records if x["fold"]==f]
        need(pair[0]["schedule_sha256"]==pair[1]["schedule_sha256"] and
             pair[0]["trainable_parameters"]==pair[1]["trainable_parameters"],"paired_arm_schedule_or_budget_drift")
    frozen=report.get("frozen_candidates");group=fold_map[FINAL_FOLD]
    need(isinstance(frozen,list) and len(frozen)==2 and [x.get("arm") for x in frozen]==list(ARMS),
         "missing_both_frozen_primary_and_control_arms")
    out={}
    for item,a in zip(frozen,ARMS):
        name=f"frozen_{a}.pt"
        need(isinstance(item,dict) and set(item)=={"arm","file","sha256","fit_run_ids","calibration_run_ids",
                 "calibration_gates","calibration_metrics"}
             and item["file"]==name and is_sha(item["sha256"]) and item["fit_run_ids"]==group["fit_run_ids"]
             and item["calibration_run_ids"]==group["dev_run_ids"],"frozen_CV01_arm_file_or_calibration_group_mismatch")
        gates=item["calibration_gates"];gh=validate_gate_table(gates)
        # Redundant calibration summaries must agree with frozen gate counts,
        # but no calibration metric chooses the primary arm or any threshold.
        cm=item["calibration_metrics"].get("calibrated_research",{})
        for section,k,wrong in (("targets","target_accepted","target_false_accepted"),
                                ("foreground","foreground_accepted","foreground_false_accepted"),
                                ("state","state_accepted","state_false_accepted")):
            need(cm.get(k)==sum(x["accepted"] for x in gates[section].values())
                 and cm.get(wrong)==sum(x["false_accepted"] for x in gates[section].values()),
                 "frozen_calibration_summary_gate_count_conflict")
        need(cm.get("target_correct")==sum(x["correct"] for x in gates["targets"].values())
             and type(cm.get("target_precision_lower_95")) in (int,float)
             and abs(cm["target_precision_lower_95"]-exact_lower(cm["target_correct"],cm["target_accepted"]))<=1e-10
             and cm.get("runtime_release") is False,"frozen_calibration_summary_conflict")
        if hash_checkpoints:need(sha_file(Path(fit_directory)/name)==item["sha256"],"frozen_arm_actual_hash_mismatch")
        out[a]={"frozen_file":name,"frozen_sha256":item["sha256"],"gate_sha256":gh,"gates":gates,
                "fit_run_ids":item["fit_run_ids"],"calibration_run_ids":item["calibration_run_ids"],
                "cv01_step120_file":checkpoints[(FINAL_FOLD,a)]["file"],
                "cv01_step120_sha256":checkpoints[(FINAL_FOLD,a)]["sha256"],
                "cv01_schedule_sha256":next(r["schedule_sha256"] for r in records if r["fold"]==FINAL_FOLD and r["arm"]==a)}
    return out


def verify_supervisor_receipt(fit,pins):
    raw=read_bounded(fit/"supervisor_receipt.json")
    need(digest(raw)==pins.supervisor_receipt_sha256,"fit_supervisor_receipt_external_hash_mismatch")
    receipt=decode_json(raw)
    need(isinstance(receipt,dict) and set(receipt)=={"schema","fit_report_sha256","supervisor_log_sha256","protocol_sha256",
         "aggregate_report_sha256","exit_code","outer_timeout","exact_job_closed","heldout_accessed","runtime_release"}
         and receipt.get("schema")=="duplex_native_fit_supervisor_receipt_v1"
         and receipt.get("fit_report_sha256")==pins.frozen_fit_report_sha256
         and receipt.get("protocol_sha256")==pins.training_protocol_sha256
         and receipt.get("aggregate_report_sha256")==pins.aggregate_report_sha256
         and type(receipt.get("exit_code")) is int and receipt["exit_code"]==0
         and receipt.get("outer_timeout") is False and receipt.get("exact_job_closed") is True
         and _false_flags(receipt,"heldout_accessed","runtime_release")
         and is_sha(receipt.get("supervisor_log_sha256")),"fit_supervisor_not_clean_completed_closed_or_wrong_scope")
    log=fit.with_name(fit.name+".supervisor.log")
    need(sha_file(log,MAX_METADATA)==receipt["supervisor_log_sha256"],"fit_supervisor_log_hash_mismatch")
    return receipt


def preflight(paths:EvalPaths,pins:EvalPins):
    need(isinstance(paths,EvalPaths) and isinstance(pins,EvalPins),"explicit_predeclared_eval_paths_and_pins_required")
    pins.validate()
    verify_training_protocol(paths.training_protocol_path,paths.source_root,pins.training_protocol_sha256)
    meta=verify_dataset_metadata(paths,pins)
    fit=ordinary(paths.fit_directory,directory=True)
    out_root=ordinary(Path(paths.source_root)/"artifacts"/"duplex",directory=True)
    need(fit.parent==out_root and fit.name.startswith("native_whole4_localizer_"),"wrong_frozen_fit_output_namespace")
    raw=read_bounded(fit/"frozen_fit_report.json")
    need(digest(raw)==pins.frozen_fit_report_sha256,"frozen_fit_report_external_pin_mismatch")
    report=decode_json(raw)
    receipt=verify_supervisor_receipt(fit,pins)
    frozen=verify_fit_manifest(report,meta,pins,fit)
    attempt=decode_json(read_bounded(fit/"fit_attempt.json"))
    need(attempt.get("schema")==TRAIN_SCHEMA and attempt.get("protocol_sha256")==pins.training_protocol_sha256
         and attempt.get("dataset_provenance")==report["dataset_provenance"]
         and _false_flags(attempt,"complete","heldout_accessed","training_authorized_by_report","runtime_release"),
         "missing_original_fit_attempt_provenance")
    return {"dataset":meta,"fit_report":report,"supervisor_receipt":receipt,"frozen":frozen,"fit_dir":fit,"out_root":out_root}


def describe_preflight(ctx,pins):
    return {"schema":EVAL_SCHEMA,"status":"metadata_preflight_only","external_pins":asdict(pins),
            "heldout_candidate_index_sha256":ctx["dataset"]["heldout_index_sha256"],"heldout_records_committed":24,
            "heldout_files_opened":0,"heldout_accessed":False,"training_admitted":False,"runtime_release":False,
            "primary_arm":PRIMARY_ARM,"supervisor_exact_job_closed":True,
            "frozen":{a:{k:v for k,v in x.items() if k!="gates"} for a,x in ctx["frozen"].items()}}


def write_exclusive(path,obj):
    raw=canonical(obj)+b"\n"
    with Path(path).open("xb") as f:f.write(raw);f.flush();os.fsync(f.fileno())


def reserve_once(ctx,pins,output):
    """No validation frame access is allowed before this durable reservation."""
    base=ordinary(ctx["out_root"],directory=True)
    out=Path(output).absolute()
    need(out.parent==base and out.resolve()==out and out.name.startswith("native_whole4_heldout_")
         and out.name!=RESERVATION_DIR and not out.exists(),"fresh_scoped_heldout_output_required")
    directory=base/RESERVATION_DIR
    directory.mkdir(exist_ok=True);ordinary(directory,directory=True)
    # Key on the heldout corpus, not fit directory/report, so another fit or
    # copied output cannot retry the same validation set.
    path=directory/f'{pins.registry_sha256}_{ctx["dataset"]["heldout_index_sha256"]}.json'
    record={"schema":EVAL_SCHEMA,"state":"attempt_reserved_before_val_file_access","external_pins":asdict(pins),
            "heldout_candidate_index_sha256":ctx["dataset"]["heldout_index_sha256"],"output_name":out.name,
            "training_admitted":False,"runtime_release":False,"automatic_retry":False}
    write_exclusive(path,record)
    out.mkdir(exist_ok=False)
    write_exclusive(out/"heldout_attempt.json",record)
    return out,path


def _val_record_context(meta,assign,shard):
    return (isinstance(meta,dict) and type(meta.get("schema_version")) is int and meta["schema_version"]==3
         and meta.get("run_id")==shard["run_id"] and meta.get("domain")==P2_DOMAIN
         and meta.get("capture_backend")=="owned_hwnd_wgc_createforwindow" and meta.get("input_backend")=="passive_only_no_input"
         and meta.get("helper_sha256")==assign["helper_sha256"] and
             meta.get("coordinate_transform")=={"full_hwnd_size":[960,624],"crop_xyxy":[0,24,960,624],"content_size":[960,600]}
         and meta.get("pair_provenance")=="none_passive_localization"
         and meta.get("causal_transition_pairs")==meta.get("receipt_pairs")==0
         and meta.get("diagnostic_only") is False and meta.get("training_admissible") is False
         and meta.get("shard_assignment")==assign and "diagnostic" not in meta)


def decode_val_record(root,registry,shard,verified,index,pin):
    """Called only after reservation and independent val run audit."""
    need(shard["fold"]==verified["fold"]==index["fold"]=="val"
         and all(verified.get(k)==index[k] for k in INDEX_KEYS),"heldout_reaudited_row_differs_from_frozen_index")
    g=index["generation"];assign=assignment_for(registry,shard,pin);run=ordinary(root/shard["shard_id"],directory=True)
    ref=f"ack_journal/generation-{g:05d}.json"
    need(verified.get("ack_journal_ref")==ref,"heldout_noncanonical_ACK_reference")
    jr=read_bounded(run/ref);need(digest(jr)==index["ack_journal_sha256"],"heldout_ACK_hash_changed")
    journal=decode_json(jr);acc=journal.get("accepted")
    need(_val_record_context(journal,assign,shard) and isinstance(acc,dict)
         and acc.get("shard_assignment")==assign and acc.get("training_admissible") is False
         and acc.get("generation")==g and acc.get("spec")==verified["spec"]==shard["scenes"][g-1]
         and acc.get("frame_ref")==f"frames/generation-{g:05d}.npz"
         and all(acc.get(k)==index[k] for k in ("rgb_sha256","file_sha256","scene_digest"))
         and acc.get("wgc",{}).get("session_id")==index["session_id"],"heldout_ACK_assignment_or_index_mismatch")
    raw=read_bounded(root/index["frame_ref"],MAX_NPZ)
    need(digest(raw)==index["file_sha256"],"heldout_frame_file_hash_changed")
    with np.load(io.BytesIO(raw),allow_pickle=False) as z:
        need(len(z.files)==8 and set(z.files)==set(ARRAY_KEYS)|{"witness_rgb","meta"},"heldout_unexpected_NPZ_inventory")
        m=decode_json(str(z["meta"].item()));oracle=m.get("oracle")
        need(_val_record_context(m,assign,shard) and m.get("generation")==g and m.get("spec")==verified["spec"]
             and isinstance(oracle,dict) and oracle==acc.get("oracle") and
             all(oracle.get(k)==verified["spec"][k] for k in ("scene_id","app","state","page","layout_family","font_family"))
             and m.get("scene_digest")==index["scene_digest"]
             and digest(canonical({"spec":verified["spec"],"oracle":oracle}))==index["scene_digest"]
             and m.get("rgb_sha256")==index["rgb_sha256"] and m.get("wgc")==acc.get("wgc"),
             "heldout_NPZ_exact_assignment_or_oracle_mismatch")
        rgb=z["rgb"];need(rgb.shape==ARENA_SHAPE and rgb.dtype==np.uint8 and np.any(rgb)
            and digest(np.ascontiguousarray(rgb).tobytes())==index["rgb_sha256"],"heldout_RGB_shape_or_hash_mismatch")
        lab=expected_arrays(oracle)
        need([t for t,p in zip(TARGETS,lab["target_present"]) if p]==verified["visible_targets"]
             and set(verified["visible_targets"])==set(verified["valid_boxes"]),"heldout_target_inventory_mismatch")
        for k,v in lab.items():
            x=z[k];need(x.shape==v.shape and x.dtype==v.dtype and np.array_equal(x,v),"heldout_label_mismatch_"+k)
        return (np.ascontiguousarray(rgb).copy(),)+tuple(np.asarray(lab[k]).copy() for k in ARRAY_KEYS[1:])


def verify_val_coverage(rows,coverage,arrays):
    _,present,xy,boxes,fg,state=arrays;present=present.astype(bool)
    pos={t:int(present[:,i].sum()) for i,t in enumerate(TARGETS)}
    need(pos==coverage["present_targets"]==coverage["valid_target_boxes"]
         and {t:N_VAL-p for t,p in pos.items()}==coverage["absent_targets"],"heldout_actual_target_coverage_changed")
    need({t:int((fg==i).sum()) for i,t in enumerate(FOREGROUND_APPS)}==coverage["active_app_counts"]
         and {t:int((state==i).sum()) for i,t in enumerate(STATES)}==coverage["state_counts"],
         "heldout_actual_context_coverage_changed")
    need(len({x["run_id"] for x in rows})==N_RUNS and len({x["spec"]["layout_family"].casefold() for x in rows})==coverage["layout_families"]
         and len({x["spec"]["font_family"].casefold() for x in rows})==coverage["font_families"],"heldout_actual_run_or_family_coverage_changed")


def load_val_after_reservation(paths,pins,ctx,reservation):
    # This function is deliberately unreachable in metadata preflight.
    meta=ctx["dataset"]
    expected=ctx["out_root"]/RESERVATION_DIR/f'{pins.registry_sha256}_{meta["heldout_index_sha256"]}.json'
    need(Path(reservation).absolute()==expected and Path(reservation).is_file(),"heldout_exact_durable_reservation_required")
    marker=decode_json(read_bounded(reservation))
    need(marker.get("state")=="attempt_reserved_before_val_file_access" and marker.get("external_pins")==asdict(pins)
         and marker.get("heldout_candidate_index_sha256")==meta["heldout_index_sha256"],
         "heldout_reservation_identity_mismatch")
    registry=meta["registry"];bundle=meta["bundle"];root=ordinary(paths.data_root,directory=True)
    idx=meta["val_index"];by_shard={s["shard_id"]:[] for s in registry["shards"] if s["fold"]=="val"}
    for x in idx:by_shard[x["shard_id"]].append(x)
    verified_rows=[];samples=[];owners=set();sessions=set()
    for shard in meta["shards"]:
        if shard["fold"]!="val":continue
        verified=verify_p2_shard(root,registry,shard,pins.registry_sha256,paths.helper_path,bundle,paths.source_root,paths.external_plan_root)
        expected=by_shard[shard["shard_id"]]
        need(len(verified)==len(expected)==4,"heldout_val_reaudit_not_complete_whole_run")
        owner=tuple(verified[0]["owner_process"]);session=verified[0]["session_id"]
        need(owner not in owners and session not in sessions and all(tuple(x["owner_process"])==owner and x["session_id"]==session for x in verified),
             "heldout_reused_owner_or_session")
        owners.add(owner);sessions.add(session)
        for row,ix in zip(verified,expected):
            samples.append(decode_val_record(root,registry,shard,row,ix,pins.registry_sha256))
            verified_rows.append(dict(row))
    need(len(samples)==len(verified_rows)==N_VAL and len(owners)==len(sessions)==N_RUNS,"heldout_actual_inventory_not_exact24")
    arrays=tuple(np.stack([x[i] for x in samples]) for i in range(len(ARRAY_KEYS)))
    verify_val_coverage(verified_rows,meta["aggregate"]["coverage"]["val"],arrays)
    return arrays,verified_rows


def _counts(mask,correct,present,inside,arena,err):
    accepted=int(mask.sum());good=int((mask&correct).sum());visible=int(present.sum())
    fp=int((mask&~present).sum());off=int((mask&present&(~inside|~arena)).sum())
    center_miss=int((mask&present&inside&arena&~correct).sum())
    need(accepted==good+fp+off+center_miss,"heldout_localization_count_partition_invalid")
    catastrophic=fp+off
    return {"visible":visible,"accepted":accepted,"accepted_visible":int((mask&present).sum()),
            "strict_correct":good,"strict_precision":ratio(good,accepted),
            "strict_coverage":ratio(good,visible),"detected_visible_coverage":ratio(int((mask&present).sum()),visible),
            "false_positive_absent":fp,"present_off_ROI":off,"present_in_ROI_center_miss":center_miss,
            "off_arena_accepted":int((mask&~arena).sum()),"catastrophic_accepted":catastrophic,
            "false_accepted":accepted-good,"abstained_visible":int((~mask&present).sum()),
            "frame_level_one_sided_95_lower":exact_lower(good,accepted),
            "catastrophic_definition":"absent accepted or visible off-ROI/arena accepted"}


def _error_stats(err,present):
    v=err[present]
    if not len(v):return {"mean_px":None,"median_px":None,"p95_px":None}
    return {"mean_px":float(v.mean()),"median_px":float(np.median(v)),"p95_px":float(np.quantile(v,.95))}


def _support(mask,run_ids):
    return len({rid for rid,yes in zip(run_ids,mask.tolist()) if yes})


def validate_predictions(pred,n):
    shapes={"scores":(n,len(TARGETS)),"margins":(n,len(TARGETS)),"coords":(n,len(TARGETS),2),
            "fg":(n,),"fg_scores":(n,),"fg_margin":(n,),"state":(n,),"state_scores":(n,),"state_margin":(n,)}
    need(isinstance(pred,dict) and set(pred)==set(shapes),"heldout_prediction_inventory_mismatch")
    for key,shape in shapes.items():
        a=np.asarray(pred[key])
        need(a.shape==shape and np.issubdtype(a.dtype,np.number) and np.all(np.isfinite(a)),"heldout_nonfinite_or_wrong_prediction_shape_"+key)
        if key in ("fg","state"):
            lim=len(FOREGROUND_APPS) if key=="fg" else len(STATES)
            need(np.issubdtype(a.dtype,np.integer) and np.all((a>=0)&(a<lim)),"heldout_bad_context_prediction_class")
        else:
            need(np.issubdtype(a.dtype,np.floating),"heldout_nonfloating_score_or_coordinate")
            if key!="coords":need(np.all((a>=0)&(a<=1)),"heldout_score_or_margin_outside_probability_range")
    return {k:np.asarray(v) for k,v in pred.items()}


def _thresholds(gates,section,names):
    # Frozen trainer thresholds are torch float32. Preserve the exact
    # representable probability cutoff rather than moving a borderline score.
    return np.asarray([gates[section][t]["threshold"] if gates[section][t]["enabled"] else DISABLED for t in names],dtype=np.float32)


def score_heldout(pred,present,xy,boxes,fg,state,run_ids,gates):
    """Independent NumPy metric semantics, no calibration or fitting."""
    n=len(present);pred=validate_predictions(pred,n);validate_gate_table(gates)
    present=np.asarray(present);xy=np.asarray(xy);boxes=np.asarray(boxes);fg=np.asarray(fg);state=np.asarray(state)
    need(present.dtype==np.bool_ and present.shape==(n,len(TARGETS)) and xy.shape==(n,len(TARGETS),2)
         and boxes.shape==(n,len(TARGETS),4) and np.all(np.isfinite(xy)) and np.all(np.isfinite(boxes))
         and fg.shape==state.shape==(n,) and np.issubdtype(fg.dtype,np.integer) and np.issubdtype(state.dtype,np.integer)
         and np.all((fg>=0)&(fg<len(FOREGROUND_APPS))) and np.all((state>=0)&(state<len(STATES)))
         and len(run_ids)==n,"heldout_label_shapes_or_run_inventory_invalid")
    coord=pred["coords"].astype(np.float64)
    arena=(coord[...,0]>=0)&(coord[...,0]<ARENA_W)&(coord[...,1]>=0)&(coord[...,1]<ARENA_H)
    size=boxes[...,2:]-boxes[...,:2]
    inside=(coord>=boxes[...,:2]).all(-1)&(coord<=boxes[...,2:]).all(-1)&(size>0).all(-1)
    err=np.linalg.norm(coord-xy,axis=-1)
    tol=np.clip(size.min(-1)*.25,8,24);tol[:,SLIDERS]=8
    correct=present&arena&inside&(err<=tol)
    raw=pred["scores"]>=RAW_THRESHOLD
    ta=arena&(pred["scores"]>=_thresholds(gates,"targets",TARGETS))&(pred["margins"]>=TARGET_MARGIN)
    fa=(pred["fg_scores"]>=_thresholds(gates,"foreground",FOREGROUND_APPS)[pred["fg"]])&(pred["fg_margin"]>=CONTEXT_MARGIN)
    sa=(pred["state_scores"]>=_thresholds(gates,"state",STATES)[pred["state"]])&(pred["state_margin"]>=CONTEXT_MARGIN)
    fgok=pred["fg"]==fg;stok=pred["state"]==state
    joint=ta&fa[:,None]&sa[:,None];both=fgok[:,None]&stok[:,None];jointgood=correct&both
    def target_stats(mask,ix=None):
        if ix is None:return _counts(mask,correct,present,inside,arena,err)
        return _counts(mask[:,ix],correct[:,ix],present[:,ix],inside[:,ix],arena[:,ix],err[:,ix])
    def group(sel):
        p=present[sel];r=raw[sel];a=ta[sel];c=correct[sel];inn=inside[sel];ar=arena[sel];ee=err[sel]
        j=joint[sel];jc=jointgood[sel];b=both[sel];total=int(j.sum());good=int((j&jc).sum())
        catastrophe=int((j&(~p|~inn|~ar|~b)).sum())
        return {"frames":int(np.sum(sel)),"visible_targets":int(p.sum()),"strict_correct_any_score":int(c.sum()),
                "center_error":_error_stats(ee,p),"raw":_counts(r,c,p,inn,ar,ee),"gated":_counts(a,c,p,inn,ar,ee),
                "foreground_raw_accuracy":ratio(int(fgok[sel].sum()),int(np.sum(sel))),
                "state_raw_accuracy":ratio(int(stok[sel].sum()),int(np.sum(sel))),
                "joint":{"accepted":total,"strict_correct_with_context":good,"false_accepted":total-good,
                         "catastrophic_accepted":catastrophe,"strict_precision":ratio(good,total),
                         "strict_coverage":ratio(good,int(p.sum())),"frame_level_one_sided_95_lower":exact_lower(good,total)}}
    def context(names,truth,labels,accept,section,ids):
        k=len(names);raw_conf=np.zeros((k,k),np.int64);gated=np.zeros((k,k+1),np.int64);nlocal=len(truth)
        for t,p,a in zip(truth.tolist(),labels.tolist(),accept.tolist()):
            raw_conf[t,p]+=1;gated[t,p if a else k]+=1
        ok=truth==labels;total=int(accept.sum());good=int((accept&ok).sum())
        classes={}
        for i,name in enumerate(names):
            tr=truth==i;pp=labels==i;ap=accept&pp
            classes[name]={"true_support":int(tr.sum()),"true_runs":_support(tr,ids),
                "raw_true_correct":int((tr&pp).sum()),"gated_true_correct":int((tr&ap).sum()),
                "gated_predicted_accepted":int(ap.sum()),"gated_predicted_false":int((ap&~tr).sum()),
                "gated_true_abstained":int((tr&~accept).sum()),"threshold_enabled":gates[section][name]["enabled"],
                "weak_holdout_support":int(tr.sum())<2 or int((~tr).sum())<2 or _support(tr,ids)<2 or _support(~tr,ids)<2}
        need(int(raw_conf.sum())==int(gated.sum())==nlocal,"heldout_context_confusion_count_invalid")
        return {"classes":list(names),"gated_columns":[*names,"ABSTAIN"],"raw_confusion":raw_conf.tolist(),
                "gated_confusion":gated.tolist(),"raw_accuracy":ratio(int(ok.sum()),nlocal),"gated_accepted":total,
                "gated_correct":good,"gated_false_accepted":total-good,"gated_precision":ratio(good,total),
                "gated_coverage":ratio(total,nlocal),"per_class":classes}
    out=group(np.ones(n,dtype=bool));out["per_run"]={}
    rids=np.asarray(run_ids,dtype=object)
    for rid in dict.fromkeys(run_ids):
        sel=rids==rid;entry=group(sel);ids=[rid]*int(sel.sum())
        entry["foreground"]=context(FOREGROUND_APPS,fg[sel],pred["fg"][sel],fa[sel],"foreground",ids)
        entry["state"]=context(STATES,state[sel],pred["state"][sel],sa[sel],"state",ids)
        entry["per_target"]={}
        for i,name in enumerate(TARGETS):
            entry["per_target"][name]={k:_counts(mask[sel,i],correct[sel,i],present[sel,i],
                    inside[sel,i],arena[sel,i],err[sel,i]) for k,mask in (("raw",raw),("gated",ta))}
        out["per_run"][rid]=entry
    out["per_target"]={}
    for i,t in enumerate(TARGETS):
        p=present[:,i];pr=_support(p,run_ids);nr=_support(~p,run_ids)
        out["per_target"][t]={"visible":int(p.sum()),"absent":int((~p).sum()),"positive_runs":pr,"absent_runs":nr,
            "raw_accepted_runs":_support(raw[:,i],run_ids),"gated_accepted_runs":_support(ta[:,i],run_ids),
            "weak_holdout_support":int(p.sum())<3 or int((~p).sum())<3 or pr<2 or nr<2,
            "threshold_enabled":gates["targets"][t]["enabled"],"raw":target_stats(raw,i),"gated":target_stats(ta,i)}
    out["foreground"]=context(FOREGROUND_APPS,fg,pred["fg"],fa,"foreground",run_ids)
    out["state"]=context(STATES,state,pred["state"],sa,"state",run_ids)
    out["support_caveat"]="Frame-level confidence is descriptive; repeated frames within six runs are not independent deployment evidence."
    out["page_flip_absence_qualification"]=False
    return out


def load_frozen_models(ctx,pins):
    # Pure CPU weights-only load. No val data is available in this function.
    import torch
    from openskydive.duplex.native_whole4_train import load_fixed_synthetic,new_heads
    torch.set_num_threads(1)
    trunk=load_fixed_synthetic().cpu().eval();trunk.requires_grad_(False)
    models={};prov=ctx["fit_report"]["dataset_provenance"]
    for a in ARMS:
        f=ctx["frozen"][a];p=ctx["fit_dir"]/f["frozen_file"];raw=read_bounded(p,MAX_CHECKPOINT)
        need(digest(raw)==f["frozen_sha256"],"frozen_arm_changed_after_preflight")
        cp=torch.load(io.BytesIO(raw),map_location="cpu",weights_only=True)
        meta={"schema":TRAIN_SCHEMA,"arm":a,"primary":a==PRIMARY_ARM,"final_fit_fold":FINAL_FOLD,
              "fit_run_ids":f["fit_run_ids"],"calibration_run_ids":f["calibration_run_ids"],
              "protocol_sha256":pins.training_protocol_sha256,"synthetic_checkpoint_sha256":SYNTHETIC_SHA,
              "dataset_provenance":prov,"calibration_gates":f["gates"],"heldout_accessed":False,
              "refit_after_calibration":False,"causal_verifier_trained":False,"runtime_release":False,"deployment_qualified":False}
        need(isinstance(cp,dict) and set(cp)=={"heads","metadata"} and cp["metadata"]==meta
             and digest(canonical(cp["metadata"]["calibration_gates"]))==f["gate_sha256"],
             "frozen_arm_checkpoint_metadata_or_threshold_hash_mismatch")
        final_raw=read_bounded(ctx["fit_dir"]/f["cv01_step120_file"],MAX_CHECKPOINT)
        need(digest(final_raw)==f["cv01_step120_sha256"],"CV01_step120_checkpoint_changed")
        src=torch.load(io.BytesIO(final_raw),map_location="cpu",weights_only=True)
        src_meta=src.get("metadata",{})
        need(set(src)=={"heads","metadata"} and src_meta.get("schema")==TRAIN_SCHEMA and src_meta.get("arm")==a
             and src_meta.get("fold")==FINAL_FOLD and src_meta.get("step")==120
             and src_meta.get("protocol_sha256")==pins.training_protocol_sha256
             and src_meta.get("schedule_sha256")==f["cv01_schedule_sha256"]
             and src_meta.get("intermediate_not_for_holdout") is True
             and src_meta.get("synthetic_checkpoint_sha256")==SYNTHETIC_SHA
             and _false_flags(src_meta,"runtime_release","causal_verifier_trained"),"wrong_final_fit_step120_source_metadata")
        weights=cp["heads"];other=src["heads"]
        need(isinstance(weights,dict) and set(weights)==set(other) and bool(weights)
             and all(isinstance(v,torch.Tensor) and isinstance(other[k],torch.Tensor) and v.device.type=="cpu"
                     and v.dtype==other[k].dtype and v.shape==other[k].shape and torch.equal(v,other[k])
                     and torch.isfinite(v).all().item() for k,v in weights.items()),
             "frozen_arm_weights_not_exact_CV01_step120_or_nonfinite")
        head=new_heads(trunk,a);head.load_state_dict(weights,strict=True);head.requires_grad_(False);head.eval()
        models[a]=head
    return trunk,models


def predict_both_cpu(trunk,models,rgb):
    import torch
    from openskydive.duplex.native_whole4_train import decode_output
    need(rgb.shape==(N_VAL,*ARENA_SHAPE) and rgb.dtype==np.uint8,"heldout_RGB_inventory_not_exact24")
    result={a:{} for a in ARMS}
    with torch.inference_mode():
        for batch in torch.from_numpy(np.ascontiguousarray(rgb).copy()).split(2):
            features=trunk.extract_features(batch)
            need(features.device.type=="cpu" and torch.isfinite(features).all().item(),"heldout_nonfinite_or_nonCPU_features")
            for a in ARMS:
                parsed=decode_output(models[a](features))
                for k,v in parsed.items():
                    need(v.device.type=="cpu" and torch.isfinite(v).all().item(),"heldout_nonfinite_or_nonCPU_prediction")
                    result[a].setdefault(k,[]).append(v.numpy().copy())
    return {a:{k:np.concatenate(v,axis=0) for k,v in pred.items()} for a,pred in result.items()}


def run_once(paths,pins,output,*,execute=False):
    ctx=preflight(paths,pins)
    if execute is not True:return describe_preflight(ctx,pins)
    # Models/metadata first; no heldout file reads before durable reservation.
    trunk,heads=load_frozen_models(ctx,pins)
    out,reservation=reserve_once(ctx,pins,output)
    arrays,rows=load_val_after_reservation(paths,pins,ctx,reservation)
    predictions=predict_both_cpu(trunk,heads,arrays[0])
    metrics={a:score_heldout(predictions[a],*arrays[1:],[r["run_id"] for r in rows],ctx["frozen"][a]["gates"]) for a in ARMS}
    report={"schema":EVAL_SCHEMA,"complete":True,"external_pins":asdict(pins),
            "heldout_candidate_index_sha256":ctx["dataset"]["heldout_index_sha256"],"heldout_records_evaluated":24,
            "heldout_run_ids":list(dict.fromkeys(r["run_id"] for r in rows)),"unique_holdout_RGB":24,
            "frozen":{a:{k:v for k,v in x.items() if k!="gates"} for a,x in ctx["frozen"].items()},
            "supervisor_exact_job_closed":True,"primary_arm":PRIMARY_ARM,"control_arm":"reinit_heads","metrics":metrics,
            "inference_device":"cpu","both_arms_same_frozen_features":True,"photometric_augmentation":False,
            "fit_or_calibration_on_heldout":False,"heldout_used_for_model_or_threshold_selection":False,
            "training_admitted":False,"causal_verifier_trained":False,"runtime_release":False,"deployment_qualified":False,
            "scope":"One-time descriptive passive localization research. No causal/effect/GUI performance claim or release; no arm chosen from val results."}
    write_exclusive(out/"heldout_metrics.json",report)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("data-root","registry","source-bundle","helper-binary","source-root","external-plan-root",
                 "aggregate-report","training-protocol","fit-directory"):
        p.add_argument("--"+name,type=Path,required=True)
    for name in ("registry","source-bundle","helper","group-plan","aggregate-report","training-protocol",
                 "frozen-fit-report","supervisor-receipt","evaluator-policy","evaluator-source"):
        p.add_argument("--expected-"+name+"-sha256",required=True)
    p.add_argument("--output",type=Path)
    p.add_argument("--execute-heldout",action="store_true",help="Separate explicit heldout evaluation authorization; one attempt only")
    a=p.parse_args()
    paths=EvalPaths(a.data_root,a.registry,a.source_bundle,a.helper_binary,a.source_root,a.external_plan_root,
                    a.aggregate_report,a.training_protocol,a.fit_directory)
    pins=EvalPins(a.expected_registry_sha256,a.expected_source_bundle_sha256,a.expected_helper_sha256,
                 a.expected_group_plan_sha256,a.expected_aggregate_report_sha256,a.expected_training_protocol_sha256,
                 a.expected_frozen_fit_report_sha256,a.expected_supervisor_receipt_sha256,
                 a.expected_evaluator_policy_sha256,a.expected_evaluator_source_sha256)
    if a.execute_heldout and a.output is None:p.error("--execute-heldout requires a fresh --output")
    try:
        report=run_once(paths,pins,a.output,execute=a.execute_heldout)
        if a.execute_heldout:
            summary={k:report[k] for k in ("schema","complete","heldout_records_evaluated","heldout_run_ids","primary_arm",
                      "inference_device","training_admitted","runtime_release","deployment_qualified","scope")}
            summary["report_path"]=str(Path(a.output)/"heldout_metrics.json")
            summary["pooled_modes"]={arm:{k:report["metrics"][arm][k] for k in ("raw","gated","joint")} for arm in ARMS}
            print(json.dumps(summary,indent=2,allow_nan=False))
        else:print(json.dumps(report,indent=2,allow_nan=False))
        return 0
    except (ValueError,RuntimeError,TypeError,KeyError,AttributeError,OSError,EOFError) as exc:
        print(json.dumps({"schema":EVAL_SCHEMA,"complete":False,"error":str(exc),"automatic_retry":False,
                          "runtime_release":False,"training_admitted":False}))
        return 1


if __name__=="__main__":
    raise SystemExit(main())
