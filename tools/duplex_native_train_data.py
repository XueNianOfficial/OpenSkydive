"""Train-only reader for the separately audited schema-3 native WGC corpus.

No model, torch, UI, GPU, data collection, or holdout access. The independent
complete aggregate report is an externally pinned prerequisite, not training
authorization. The reader re-audits each training run and verifies the exact
bytes it decodes. The six held-out validation run directories are never read.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import stat
import sys

import numpy as np

_TOOLS=Path(__file__).resolve().parent
sys.path[:0]=[str(_TOOLS.parent),str(_TOOLS)]
from openskydive.duplex import ARENA_SHAPE, FOREGROUND_APPS, STATES, TARGETS
from duplex_passive_audit import canonical, digest, expected_arrays
from duplex_shard_audit import (BACKEND, INPUT_BACKEND, P2_DOMAIN, P2_SCHEMA,
    assignment_for, registry_digest, validate_registry, verify_p2_shard)
from duplex_p2_shard_bind import verify_helper_binary, verify_source_bundle
from duplex_wgc_p2_acquisition_audit import verify_reviewed_draft, TRANSFORM, NAMESPACE
from duplex_shard_plan import _as_spec, expected_oracle

GROUP_PLAN_SCHEMA="duplex_native_whole4_train_group_cv_v1"
PROVENANCE_SCHEMA="duplex_native_whole4_train_only_data_v1"
N_SHARDS=12
N_TRAIN=24
N_TOTAL=48
ARRAY_KEYS=("rgb","target_present","target_xy","target_boxes","foreground_idx","state_idx")
INDEX_KEYS=("shard_id","run_id","session_id","fold","generation","frame_ref",
            "rgb_sha256","file_sha256","ack_journal_sha256","scene_digest")
MAX_METADATA=4_000_000
MAX_NPZ=32_000_000


class DatasetRejected(ValueError):
    pass


def need(ok,reason):
    if not ok:raise DatasetRejected(reason)


def _sha(x,n=64):
    return isinstance(x,str) and len(x)==n and all(k in "0123456789abcdef" for k in x)


def _integer(x,value):
    return type(x) is int and x==value


def _pairs(pairs):
    obj={}
    for key,value in pairs:
        need(key not in obj,"duplicate_json_key")
        obj[key]=value
    return obj


def _bad_constant(_):
    raise DatasetRejected("nonfinite_json_constant")


def _json(raw):
    return json.loads(raw,object_pairs_hook=_pairs,parse_constant=_bad_constant)


def _ordinary(path,*,directory=False):
    p=Path(path).absolute(); m=p.lstat()
    need(p.resolve()==p and not p.is_symlink()
         and not (getattr(m,"st_file_attributes",0)&getattr(stat,"FILE_ATTRIBUTE_REPARSE_POINT",0))
         and (stat.S_ISDIR(m.st_mode) if directory else stat.S_ISREG(m.st_mode)),
         "nonordinary_path_or_link")
    return p


def _read(path,cap=MAX_METADATA):
    p=_ordinary(path)
    with p.open("rb") as f:raw=f.read(cap+1)
    need(len(raw)<=cap,"oversized_dataset_record")
    return raw


def _canonical_file(path):
    raw=_read(path); obj=_json(raw)
    need(raw==canonical(obj)+b"\n","noncanonical_preregistered_file")
    return obj


@dataclass(frozen=True)
class DatasetPins:
    registry_sha256:str
    source_bundle_sha256:str
    helper_sha256:str
    aggregate_report_sha256:str # SHA256 of exact independent report file bytes
    group_plan_sha256:str       # SHA256 of canonical prospective group plan

    def __post_init__(self):
        need(all(_sha(v) for v in vars(self).values()),"external_dataset_pins_required")


@dataclass(frozen=True)
class DatasetPaths:
    data_root:Path
    registry_path:Path
    source_bundle_path:Path
    helper_path:Path
    source_root:Path
    external_plan_root:Path
    aggregate_report_path:Path


@dataclass(frozen=True)
class GroupFold:
    fold_id:str
    fit_indices:tuple[int,...]
    dev_indices:tuple[int,...]
    fit_run_ids:tuple[str,...]
    dev_run_ids:tuple[str,...]


@dataclass(frozen=True)
class TrainOnlyDataset:
    # Read-only independent copies; no validation arrays or sample descriptors.
    arrays:tuple[np.ndarray,...]
    rows:tuple[dict,...]
    folds:tuple[GroupFold,...]
    provenance:dict


def _count(rows):
    """Only TRAIN rows, labels already verified or explicitly predicted."""
    fs=list(rows); n=len(fs)
    pos=Counter(t for r in fs for t in r["visible_targets"])
    apps=Counter(r["spec"]["app"] for r in fs); states=Counter(r["spec"]["state"] for r in fs)
    return {
        "records":n,"runs":len({r["run_id"] for r in fs}),
        "target_positive":{t:pos[t] for t in TARGETS},
        "target_negative":{t:n-pos[t] for t in TARGETS},
        "target_positive_runs":{t:len({r["run_id"] for r in fs if t in r["visible_targets"]}) for t in TARGETS},
        "target_negative_runs":{t:len({r["run_id"] for r in fs if t not in r["visible_targets"]}) for t in TARGETS},
        "foreground":{t:apps[t] for t in FOREGROUND_APPS},
        "foreground_runs":{t:len({r["run_id"] for r in fs if r["spec"]["app"]==t}) for t in FOREGROUND_APPS},
        "state":{t:states[t] for t in STATES},
        "state_runs":{t:len({r["run_id"] for r in fs if r["spec"]["state"]==t}) for t in STATES},
    }


def _deficits(c,*,pooled=False):
    # Each CV fit complement must support every class. Individual dev pairs
    # may lack foreground/state classes; pooled OOF is required for those.
    # A renderer with always-present page_flip cannot qualify its absence.
    positive=3 if pooled else 1
    negative=3 if pooled else 1
    appstate=2 if pooled else 1
    group_support=2 if pooled else 1
    return {
        "target_positive":[t for t in TARGETS if c["target_positive"][t]<positive
                           or c["target_positive_runs"][t]<group_support],
        "target_negative":[t for t in TARGETS if t!="page_flip" and
                           (c["target_negative"][t]<negative or c["target_negative_runs"][t]<group_support)],
        "foreground":[t for t in FOREGROUND_APPS if c["foreground"][t]<appstate
                      or c["foreground_runs"][t]<group_support],
        "state":[t for t in STATES if c["state"][t]<appstate
                 or c["state_runs"][t]<group_support],
    }


def _planned_train_rows(shards):
    return [{"shard_id":s["shard_id"],"run_id":s["run_id"],"generation":i,
             "spec":spec,"visible_targets":[x.name for x in expected_oracle(_as_spec(spec)).targets]}
            for s in shards if s["fold"]=="train"
            for i,spec in enumerate(s["scenes"],1)]


def prospective_group_plan(registry,expected_registry_sha):
    """Deterministic predeclaration from *scene design* only, no frame reads.

    Sorted train shard IDs, paired consecutively, no performance-based
    selection. Every train row is out-of-fold once; no val groups in plan.
    """
    need(isinstance(registry,dict) and registry.get("schema")==P2_SCHEMA,
         "legacy_or_nonacquisition_registry")
    shards=validate_registry(registry,expected_registry_sha,registry.get("helper_sha256"),
                              registry.get("source_bundle_sha256"))
    train=sorted((s for s in shards if s["fold"]=="train"),key=lambda x:x["shard_id"])
    need(len(train)==6 and all(len(s["scenes"])==4 for s in train),
         "six_complete_train_run_designs_required")
    rows=_planned_train_rows(train)
    all_counts=_count(rows)
    need(not any(_deficits(all_counts,pooled=True).values()),"prospective_train_pooled_missing_class")
    groups=[]
    all_runs=tuple(s["run_id"] for s in train)
    for i in range(3):
        dev=train[i*2:i*2+2]; dev_ids=tuple(s["run_id"] for s in dev)
        fit=tuple(k for k in all_runs if k not in dev_ids)
        fc=_count(r for r in rows if r["run_id"] in fit)
        dc=_count(r for r in rows if r["run_id"] in dev_ids)
        need(fc["records"]==16 and fc["runs"]==4 and dc["records"]==8 and dc["runs"]==2,
             "prospective_fit_dev_group_inventory_invalid")
        need(not any(_deficits(fc).values()),"prospective_fit_complement_missing_class")
        groups.append({"fold_id":f"cv{i+1:02d}","fit_run_ids":list(fit),
                       "dev_run_ids":list(dev_ids),
                       "fit_planned_coverage":fc,"dev_planned_coverage":dc,
                       "dev_planned_missing_class":_deficits(dc)})
    return {"schema":GROUP_PLAN_SCHEMA,"registry_sha256":expected_registry_sha,
            "policy":"lexical_train_shard_id_consecutive_pairs_no_results",
            "scope":"train-only grouped research CV; no val access or training permission",
            "train_run_ids":list(all_runs),"folds":groups,"train_pooled_planned_coverage":all_counts,
            "pooled_oof_required_for_sparse_class_analysis":True,
            "page_flip_absence_qualification":False,"training_authorized":False,
            "validation_used":False}


def group_plan_digest(plan):
    return digest(canonical(plan))


def _report_fold_coverage(coverage,limits):
    need(isinstance(coverage,dict) and set(coverage)=={"train","val"},
         "aggregate_missing_fold_coverage")
    for cov in coverage.values():
        need(isinstance(cov,dict) and cov.get("meets_candidate_floor") is True
             and _integer(cov.get("unique_records"),24) and _integer(cov.get("runs"),6)
             and cov.get("problems")==[] and all(cov.get(k)==[] for k in (
                 "undercovered_apps","undercovered_states","undercovered_target_positives",
                 "undercovered_target_negatives")),"aggregate_incomplete_fold_coverage")
        for key,n in (("layout_families",limits["min_layout_families_per_fold"]),
                      ("font_families",limits["min_font_families_per_fold"])):
            need(type(cov.get(key)) is int and cov[key]>=n,"aggregate_fold_family_coverage_missing")
        pos,box,neg=(cov.get(k) for k in ("present_targets","valid_target_boxes","absent_targets"))
        need(all(isinstance(x,dict) and set(x)==set(TARGETS) for x in (pos,box,neg)),
             "aggregate_target_vocabulary_mismatch")
        for t in TARGETS:
            need(all(type(y[t]) is int and 0<=y[t]<=24 for y in (pos,box,neg))
                 and box[t]==pos[t] and pos[t]+neg[t]==24
                 and pos[t]>=limits["min_target_positives_per_fold"]
                 and (t=="page_flip" or neg[t]>=limits["min_target_negatives_per_fold"]),
                 "aggregate_target_coverage_missing")
        for key,classes,min_key in (("active_app_counts",FOREGROUND_APPS,"min_app_examples_per_fold"),
                                    ("state_counts",STATES,"min_state_examples_per_fold")):
            d=cov.get(key)
            need(isinstance(d,dict) and set(d)==set(classes)
                 and all(type(v) is int and limits[min_key]<=v<=24 for v in d.values())
                 and sum(d.values())==24,"aggregate_app_state_coverage_missing")


def _validate_aggregate(report,registry,shards,pins):
    # The independent aggregate must be complete, candidate-only, and exact.
    # This examines heldout *hash inventory metadata* only, never heldout files.
    need(isinstance(report,dict) and report.get("registry_sha256")==pins.registry_sha256
         and report.get("source_bundle_sha256")==pins.source_bundle_sha256
         and report.get("helper_sha256")==pins.helper_sha256
         and report.get("domain")==P2_DOMAIN and report.get("backend")==BACKEND
         and report.get("protocol")=="p2_schema3_acquisition_complete_only"
         and report.get("actual_target_coverage_scope")=="all_36_classes",
         "aggregate_domain_protocol_or_pins_mismatch")
    need(all(report.get(k) is True for k in ("all_preregistered_runs_integrity_pass",
              "run_disjoint_folds_within_same_renderer_source","candidate_coverage_met"))
         and report.get("faults")=={} and report.get("training_admitted") is False
         and all(_integer(report.get(k),v) for k,v in (
             ("preregistered_runs",12),("verified_complete_runs",12),
             ("verified_records_before_global_gate",48),("candidate_index_records",48),
             ("visual_training_eligible_records",0),("causal_action_pairs",0),("causal_receipt_pairs",0))),
         "aggregate_not_complete_candidate_only")
    run_inventory=[{"shard_id":s["shard_id"],"fold":s["fold"],"verified":True,"records":4} for s in shards]
    need(report.get("runs")==run_inventory,"aggregate_run_inventory_mismatch")
    _report_fold_coverage(report.get("coverage"),registry["coverage_policy"])
    index=report.get("candidate_index")
    need(isinstance(index,list) and len(index)==N_TOTAL,"aggregate_index_not_exact48")
    expected=[(s,g) for s in shards for g in range(1,5)]
    sessions={}; row_hashes={k:set() for k in INDEX_KEYS[-4:]}
    train_index=[]; holdout_index=[]
    for row,(s,g) in zip(index,expected):
        need(isinstance(row,dict) and set(row)==set(INDEX_KEYS)
             and row["shard_id"]==s["shard_id"] and row["run_id"]==s["run_id"]
             and row["fold"]==s["fold"] and _integer(row["generation"],g)
             and row["frame_ref"]==f'{s["shard_id"]}/frames/generation-{g:05d}.npz'
             and _sha(row["session_id"],32),"aggregate_index_row_identity_mismatch")
        for k,seen in row_hashes.items():
            need(_sha(row[k]) and row[k] not in seen,"aggregate_index_hash_duplicate_or_invalid_"+k)
            seen.add(row[k])
        old=sessions.setdefault(s["run_id"],row["session_id"])
        need(old==row["session_id"],"aggregate_index_run_session_changed")
        (train_index if row["fold"]=="train" else holdout_index).append(row)
    need(len(set(sessions.values()))==12 and len(train_index)==len(holdout_index)==24,
         "aggregate_index_run_or_fold_isolation_mismatch")
    # Opaque held-out commitment only, no per-sample information leaves loader.
    return train_index,digest(canonical(holdout_index))


def _compare_train_coverage(rows,cov):
    c=_count(rows)
    need(c["records"]==24 and c["runs"]==6
         and c["target_positive"]==cov["present_targets"]
         and c["target_positive"]==cov["valid_target_boxes"]
         and c["target_negative"]==cov["absent_targets"]
         and c["foreground"]==cov["active_app_counts"] and c["state"]==cov["state_counts"]
         and len({r["spec"]["layout_family"].casefold() for r in rows})==cov["layout_families"]
         and len({r["spec"]["font_family"].casefold() for r in rows})==cov["font_families"],
         "reverified_train_coverage_differs_from_aggregate")
    need(not any(_deficits(c,pooled=True).values()),"actual_train_pooled_missing_class")
    return c


def _record_context(meta,assign,shard):
    return (isinstance(meta,dict) and _integer(meta.get("schema_version"),3)
         and meta.get("run_id")==shard["run_id"] and meta.get("domain")==P2_DOMAIN
         and meta.get("capture_backend")==BACKEND and meta.get("input_backend")==INPUT_BACKEND
         and meta.get("helper_sha256")==assign["helper_sha256"] and meta.get("coordinate_transform")==TRANSFORM
         and meta.get("pair_provenance")=="none_passive_localization"
         and _integer(meta.get("causal_transition_pairs"),0) and _integer(meta.get("receipt_pairs"),0)
         and meta.get("diagnostic_only") is False and meta.get("training_admissible") is False
         and meta.get("shard_assignment")==assign and "diagnostic" not in meta)


def _decode_train_record(root,registry,shard,row,index,pin):
    # Called only after train-run independent audit. Rehash the exact bytes
    # loaded rather than trusting a previous stat/check; no witness as input.
    need(shard["fold"]==row["fold"]==index["fold"]=="train"
         and all(row.get(k)==index[k] for k in INDEX_KEYS),
         "reverified_train_row_differs_from_candidate_index")
    g=index["generation"]; assign=assignment_for(registry,shard,pin)
    runpath=_ordinary(root/shard["shard_id"],directory=True)
    journal_ref=f"ack_journal/generation-{g:05d}.json"
    need(row.get("ack_journal_ref")==journal_ref,"noncanonical_train_ack_reference")
    jbytes=_read(runpath/journal_ref)
    need(digest(jbytes)==index["ack_journal_sha256"],"train_ack_journal_hash_changed")
    j=_json(jbytes); acc=j.get("accepted")
    need(_record_context(j,assign,shard) and isinstance(acc,dict)
         and acc.get("shard_assignment")==assign and acc.get("training_admissible") is False
         and _integer(acc.get("generation"),g) and acc.get("spec")==row["spec"]
         and acc.get("frame_ref")==f"frames/generation-{g:05d}.npz"
         and all(acc.get(k)==index[k] for k in ("rgb_sha256","file_sha256","scene_digest"))
         and acc.get("wgc",{}).get("session_id")==index["session_id"],
         "train_ack_assignment_or_candidate_hash_mismatch")
    frame_raw=_read(root/index["frame_ref"],MAX_NPZ)
    need(digest(frame_raw)==index["file_sha256"],"train_npz_file_hash_changed")
    with np.load(io.BytesIO(frame_raw),allow_pickle=False) as data:
        need(len(data.files)==8 and set(data.files)==set(ARRAY_KEYS)|{"witness_rgb","meta"},
             "unexpected_train_npz_inventory")
        m=_json(str(data["meta"].item()))
        oracle=m.get("oracle")
        need(_record_context(m,assign,shard) and _integer(m.get("generation"),g)
             and m.get("spec")==row["spec"]==shard["scenes"][g-1]
             and isinstance(oracle,dict) and oracle==acc.get("oracle")
             and all(oracle.get(k)==row["spec"][k] for k in (
                 "scene_id","app","state","page","layout_family","font_family"))
             and m.get("scene_digest")==index["scene_digest"]
             and digest(canonical({"spec":row["spec"],"oracle":oracle}))==index["scene_digest"]
             and m.get("rgb_sha256")==index["rgb_sha256"]
             and m.get("wgc")==acc.get("wgc"),"train_npz_assignment_or_scene_mismatch")
        rgb=data["rgb"]
        need(rgb.dtype==np.uint8 and rgb.shape==ARENA_SHAPE and np.any(rgb)
             and digest(np.ascontiguousarray(rgb).tobytes())==index["rgb_sha256"],
             "train_rgb_hash_or_shape_mismatch")
        lab=expected_arrays(oracle)
        need([t for t,p in zip(TARGETS,lab["target_present"]) if p]==row["visible_targets"]
             and set(row["visible_targets"])==set(row["valid_boxes"]),
             "train_label_inventory_differs_from_independent_audit")
        for k,x in lab.items():
            a=data[k]
            need(a.dtype==x.dtype and a.shape==x.shape and np.array_equal(a,x),
                 "train_label_differs_from_exact_oracle_"+k)
        # The header witness and metadata are never fed to the model.
        return (np.ascontiguousarray(rgb).copy(),)+tuple(np.asarray(lab[k]).copy() for k in ARRAY_KEYS[1:])


def _actual_folds(rows,plan):
    folds=[]; coverage=[]; all_dev=[]
    for fold in plan["folds"]:
        fit_runs=tuple(fold["fit_run_ids"]); dev_runs=tuple(fold["dev_run_ids"])
        fit=tuple(i for i,r in enumerate(rows) if r["run_id"] in fit_runs)
        dev=tuple(i for i,r in enumerate(rows) if r["run_id"] in dev_runs)
        fc=_count(rows[i] for i in fit); dc=_count(rows[i] for i in dev)
        need(len(fit)==16 and len(dev)==8 and fc["runs"]==4 and dc["runs"]==2
             and not set(fit)&set(dev) and set(fit)|set(dev)==set(range(24)),
             "actual_group_indices_overlap_or_missing")
        need(not any(_deficits(fc).values()),"actual_fit_complement_missing_class_"+fold["fold_id"])
        all_dev.extend(dev)
        folds.append(GroupFold(fold["fold_id"],fit,dev,fit_runs,dev_runs))
        coverage.append({"fold_id":fold["fold_id"],"fit_coverage":fc,"dev_coverage":dc,
                         "dev_missing_class":_deficits(dc),
                         "per_dev_missing_class_must_abstain":True})
    need(sorted(all_dev)==list(range(24)),"out_of_fold_training_row_not_exactly_once")
    return tuple(folds),coverage


def load_train_only(paths:DatasetPaths,pins:DatasetPins)->TrainOnlyDataset:
    """Validate candidate evidence, return only 24 train arrays and groups.

    Does not open, stat, re-audit, decode, or expose any validation-run file.
    The separately executed independent aggregate auditor was responsible for
    whole-corpus integrity. An external report SHA binds that result. It is
    not a signature and not an authorization to train.
    """
    need(isinstance(paths,DatasetPaths) and isinstance(pins,DatasetPins),
         "explicit_dataset_paths_and_external_pins_required")
    registry=_canonical_file(paths.registry_path); bundle=_canonical_file(paths.source_bundle_path)
    need(registry.get("schema")==P2_SCHEMA and registry.get("domain")==P2_DOMAIN,
         "legacy_diagnostic_or_foreign_dataset")
    shards=validate_registry(registry,pins.registry_sha256,pins.helper_sha256,pins.source_bundle_sha256)
    source=_ordinary(paths.source_root,directory=True)
    helper=verify_helper_binary(_ordinary(paths.helper_path),pins.helper_sha256)
    verify_source_bundle(source,bundle,pins.source_bundle_sha256)
    verify_reviewed_draft(registry,source)
    plan=prospective_group_plan(registry,pins.registry_sha256)
    need(group_plan_digest(plan)==pins.group_plan_sha256,"prospective_group_plan_pin_mismatch")
    raw_report=_read(paths.aggregate_report_path)
    need(digest(raw_report)==pins.aggregate_report_sha256,"aggregate_report_external_pin_mismatch")
    report=_json(raw_report)
    index,holdout_sha=_validate_aggregate(report,registry,shards,pins)
    root=_ordinary(paths.data_root,directory=True)
    need(root.name==registry["registry_id"] and root.parent.name==NAMESPACE,
         "wrong_schema3_whole_run_artifact_namespace")
    external=_ordinary(paths.external_plan_root,directory=True)
    train_shards=[s for s in shards if s["fold"]=="train"]
    rows=[]; samples=[]; owners=set()
    by_shard={s["shard_id"]:[] for s in train_shards}
    for r in index:by_shard[r["shard_id"]].append(r)
    for shard in train_shards:
        expected=by_shard[shard["shard_id"]]
        verified=verify_p2_shard(root,registry,shard,pins.registry_sha256,helper,bundle,source,external)
        need(len(verified)==len(expected)==4,"train_reaudit_not_complete_whole_run")
        owner=tuple(verified[0]["owner_process"])
        need(owner not in owners and all(tuple(r["owner_process"])==owner for r in verified),
             "train_owner_identity_reused")
        owners.add(owner)
        for row,ix in zip(verified,expected):
            sample=_decode_train_record(root,registry,shard,row,ix,pins.registry_sha256)
            samples.append(sample); rows.append(dict(row))
    need(len(rows)==len(samples)==24 and len(owners)==6,"train_inventory_not_exact24")
    actual=_compare_train_coverage(rows,report["coverage"]["train"])
    folds,actual_group_coverage=_actual_folds(rows,plan)
    arrays=tuple(np.stack([r[i] for r in samples]) for i in range(len(ARRAY_KEYS)))
    for a in arrays:a.setflags(write=False)
    provenance={"schema":PROVENANCE_SCHEMA,"registry_sha256":pins.registry_sha256,
                "source_bundle_sha256":pins.source_bundle_sha256,"helper_sha256":pins.helper_sha256,
                "aggregate_report_sha256":pins.aggregate_report_sha256,"group_plan_sha256":pins.group_plan_sha256,
                "train_candidate_index_sha256":digest(canonical(index)),
                "heldout_candidate_index_sha256":holdout_sha,"heldout_records_committed":24,
                "heldout_accessed":False,"heldout_files_opened":0,"heldout_used_for_selection":False,
                "train_records":24,"train_runs":6,"train_coverage":actual,
                "actual_group_coverage":actual_group_coverage,
                "group_plan":plan,"page_flip_absence_qualification":False,
                "passive_localization_only":True,"causal_action_pairs":0,"causal_receipt_pairs":0,
                "training_authorized":False}
    return TrainOnlyDataset(arrays,tuple(rows),folds,provenance)
