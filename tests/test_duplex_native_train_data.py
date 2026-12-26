"""Synthetic CPU-only contracts for native whole4 training loader.

The independent per-run audit itself already has full-path P2 protocol tests.
Here its output boundary is mocked; actual NPZ and ACK bytes are verified by
the reader. Validation pixel directories deliberately DO NOT EXIST.
"""
from copy import deepcopy
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
import json
import sys

import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools")]
import duplex_native_train_data as d
import duplex_p2_shard_bind as bind
import duplex_shard_audit as agg
import duplex_wgc_p2_acquisition_audit as aq
from duplex_passive_audit import canonical,digest,expected_arrays
from duplex_shard_plan import History,make_draft,expected_oracle,_as_spec


def write(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_bytes(canonical(obj)+b"\n")


def read(path):
    return json.loads(path.read_bytes())


def source_fixture(tmp_path,monkeypatch):
    source=tmp_path/"source";source.mkdir()
    for i,ref in enumerate(bind.SOURCE_FILES):
        path=source/ref;path.parent.mkdir(parents=True,exist_ok=True)
        path.write_bytes(f"CPU ONLY SOURCE FIXTURE {i}".encode())
    bundle=bind.source_bundle_candidate(source); source_sha=bind.source_bundle_digest(bundle)
    helper=tmp_path/"openskydive_wgc_owned.exe";helper.write_bytes(b"fake nonexecutable fixture")
    helper_sha=digest(helper.read_bytes());monkeypatch.setattr(bind,"P2_HELPER_SHA256",helper_sha)
    historical=History((),set(),set(),set(),set(),set(),())
    draft=make_draft(ROOT,"cpu-native-loader",660100,760100,historical)
    registry,pin,_=bind.derive_p2_registry(ROOT,draft,draft["draft_template_sha256"],helper_sha,source_sha,history=historical)
    reviewed={**draft,"history":{"seed_ranges":[list(x) for x in aq.HISTORICAL_SEED_RANGES]}}
    p=source/aq.DRAFT_PATH;write(p,reviewed)
    monkeypatch.setattr(aq,"DRAFT_RAW_SHA256",digest(p.read_bytes()))
    monkeypatch.setattr(aq,"DRAFT_TEMPLATE_SHA256",digest(canonical(draft["registry_template"])))
    return source,helper,bundle,registry,pin


def synthetic_inventory(tmp_path,registry,pin):
    root=tmp_path/aq.NAMESPACE/registry["registry_id"];root.mkdir(parents=True)
    rows=[];by={}
    for run_no,s in enumerate(registry["shards"],1):
        shard_dir=root/s["shard_id"]
        # No validation file is created or read by the training fixture.
        if s["fold"]=="train":
            (shard_dir/"frames").mkdir(parents=True);(shard_dir/"ack_journal").mkdir()
        assign=agg.assignment_for(registry,s,pin);session=f"{run_no:032x}"
        ctx={"schema_version":3,"run_id":s["run_id"],"domain":aq.DOMAIN,
             "capture_backend":aq.BACKEND,"input_backend":aq.INPUT_BACKEND,"coordinate_transform":aq.TRANSFORM,
             "helper_sha256":assign["helper_sha256"],"pair_provenance":"none_passive_localization",
             "causal_transition_pairs":0,"receipt_pairs":0,"diagnostic_only":False,
             "training_admissible":False,"shard_assignment":assign}
        sr=[]
        for g,spec in enumerate(s["scenes"],1):
            oracle=json.loads(canonical(asdict(expected_oracle(_as_spec(spec)))))
            names=[o["name"] for o in oracle["targets"]]
            scene_sha=digest(canonical({"spec":spec,"oracle":oracle}))
            rgb=np.full((600,960,3),run_no*12+g,np.uint8)
            rgb[10:20,15:25]=g
            rgb_sha=digest(rgb.tobytes())
            local=f"frames/generation-{g:05d}.npz";jp=f"ack_journal/generation-{g:05d}.json"
            wgc={"session_id":session}
            meta={**ctx,"generation":g,"spec":spec,"oracle":oracle,"scene_digest":scene_sha,
                  "rgb_sha256":rgb_sha,"wgc":wgc}
            if s["fold"]=="train":
                path=shard_dir/local
                np.savez_compressed(path,rgb=rgb,witness_rgb=np.zeros((24,960,3),dtype=np.uint8),
                                    meta=np.asarray(json.dumps(meta)),**expected_arrays(oracle))
                file_sha=digest(path.read_bytes())
                accepted={"generation":g,"spec":spec,"oracle":oracle,"rgb_sha256":rgb_sha,
                    "file_sha256":file_sha,"scene_digest":scene_sha,"frame_ref":local,"wgc":wgc,
                    "shard_assignment":assign,"training_admissible":False}
                write(shard_dir/jp,{**ctx,"accepted":accepted});journal_sha=digest((shard_dir/jp).read_bytes())
            else:
                # Offline independent aggregate report attestation fixture only.
                file_sha=digest(f"synthetic-heldout-file-{run_no}-{g}".encode())
                journal_sha=digest(f"synthetic-heldout-ack-{run_no}-{g}".encode())
            row={"shard_id":s["shard_id"],"run_id":s["run_id"],"session_id":session,
                 "owner_process":(run_no,1000+run_no),"fold":s["fold"],"generation":g,"spec":spec,
                 "visible_targets":names,"valid_boxes":names,"rgb_sha256":rgb_sha,"file_sha256":file_sha,
                 "ack_journal_sha256":journal_sha,"scene_digest":scene_sha,
                 "frame_ref":f'{s["shard_id"]}/{local}',"ack_journal_ref":jp}
            sr.append(row);rows.append(row)
        by[s["shard_id"]]=sr
    return root,rows,by


def aggregate_fixture(registry,pin,rows):
    coverage=agg.assess_coverage(rows,registry["coverage_policy"],all_targets=True)
    assert all(x["meets_candidate_floor"] for x in coverage.values())
    return {"registry_sha256":pin,"source_bundle_sha256":registry["source_bundle_sha256"],
            "helper_sha256":registry["helper_sha256"],"domain":aq.DOMAIN,"backend":aq.BACKEND,
            "protocol":"p2_schema3_acquisition_complete_only","actual_target_coverage_scope":"all_36_classes",
            "all_preregistered_runs_integrity_pass":True,"candidate_coverage_met":True,
            "run_disjoint_folds_within_same_renderer_source":True,"faults":{},
            "training_admitted":False,"visual_training_eligible_records":0,
            "causal_action_pairs":0,"causal_receipt_pairs":0,
            "preregistered_runs":12,"verified_complete_runs":12,
            "verified_records_before_global_gate":48,"candidate_index_records":48,
            "runs":[{"shard_id":s["shard_id"],"fold":s["fold"],"verified":True,"records":4} for s in registry["shards"]],
            "coverage":coverage,"candidate_index":[{k:r[k] for k in d.INDEX_KEYS} for r in rows]}


@pytest.fixture
def corpus(tmp_path,monkeypatch):
    source,helper,bundle,registry,pin=source_fixture(tmp_path,monkeypatch)
    root,rows,by=synthetic_inventory(tmp_path,registry,pin)
    rp=tmp_path/"registry.json";bp=tmp_path/"bundle.json";ap=tmp_path/"aggregate.json";plans=tmp_path/"plans";plans.mkdir()
    write(rp,registry);write(bp,bundle)
    report=aggregate_fixture(registry,pin,rows);write(ap,report)
    plan=d.prospective_group_plan(registry,pin)
    pins=d.DatasetPins(pin,registry["source_bundle_sha256"],registry["helper_sha256"],
                       digest(ap.read_bytes()),d.group_plan_digest(plan))
    paths=d.DatasetPaths(root,rp,bp,helper,source,plans,ap)
    audited=[]
    def audit_stub(root_arg,reg,shard,pin_arg,*rest):
        assert root_arg==root and reg==registry and pin_arg==pin
        assert shard["fold"]=="train","heldout audit accessed by training reader"
        audited.append(shard["shard_id"])
        return deepcopy(by[shard["shard_id"]])
    monkeypatch.setattr(d,"verify_p2_shard",audit_stub)
    return SimpleNamespace(paths=paths,pins=pins,registry=registry,pin=pin,report=report,rows=rows,
                           by=by,root=root,audited=audited,plan=plan,source=source,bundle=bundle)


def rebind_report(c,change):
    report=deepcopy(c.report);change(report);write(c.paths.aggregate_report_path,report)
    return replace(c.pins,aggregate_report_sha256=digest(c.paths.aggregate_report_path.read_bytes()))


def test_actual_frozen_design_group_plan_metadata_only():
    # Existing frozen metadata, not actual train or validation files.
    registry=d._canonical_file(ROOT/"research/duplex_wgc_p2_whole4_binding_v1/registry.json")
    pin="f0b66211ec85ae88c4d1b4cdbe5c2d22ed84505ee5ae8e888a6c69795777ed59"
    plan=d.prospective_group_plan(registry,pin)
    assert d.group_plan_digest(plan)=="2262f32864da85c79f1538350ecf543b1c3ec9ceeba007ff9a245460cdea9556"
    assert [[x.split("-")[-2] for x in f["dev_run_ids"]] for f in plan["folds"]]==[["01","02"],["03","04"],["05","06"]]
    assert plan["folds"][0]["dev_planned_missing_class"]["foreground"]==["terminal"]
    assert plan["folds"][0]["dev_planned_missing_class"]["state"]==[]
    assert all(f["fit_planned_coverage"]["records"]==16 for f in plan["folds"])


def test_train_only_exact_24_and_oof_no_validation_paths(corpus,monkeypatch):
    real_read=d._read; touched=[]
    def read_guard(path,*args,**kwargs):
        touched.append(Path(path))
        assert not any("-val-" in bit for bit in Path(path).parts)
        return real_read(path,*args,**kwargs)
    monkeypatch.setattr(d,"_read",read_guard)
    out=d.load_train_only(corpus.paths,corpus.pins)
    assert len(corpus.audited)==6 and all("-train-" in x for x in corpus.audited)
    assert sum(x.suffix==".npz" for x in touched)==24
    assert len(list(corpus.root.iterdir()))==6 # validation directories absent
    rgb,p,xy,boxes,fg,state=out.arrays
    assert rgb.shape==(24,600,960,3) and rgb.dtype==np.uint8
    assert p.shape==(24,36) and p.dtype==np.bool_ and xy.shape==(24,36,2) and boxes.shape==(24,36,4)
    assert fg.shape==state.shape==(24,) and all(not a.flags.writeable for a in out.arrays)
    assert len(out.rows)==24 and all(row["fold"]=="train" for row in out.rows)
    assert sorted(i for fold in out.folds for i in fold.dev_indices)==list(range(24))
    for fold in out.folds:
        assert len(fold.fit_indices)==16 and len(fold.dev_indices)==8
        assert set(fold.fit_run_ids).isdisjoint(fold.dev_run_ids) and not set(fold.fit_indices)&set(fold.dev_indices)
    p=out.provenance
    assert p["heldout_accessed"] is False and p["heldout_files_opened"]==0 and p["heldout_records_committed"]==24
    assert p["training_authorized"] is False and p["passive_localization_only"] is True
    assert p["heldout_candidate_index_sha256"]==digest(canonical([r for r in corpus.report["candidate_index"] if r["fold"]=="val"]))


@pytest.mark.parametrize(("change","message"),[
    (lambda r:r.update(candidate_index_records=8),"not_complete_candidate"),
    (lambda r:r.update(verified_complete_runs=11),"not_complete_candidate"),
    (lambda r:r.update(training_admitted=True),"not_complete_candidate"),
    (lambda r:r.update(domain="native_singlewindow_wgc_passive_v1"),"protocol_or_pins"),
    (lambda r:r.update(candidate_index=r["candidate_index"][:-1]),"index_not_exact48"),
    (lambda r:r["runs"][0].update(records=3),"run_inventory_mismatch"),
    (lambda r:r["coverage"]["val"]["present_targets"].update(calc_0=0),"target_coverage_missing"),
    (lambda r:r["candidate_index"][0].update(fold="val"),"row_identity_mismatch"),
    (lambda r:r["candidate_index"][-1].update(frame_ref="../actual_untrusted.npz"),"row_identity_mismatch"),
    (lambda r:r["candidate_index"][-1].update(rgb_sha256=r["candidate_index"][0]["rgb_sha256"]),"hash_duplicate"),
    (lambda r:r["candidate_index"][5].update(session_id=r["candidate_index"][0]["session_id"]),"run_session_changed"),
])
def test_partial_relabel_duplicate_and_coverage_reject_before_train_files(corpus,change,message):
    pins=rebind_report(corpus,change)
    with pytest.raises(d.DatasetRejected,match=message):
        d.load_train_only(corpus.paths,pins)
    assert not corpus.audited


def test_external_pins_source_group_and_report_are_not_inferred(corpus):
    with pytest.raises(d.DatasetRejected,match="external_dataset_pins"):
        replace(corpus.pins,aggregate_report_sha256="")
    with pytest.raises(d.DatasetRejected,match="report_external_pin"):
        d.load_train_only(corpus.paths,replace(corpus.pins,aggregate_report_sha256="a"*64))
    with pytest.raises(d.DatasetRejected,match="group_plan_pin"):
        d.load_train_only(corpus.paths,replace(corpus.pins,group_plan_sha256="b"*64))
    (corpus.source/bind.SOURCE_FILES[-1]).write_bytes(b"changed")
    with pytest.raises(bind.InvalidBinding,match="source_changed_after_review"):
        d.load_train_only(corpus.paths,corpus.pins)
    assert not corpus.audited


@pytest.mark.parametrize("kind",["frame","journal"])
def test_file_hash_rechecked_after_independent_train_audit(corpus,kind):
    r=corpus.rows[0]
    p=corpus.root/(r["frame_ref"] if kind=="frame" else f'{r["shard_id"]}/{r["ack_journal_ref"]}')
    p.write_bytes(p.read_bytes()+b"changed")
    with pytest.raises(d.DatasetRejected,match="npz_file_hash_changed" if kind=="frame" else "ack_journal_hash_changed"):
        d.load_train_only(corpus.paths,corpus.pins)


def test_rehashed_npz_cannot_relabel_diagnostic_or_assignment(corpus):
    r=corpus.rows[0]; fp=corpus.root/r["frame_ref"];jp=corpus.root/r["shard_id"]/r["ack_journal_ref"]
    with np.load(fp,allow_pickle=False) as z: parts={k:z[k].copy() for k in z.files}
    m=json.loads(str(parts["meta"].item()));m["diagnostic_only"]=True
    parts["meta"]=np.asarray(json.dumps(m));np.savez_compressed(fp,**parts)
    new_file=digest(fp.read_bytes()); journal=read(jp);journal["accepted"]["file_sha256"]=new_file;write(jp,journal)
    new_ack=digest(jp.read_bytes());r.update(file_sha256=new_file,ack_journal_sha256=new_ack)
    pins=rebind_report(corpus,lambda q:q["candidate_index"][0].update(file_sha256=new_file,ack_journal_sha256=new_ack))
    with pytest.raises(d.DatasetRejected,match="npz_assignment_or_scene"):
        d.load_train_only(corpus.paths,pins)


def test_reverified_changed_row_rejected_even_if_report_pins_pass(corpus):
    corpus.rows[0]["scene_digest"]="a"*64
    with pytest.raises(d.DatasetRejected,match="row_differs_from_candidate_index"):
        d.load_train_only(corpus.paths,corpus.pins)


def test_actual_fit_missing_class_rejects_even_if_pooled_support_exists(corpus):
    rows=deepcopy([x for x in corpus.rows if x["fold"]=="train"])
    # Reassign synthetic target evidence to two train runs in cv01 dev,
    # so pooled support is present but cv01 fit would never see the class.
    dev=set(corpus.plan["folds"][0]["dev_run_ids"])
    for r in rows:
        if "modal_confirm" in r["visible_targets"]:r["visible_targets"].remove("modal_confirm")
        if r["run_id"] in dev and r["generation"] in (1,2):r["visible_targets"].append("modal_confirm")
    assert not d._deficits(d._count(rows),pooled=True)["target_positive"]
    with pytest.raises(d.DatasetRejected,match="actual_fit_complement_missing_class_cv01"):
        d._actual_folds(rows,corpus.plan)


def test_duplicate_report_json_keys_reject_even_with_new_report_pin(corpus):
    p=corpus.paths.aggregate_report_path
    raw=p.read_bytes();p.write_bytes(b'{"training_admitted":false,'+raw[1:])
    pins=replace(corpus.pins,aggregate_report_sha256=digest(p.read_bytes()))
    with pytest.raises(d.DatasetRejected,match="duplicate_json_key"):
        d.load_train_only(corpus.paths,pins)


def test_actual_independent_D_full_protocol_row_contract(tmp_path,monkeypatch):
    # Existing D fixture exercises real synthetic P2 stage/marker/QPC/ACK
    # independent auditor; use its genuine verified row rather than the mock.
    import test_duplex_wgc_p2_acquisition_audit as proof
    args=proof.fixture(tmp_path,monkeypatch,positive=True)
    path,registry,shard,pin,*_=args
    report=aq.audit_acquisition(*args)
    assert report["candidate_run_valid"],report
    row=dict(report["verified_rows"][0])
    row["frame_ref"]=f'{row["shard_id"]}/{row["frame_ref"]}'
    index={k:row[k] for k in d.INDEX_KEYS}
    arrays=d._decode_train_record(path.parent,registry,shard,row,index,pin)
    assert arrays[0].shape==(600,960,3) and arrays[1].sum()==1
    assert arrays[4].item()==0 and arrays[5].item()==4
