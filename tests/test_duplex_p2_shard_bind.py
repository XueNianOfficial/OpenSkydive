"""CPU-only P2 registry/source binding and aggregate interface fixtures.

No helper process, GUI, capture, model or GPU. Per-run report fixtures test the
aggregate's contract; the separate acquisition auditor owns real-record proof.
"""
from copy import deepcopy
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools")]
import duplex_p2_shard_bind as bind
import duplex_shard_audit as agg
from duplex_passive_audit import canonical,digest
from duplex_shard_plan import History,make_draft,expected_oracle
from openskydive.duplex.passive_scene_runner import SceneSpec


def empty_history():
    return History((),set(),set(),set(),set(),set(),())


def fake_source_tree(root):
    for i,ref in enumerate(bind.SOURCE_FILES):
        p=root/ref;p.parent.mkdir(parents=True,exist_ok=True)
        p.write_bytes(f"CPU source fixture {i}".encode())
    return bind.source_bundle_candidate(root)


def registry_fixture(tmp_path):
    source=tmp_path/"source";source.mkdir()
    bundle=fake_source_tree(source)
    sha=bind.source_bundle_digest(bundle)
    d=make_draft(ROOT,"cpu-p2-bind",660100,760100,empty_history())
    reg,pin,_=bind.derive_p2_registry(ROOT,d,d["draft_template_sha256"],
        bind.P2_HELPER_SHA256,sha,history=empty_history())
    return source,bundle,sha,d,reg,pin


def fake_rows(shard):
    rows=[]
    # Different predeclared run IDs map to unique synthetic session/owner.
    k=(1 if shard["fold"]=="train" else 7)+int(shard["shard_id"].rsplit("-",1)[-1])-1
    for i,raw in enumerate(shard["scenes"],1):
        s=SceneSpec(**{**raw,"toggles":tuple(raw["toggles"])})
        names=[t.name for t in expected_oracle(s).targets]
        rows.append({"shard_id":shard["shard_id"],"run_id":shard["run_id"],
                     "session_id":f"{k:032x}","owner_process":[100+k,1000+k],"fold":shard["fold"],
                     "generation":i,"spec":raw,"visible_targets":names,"valid_boxes":names,
                     "rgb_sha256":digest(f"synthetic pixels-{s.seed}".encode()),
                     "file_sha256":digest(f"synthetic file-{s.seed}".encode()),
                     "ack_journal_sha256":digest(f"synthetic journal-{s.seed}".encode()),
                     "scene_digest":digest(f"synthetic scene-{s.seed}".encode()),
                     "frame_ref":f"frames/generation-{i:05d}.npz"})
    return rows


def fake_report(shard):
    return {"candidate_run_valid":True,"verified_rows":fake_rows(shard),
            "training_admitted":False,"training_eligible_records":0,"errors":[]}


def test_source_bundle_has_exact24_and_detects_changed_bytes(tmp_path):
    source=tmp_path/"source";source.mkdir()
    b=fake_source_tree(source)
    assert len(b["source_sha256"])==len(bind.SOURCE_FILES)==24
    sha=bind.source_bundle_digest(b)
    assert bind.verify_source_bundle(source,b,sha)==sha
    p=source/bind.SOURCE_FILES[-1];p.write_bytes(b"changed")
    with pytest.raises(bind.InvalidBinding,match="source_changed_after_review"):
        bind.verify_source_bundle(source,b,sha)
    bad=deepcopy(b);bad["source_sha256"].pop(bind.SOURCE_FILES[0])
    with pytest.raises(bind.InvalidBinding,match="exact_acquisition_source_bundle"):
        bind.source_bundle_digest(bad)


def test_v2_registry_derivation_unchanged_scenes_and_exact_four_per_run(tmp_path):
    _,b,sha,d,reg,pin=registry_fixture(tmp_path)
    assert reg["domain"]==agg.P2_DOMAIN and reg["schema"]==agg.P2_SCHEMA
    assert reg["shards"]==d["registry_template"]["shards"]
    assert d["registry_template"]["helper_sha256"] is None and d["actual_rgb_records"]==0
    assert len(agg.validate_registry(reg,pin,bind.P2_HELPER_SHA256,sha))==12
    a=agg.assignment_for(reg,reg["shards"][0],pin)
    assert a["schema"]==agg.P2_ASSIGNMENT_SCHEMA and a["diagnostic_only"] is False
    bad=deepcopy(reg);bad["shards"][0]["scenes"].pop()
    with pytest.raises(agg.InvalidShard,match="bounded_short_run"):
        agg.validate_registry(bad,agg.registry_digest(bad),bind.P2_HELPER_SHA256,sha)
    bad=deepcopy(reg);bad["shards"].pop()
    with pytest.raises(agg.InvalidShard,match="shard_inventory"):
        agg.validate_registry(bad,agg.registry_digest(bad),bind.P2_HELPER_SHA256,sha)
    bad=deepcopy(reg);bad["domain"]=agg.DOMAIN
    with pytest.raises(agg.InvalidShard,match="domain_backend"):
        agg.validate_registry(bad,agg.registry_digest(bad),bind.P2_HELPER_SHA256,sha)


def test_external_plan_bytes_deterministic_actual_schema_and_separate_instrumentation(tmp_path):
    _,b,sha,d,reg,pin=registry_fixture(tmp_path)
    sh=reg["shards"][0]
    p=bind.capture_plan_for(reg,sh,pin,b)
    data=bind.capture_plan_bytes(reg,sh,pin,b)
    assert data==canonical(p)+b"\n" and json.loads(data)==p
    assert p["schema"]==bind.CAPTURE_PLAN_SCHEMA and p["selected_specs"]==sh["scenes"]
    assert p["training_admissible"] is False and p["max_seconds"]==14
    assert "diagnostic" not in p and p["shard_assignment"]["diagnostic_only"] is False
    # Stage/pulse sideband remains diagnostic-only instrumentation; whole
    # acquisition is a different schema, never historical replay metadata.
    assert p["header_pulse_policy"]["diagnostic_only"] is True
    assert p["source_sha256"]==b["source_sha256"]
    assert digest(data)!=digest(json.dumps(p,indent=2).encode())


def test_derive_rejects_changed_draft_or_intervening_seed_collision(tmp_path):
    _,b,sha,d,_,_=registry_fixture(tmp_path)
    bad=deepcopy(d);bad["actual_rgb_records"]=4
    with pytest.raises(bind.InvalidBinding,match="unacquired"):
        bind.derive_p2_registry(ROOT,bad,bad["draft_template_sha256"],bind.P2_HELPER_SHA256,sha,history=empty_history())
    h=empty_history();h.ranges=((660100,660100),)
    with pytest.raises(ValueError,match="seed_overlap"):
        bind.derive_p2_registry(ROOT,d,d["draft_template_sha256"],bind.P2_HELPER_SHA256,sha,history=h)


def test_wrong_helper_binary_never_accepted_or_executed(tmp_path):
    helper=tmp_path/"openskydive_wgc_owned.exe"
    helper.write_bytes(b"synthetic executable bytes")
    with pytest.raises(bind.InvalidBinding,match="helper_binary_differs"):
        bind.verify_helper_binary(helper,bind.P2_HELPER_SHA256)


def test_write_binding_exclusive_canonical_files_and_plan_hash_table(tmp_path):
    _,b,sha,d,reg,pin=registry_fixture(tmp_path)
    repo=tmp_path/"bundle-root";(repo/"research").mkdir(parents=True)
    out=repo/"research"/"duplex_wgc_p2_whole4_binding_fixture"
    rows=[{"shard_id":s["shard_id"],"plan_ref":f'plans/{s["shard_id"]}.json',
           "capture_plan_sha256":digest(bind.capture_plan_bytes(reg,s,pin,b))} for s in reg["shards"]]
    report={"registry_sha256":pin,"source_bundle_sha256":sha,"authorized_to_collect":False,
            "actual_rgb_records":0,"capture_plans":rows}
    bind.write_binding(repo,out,reg,b,report)
    assert (out/"registry.json").read_bytes()==canonical(reg)+b"\n"
    assert (out/"source_bundle.json").read_bytes()==canonical(b)+b"\n"
    assert (out/"binding_report.json").is_file()
    assert len(list((out/"plans").glob("*.json")))==12
    assert all(digest((out/r["plan_ref"]).read_bytes())==r["capture_plan_sha256"] for r in rows)
    with pytest.raises(bind.InvalidBinding,match="new_research_child"):
        bind.write_binding(repo,out,reg,b,report)


def test_independent_p2_per_run_interface_requires_canonical_plan_and_exact_rows(tmp_path,monkeypatch):
    source,b,sha,d,reg,pin=registry_fixture(tmp_path)
    sh=reg["shards"][0]
    root=tmp_path/"runs";root.mkdir();(root/sh["shard_id"]).mkdir()
    plans=tmp_path/"plans";plans.mkdir()
    path=plans/(sh["shard_id"]+".json");data=bind.capture_plan_bytes(reg,sh,pin,b);path.write_bytes(data)
    calls=[]
    def verifier(*args):
        calls.append(args);return fake_report(sh)
    monkeypatch.setitem(sys.modules,"duplex_wgc_p2_acquisition_audit",SimpleNamespace(audit_acquisition=verifier))
    rows=agg.verify_p2_shard(root,reg,sh,pin,Path("fake-helper"),b,source,plans)
    assert len(rows)==4 and rows[0]["frame_ref"]==f'{sh["shard_id"]}/frames/generation-00001.npz'
    assert len(calls)==1
    path.write_text(json.dumps(json.loads(data),indent=2),encoding="utf8")
    with pytest.raises(agg.InvalidShard,match="capture_plan_bytes_mismatch"):
        agg.verify_p2_shard(root,reg,sh,pin,Path("fake-helper"),b,source,plans)
    assert len(calls)==1  # rejected before calling verifier
    path.write_bytes(data)
    report=fake_report(sh);report["verified_rows"][0]["fold"]="val"
    monkeypatch.setitem(sys.modules,"duplex_wgc_p2_acquisition_audit",SimpleNamespace(audit_acquisition=lambda *a:report))
    with pytest.raises(agg.InvalidShard,match="row_assignment_mismatch"):
        agg.verify_p2_shard(root,reg,sh,pin,Path("fake-helper"),b,source,plans)


def test_aggregate_p2_checks_all36_and_refuses_partial_initial_two_runs(tmp_path,monkeypatch):
    source,b,sha,d,reg,pin=registry_fixture(tmp_path)
    root=tmp_path/"runs";root.mkdir()
    plans=tmp_path/"plans";plans.mkdir()
    helper=tmp_path/"fake-helper"
    # Only this external binary hash boundary is stubbed; no helper executes.
    monkeypatch.setattr(bind,"verify_helper_binary",lambda p,h:Path(p))
    for sh in reg["shards"]:
        (root/sh["shard_id"]).mkdir()
        (plans/(sh["shard_id"]+".json")).write_bytes(bind.capture_plan_bytes(reg,sh,pin,b))
    first={reg["shards"][0]["shard_id"],reg["shards"][6]["shard_id"]}
    def verifier(path,registry,shard,*args):
        return fake_report(shard) if shard["shard_id"] in first else {"candidate_run_valid":False,"errors":["not collected"]}
    monkeypatch.setitem(sys.modules,"duplex_wgc_p2_acquisition_audit",SimpleNamespace(audit_acquisition=verifier))
    kwargs=dict(source_bundle=b,source_root=source,external_plan_root=plans)
    r=agg.audit_shards(root,reg,pin,bind.P2_HELPER_SHA256,sha,helper,**kwargs)
    assert r["verified_complete_runs"]==2 and r["verified_records_before_global_gate"]==8
    assert r["candidate_index"]==[] and not r["candidate_coverage_met"]
    monkeypatch.setitem(sys.modules,"duplex_wgc_p2_acquisition_audit",SimpleNamespace(
        audit_acquisition=lambda path,registry,shard,*a:fake_report(shard)))
    r=agg.audit_shards(root,reg,pin,bind.P2_HELPER_SHA256,sha,helper,**kwargs)
    assert r["candidate_coverage_met"] and r["candidate_index_records"]==48
    assert r["actual_target_coverage_scope"]=="all_36_classes"
    assert not r["training_admitted"] and r["visual_training_eligible_records"]==0
    def missing_class(path,registry,shard,*args):
        report=fake_report(shard)
        for row in report["verified_rows"]:
            row["visible_targets"]=[x for x in row["visible_targets"] if x!="calc_5"]
            row["valid_boxes"]=[x for x in row["valid_boxes"] if x!="calc_5"]
        return report
    monkeypatch.setitem(sys.modules,"duplex_wgc_p2_acquisition_audit",SimpleNamespace(audit_acquisition=missing_class))
    r=agg.audit_shards(root,reg,pin,bind.P2_HELPER_SHA256,sha,helper,**kwargs)
    assert r["all_preregistered_runs_integrity_pass"] and not r["candidate_coverage_met"]
    assert r["candidate_index"]==[] and "calc_5" in r["coverage"]["train"]["undercovered_target_positives"]


def test_actual_core_schema_matches_independent_registry_assignment_and_every_plan():
    from openskydive.duplex import passive_scene_wgc_shard as core
    original=agg.strict_json(ROOT/bind.ORIGINAL_DRAFT_REF)
    bind.verify_original_draft(ROOT,original,bind.ORIGINAL_TEMPLATE_SHA256)
    # Synthetic source pin values; this checks only pure registry/plan object
    # agreement, not source verification or a launch contract.
    bundle={"schema":agg.SOURCE_BUNDLE_SCHEMA,"source_sha256":{x:digest(x.encode()) for x in bind.SOURCE_FILES}}
    sha=bind.source_bundle_digest(bundle)
    reg,pin,_=bind.derive_p2_registry(ROOT,original,bind.ORIGINAL_TEMPLATE_SHA256,
        bind.P2_HELPER_SHA256,sha,history=empty_history())
    shards=core.validate_registry(reg,pin,bind.P2_HELPER_SHA256,sha)
    assert shards==reg["shards"] and tuple(core.ACQUISITION_SOURCE_FILES)==bind.SOURCE_FILES
    for sh in shards:
        assignment=core.assignment_for(reg,sh,pin)
        assert assignment.json()==agg.assignment_for(reg,sh,pin)
        assert core.capture_plan_value(sh,assignment,bundle)==bind.capture_plan_for(reg,sh,pin,bundle)


def test_future_history_includes_pinned_registry_and_nested_acquisition_manifest(tmp_path):
    from duplex_shard_plan import collect_history
    _,_,_,_,reg,_=registry_fixture(tmp_path)
    root=tmp_path/"future";bundle=root/"research"/"duplex_wgc_p2_whole4_binding_v1"
    bundle.mkdir(parents=True)
    (bundle/"registry.json").write_bytes(canonical(reg)+b"\n")
    sh=reg["shards"][0]
    out=root/"artifacts"/"duplex"/"native_singlewindow_wgc_p2_whole_run_shards_v1"/reg["registry_id"]/sh["shard_id"]
    out.mkdir(parents=True)
    (out/"planned_manifest.json").write_text(json.dumps({"run_id":sh["run_id"],"scenes":sh["scenes"]}),encoding="utf8")
    h=collect_history(root)
    assert all(h.blocked_seed(s["seed"]) for x in reg["shards"] for s in x["scenes"])
    assert sh["run_id"] in h.run_ids
    assert len(h.files)==2 and len(h.scene_hashes)==48


def test_real_independent_acquisition_audit_fixture_crosses_aggregate_boundary(tmp_path,monkeypatch):
    # Use D's full synthetic schema3 NPZ + journal + P0/P2 trace fixture,
    # including positive post-discard pulse; not a fake PASS report.
    from test_duplex_wgc_p2_acquisition_audit import fixture
    root,reg,sh,pin,h,ss,helper,bundle,source,external=fixture(tmp_path,monkeypatch,positive=True)
    monkeypatch.setattr(bind,"P2_HELPER_SHA256",h)  # CPU fake binary/source pins only
    plans=tmp_path/"plans";plans.mkdir()
    (plans/(sh["shard_id"]+".json")).write_bytes(external.read_bytes())
    rows=agg.verify_p2_shard(root.parent,reg,sh,pin,helper,bundle,source,plans)
    assert len(rows)==4 and len({r["rgb_sha256"] for r in rows})==4
    assert rows[0]["owner_process"]==(200,9000)
    assert rows[0]["frame_ref"]==f'{sh["shard_id"]}/frames/generation-00001.npz'
    # One valid complete run can be audited, but the preregistered aggregate
    # remains empty until all twelve complete independent runs qualify.
    out=agg.audit_shards(root.parent,reg,pin,h,ss,helper,source_bundle=bundle,
                         source_root=source,external_plan_root=plans)
    assert out["verified_complete_runs"]==1 and out["verified_records_before_global_gate"]==4
    assert out["candidate_index"]==[] and out["training_admitted"] is False
