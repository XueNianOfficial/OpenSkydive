"""CPU-only prospective plan/geometry tests. No native acquisition or training."""
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import sys

import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools")]
from duplex_passive_audit import digest
from duplex_shard_audit import assess_coverage,validate_registry,MINIMUM
from duplex_shard_plan import (
    DRAFT_STATUS,DRAFT_SCHEMA,History,InvalidPlan,bind_pins,collect_history,expected_oracle,
    make_draft,planned_coverage,render_signature,spec_dict,_check_history,
)
from openskydive.duplex import APP_CODES,APP_TO_TARGET,CALC_TARGETS,SETTINGS_TARGETS,TARGETS
from openskydive.duplex.passive_scene_runner import SceneSpec,oracle_arrays


def empty_history():
    return History((),set(),set(),set(),set(),set(),())


def sample(app="none",state="ready",**kw):
    args=dict(scene_id="fixture-s1",split="train",seed=501,layout_family="left_wide",
              font_family="Segoe UI",app=app,state=state,page=0,theme=0)
    return SceneSpec(**(args|kw))


def draft(h=None,id="cpu-prospective"):
    return make_draft(ROOT,id,660100,760100,h or empty_history())


def as_spec(d):
    return SceneSpec(**{**d,"toggles":tuple(d["toggles"])})


def names(s):return {t.name for t in expected_oracle(s).targets}


def test_predicted_source_geometry_and_all_target_class_visibility():
    launch={APP_TO_TARGET[a] for a in APP_CODES[:4]}|{"page_flip"}
    sliders={"slider_start","slider_end","slider_knob"}
    assert names(sample("none"))==launch
    assert names(sample("calc"))==launch|set(CALC_TARGETS)|sliders
    assert names(sample("settings"))==launch|set(SETTINGS_TARGETS)|sliders
    assert names(sample("notes"))==launch|{"notes_input","notes_save","notes_clear"}
    assert names(sample("notepad"))==launch|{"notepad_editor"}
    assert names(sample("calc","modal"))==launch|{"modal_dismiss","modal_confirm"}
    left=expected_oracle(sample("calc"))
    right=expected_oracle(sample("calc",layout_family="right_wide",font_family="Arial"))
    calc_left=next(t for t in left.targets if t.name=="calc_0")
    calc_right=next(t for t in right.targets if t.name=="calc_0")
    assert calc_left.xyxy[0]-calc_right.xyxy[0]==250
    assert left.content_size==right.content_size==(960,600)
    assert set(TARGETS)==set().union(*(names(sample(app,state,page=page))
        for app,state,page in (("none","ready",0),("none","ready",1),("calc","ready",0),
                               ("settings","ready",0),("notes","ready",0),("notepad","ready",0),("mail","modal",0))))


def test_render_signature_ignores_identity_marker_and_unused_scene_fields():
    a=sample("files")
    b=replace(a,scene_id="other",seed=999,slider_value=91,toggles=(True,True,True))
    assert render_signature(a)==render_signature(b)
    assert render_signature(a)!=render_signature(replace(a,theme=1))
    a=sample("calc")
    assert render_signature(a)!=render_signature(replace(a,slider_value=66))
    assert render_signature(a)!=render_signature(replace(a,seed=a.seed+1))
    a=sample("settings")
    assert render_signature(a)!=render_signature(replace(a,toggles=(True,False,True)))
    a=sample("notes")
    assert render_signature(a)==render_signature(replace(a,seed=a.seed+997))
    assert render_signature(a)!=render_signature(replace(a,seed=a.seed+1))
    a=sample("calc","modal")
    assert render_signature(a)==render_signature(replace(a,seed=999,slider_value=66))


def test_actual_planner_draft_has_12_homogeneous_runs_48_intended_unique_crops_all36():
    d=draft();r=d["registry_template"];sh=r["shards"]
    assert d["status"]==DRAFT_STATUS and not d["native_acquisition"] and not d["training"]
    assert d["registry_sha256"] is None and r["helper_sha256"] is None and r["source_bundle_sha256"] is None
    assert d["actual_rgb_records"]==d["candidate_index_records"]==0
    assert len(TARGETS)==d["target_vocabulary_count"]==36 and len(sh)==12
    assert all(len(x["scenes"])==4 and all(s["split"]==x["fold"] for s in x["scenes"]) for x in sh)
    rows=[as_spec(s) for x in sh for s in x["scenes"]]
    assert len({s.seed for s in rows})==len({s.scene_id for s in rows})==len({render_signature(s) for s in rows})==48
    for f in ("train","val"):
        c=d["planned_coverage"][f]
        assert c["all_36_planned_coverage_pass"]
        assert c["planned_scenes"]==c["projected_unique_crops"]==24 and c["runs"]==6
        assert set(c["target_positive"])==set(TARGETS)==set(c["target_negative"])
        assert min(c["target_positive"].values())>=3
        assert all(c["target_negative"][t]>=3 for t in TARGETS if t!="page_flip")
        assert c["target_negative"]["page_flip"]==0
        assert all(min(v.values())>=1 for v in c["toggle_values_expected"].values())
    for key in ("seed","scene_id","layout_family","font_family"):
        assert {getattr(s,key) for s in rows if s.split=="train"}.isdisjoint(
               {getattr(s,key) for s in rows if s.split=="val"})


def test_synthetic_geometry_oracles_satisfy_existing_aggregate_coverage_contract():
    d=draft();rows=[]
    for sh in d["registry_template"]["shards"]:
        for raw in sh["scenes"]:
            s=as_spec(raw);o=expected_oracle(s);arr=oracle_arrays(o)
            visible=[t for t,p in zip(TARGETS,arr["target_present"]) if p]
            assert set(visible)=={b.name for b in o.targets}
            assert all(0<=b.xyxy[0]<b.xyxy[2]<=960 and 0<=b.xyxy[1]<b.xyxy[3]<=600 for b in o.targets)
            rows.append({"fold":sh["fold"],"run_id":sh["run_id"],"spec":raw,
                         "visible_targets":visible,"valid_boxes":visible})
    c=assess_coverage(rows,MINIMUM)
    assert all(c[f]["meets_candidate_floor"] for f in ("train","val"))
    # These are predicted boxes only; no synthetic or native RGB was acquired.
    assert d["actual_rgb_records"]==0


def test_historical_metadata_seeds_specs_and_source_reservations_are_all_blocked(tmp_path):
    research=tmp_path/"research";research.mkdir()
    art=tmp_path/"artifacts"/"duplex"/"prior-run";art.mkdir(parents=True)
    s1=sample("calc",seed=660105,scene_id="prior-calc")
    s2=sample("notes",seed=760105,scene_id="prior-notes",split="val",
              layout_family="right_wide",font_family="Arial")
    a=research/"duplex_wgc_prior_plan.json"
    a.write_text(json.dumps({"scenes":[spec_dict(s1)],"source_seeds":[77777],"train_seed_base":660105}),encoding="utf8")
    p=art/"planned_manifest.json"
    p.write_text(json.dumps({"scenes":[spec_dict(s2)],"run_id":"old-run","shard_id":"old-shard",
                             "diagnostic":{"source_seeds":[88888]},"val_seed_range":[90001,90004]}),encoding="utf8")
    # Unpinned draft is not evidence that its prospective seeds were acquired.
    (research/"duplex_wgc_whole4_registry_draft.json").write_text(
        json.dumps({"schema":DRAFT_SCHEMA,"status":DRAFT_STATUS,"scenes":[spec_dict(sample(seed=123456))]}),encoding="utf8")
    h=collect_history(tmp_path)
    for value in (41000,61023,97011,310143,470047,660105,760105,77777,88888,90003):
        assert h.blocked_seed(value)
    assert not h.blocked_seed(123456)
    assert "prior-calc" in h.scene_ids and "prior-notes" in h.scene_ids
    assert render_signature(s1) in h.render_signatures and render_signature(s2) in h.render_signatures
    assert "old-run" in h.run_ids and "old-shard" in h.shard_ids
    assert any(x["sha256"]==digest(a.read_bytes()) for x in h.files)
    with pytest.raises(InvalidPlan,match="prospective_seed_range_overlaps"):
        draft(h)


def test_projected_historical_signature_not_reused_even_when_seed_range_fresh():
    first=draft()
    prior=as_spec(first["registry_template"]["shards"][0]["scenes"][0])
    h=empty_history();h.render_signatures.add(render_signature(prior))
    fresh=draft(h)
    assert render_signature(prior) not in {render_signature(as_spec(s))
        for sh in fresh["registry_template"]["shards"] for s in sh["scenes"]}
    h.scene_ids.add(prior.scene_id)
    with pytest.raises(InvalidPlan,match="exact_scene_overlap"):
        draft(h)


def test_pin_roundtrip_validates_whole_run_registry_and_assignments_without_acquisition():
    d=draft()
    bound=bind_pins(ROOT,d,d["draft_template_sha256"],"a"*64,"b"*64,empty_history())
    r=bound["registry"];pin=bound["registry_sha256"]
    assert len(validate_registry(r,pin,"a"*64,"b"*64))==12
    assert r["helper_sha256"]=="a"*64 and r["source_bundle_sha256"]=="b"*64
    for sh,a in zip(r["shards"],bound["assignments"]):
        assert a["whole_run_fold"]==sh["fold"] and a["run_id"]==sh["run_id"]
        assert a["registry_sha256"]==pin and a["diagnostic_only"] is False
    assert not bound["native_acquisition"] and not bound["training"] and bound["actual_rgb_records"]==0


def test_pin_rejects_changed_draft_source_or_intervening_historical_overlap():
    d=draft();pin=d["draft_template_sha256"]
    altered=deepcopy(d);altered["registry_template"]["shards"][0]["scenes"][0]["theme"]=2
    with pytest.raises(InvalidPlan,match="draft_template_changed"):
        bind_pins(ROOT,altered,pin,"a"*64,"b"*64,empty_history())
    altered=deepcopy(d);altered["source_geometry_sha256"]={}
    with pytest.raises(InvalidPlan,match="renderer_geometry_source_changed"):
        bind_pins(ROOT,altered,pin,"a"*64,"b"*64,empty_history())
    h=empty_history();h.ranges=((660117,660117),)
    with pytest.raises(InvalidPlan,match="historical_or_internal_seed_overlap"):
        bind_pins(ROOT,d,pin,"a"*64,"b"*64,h)
    with pytest.raises(InvalidPlan,match="invalid_draft_or_independent_pins"):
        bind_pins(ROOT,d,pin,"pending","b"*64,empty_history())


def test_prospective_overlap_between_folds_and_existing_source_reserved_rejects():
    with pytest.raises(InvalidPlan,match="prospective_seed_range_overlaps"):
        make_draft(ROOT,"cpu-overlap",660100,660110,empty_history())
    from openskydive.duplex.passive_scene_wgc_manifest import RESERVED
    h=History(tuple(RESERVED),set(),set(),set(),set(),set(),())
    with pytest.raises(InvalidPlan,match="prospective_seed_range_overlaps"):
        make_draft(ROOT,"cpu-reserved",61000,760100,h)


def test_incomplete_frozen_historical_scene_plan_refused_not_silently_skipped(tmp_path):
    p=tmp_path/"research";p.mkdir()
    (p/"duplex_wgc_bad_plan.json").write_text(json.dumps({"scenes":[{"seed":123}]}),encoding="utf8")
    with pytest.raises(InvalidPlan,match="incomplete_historical_scene_list"):
        collect_history(tmp_path)
