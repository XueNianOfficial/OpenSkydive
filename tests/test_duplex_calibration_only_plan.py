"""Tiny metadata-only calibration draft tests. No image files or models."""
from copy import deepcopy
from pathlib import Path
import sys

import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools")]
import duplex_calibration_only_plan as p
from duplex_shard_plan import History


def empty_history(*,ranges=(),signatures=(),run_ids=(),shard_ids=()):
    return History(ranges,set(),set(),set(signatures),set(run_ids),set(shard_ids),())


@pytest.fixture(scope="module")
def base():
    return p.strict_json(ROOT/p.BASE_REF)


def test_actual_frozen_base_and_history_plan_metadata_only(base):
    history=p.collect_history(ROOT)
    draft=p.make_calibration_plan(base,p.BASE_PIN,history)
    c=draft["planned_support"]
    assert c["planned_frames"]==36 and c["planned_run_groups"]==9
    assert c["target_support_pass_count"]==35 and c["target_support_failed"]==["page_flip"]
    assert c["targets"]["page_flip"]["negative_examples"]==0
    assert c["foreground_support_pass_count"]==9 and c["state_support_pass_count"]==5
    assert all(x["positive_examples"]==x["positive_run_groups"]==4 for x in c["foreground"].values())
    assert min(x["positive_run_groups"] for t,x in c["targets"].items() if t!="page_flip")>=4
    assert min(x["negative_run_groups"] for t,x in c["targets"].items() if t!="page_flip")>=2
    assert all(v=={"false":2,"true":2} for v in c["settings_desired_value_run_groups"].values())
    assert c["page_counts"]=={"0":18,"1":18}
    assert set(c["planned_layout_font_pair_counts"].values())=={9}
    assert all(draft[x] is False for x in ("native_acquisition","authorized_to_collect","acquisition_supported",
                                            "training_authorized","runtime_release","model_training"))
    assert all(draft[x] is None for x in ("registry_sha256","new_source_bundle_sha256","new_helper_sha256"))
    assert draft["actual_rgb_records"]==draft["candidate_index_records"]==0
    specs=[x for sh in draft["run_designs"] for x in sh["scene_designs"]]
    assert len({s["projected_render_signature"] for s in specs})==36
    assert draft["run_designs_sha256"]==p.digest(p.canonical(draft["run_designs"]))
    assert not ({s["projected_render_signature"] for s in specs}&history.render_signatures)
    assert all(s["role"]==p.ROLE and "split" not in s and s["font_family"] not in p.HOLDOUT_FONTS
               and s["layout_family"] not in p.HOLDOUT_LAYOUTS for s in specs)
    assert all(not history.blocked_seed(s["seed"]) for s in specs)
    assert draft["split_policy"]["base_train_layout_font_overlap"] is True
    assert draft["split_policy"]["base_holdout_layout_font_overlap"] is False


def test_design_is_deterministic_and_base_metadata_not_mutated(base):
    original=deepcopy(base);history=empty_history()
    a=p.make_calibration_plan(base,p.BASE_PIN,history);b=p.make_calibration_plan(base,p.BASE_PIN,history)
    assert base==original and a==b and p.plan_digest(a)==p.plan_digest(b)


def test_prior_and_pending_base_seed_ranges_never_reused(base):
    for seed,h in [(660100,empty_history()),(760100,empty_history()),
                   (860100,empty_history(ranges=((860117,860117),)))]:
        with pytest.raises(p.CalibrationPlanRejected,match="seed_range_overlaps"):
            p.make_calibration_plan(base,p.BASE_PIN,h,seed_base=seed)


def test_collision_with_prior_run_or_projected_crop(base):
    with pytest.raises(p.CalibrationPlanRejected,match="run_or_shard_overlap"):
        p.make_calibration_plan(base,p.BASE_PIN,empty_history(run_ids=(p.DEFAULT_ID+"-01-run",)))
    first=p.make_calibration_plan(base,p.BASE_PIN,empty_history())
    prior=first["run_designs"][0]["scene_designs"][0]["projected_render_signature"]
    h=empty_history(signatures=(prior,))
    other=p.make_calibration_plan(base,p.BASE_PIN,h)
    assert all(s["projected_render_signature"]!=prior for r in other["run_designs"] for s in r["scene_designs"])


def test_calibration_never_becomes_train_val_or_holdout_style(base):
    plan=p.make_calibration_plan(base,p.BASE_PIN,empty_history())
    r=deepcopy(plan["run_designs"]);r[0]["scene_designs"][0]["split"]="train"
    with pytest.raises(p.CalibrationPlanRejected,match="nonexecutable_calibration_design"):
        p._validate_designs(base,p.BASE_PIN,empty_history(),p.DEFAULT_ID,p.DEFAULT_SEED,r)
    r=deepcopy(plan["run_designs"]);raw=r[0]["scene_designs"][0]
    raw["font_family"]="Arial"
    spec=p.SceneSpec(**{**{k:raw[k] for k in p.RENDER_FIELDS},"split":"train","toggles":tuple(raw["toggles"])})
    raw["projected_render_signature"]=p.render_signature(spec)
    with pytest.raises(p.CalibrationPlanRejected,match="holdout_layout_font_overlap"):
        p._validate_designs(base,p.BASE_PIN,empty_history(),p.DEFAULT_ID,p.DEFAULT_SEED,r)


def test_metadata_support_does_not_authorize_weak_class_or_training(base):
    d=p.make_calibration_plan(base,p.BASE_PIN,empty_history())
    assert d["threshold_policy"]["actual_acceptance_unknown"] is True
    assert d["threshold_policy"]["no_weight_updates_or_refit"] is True
    assert d["threshold_policy"]["page_flip_absence_gate_disabled"] is True
    assert d["threshold_policy"]["existing_two_run_calibrator_cannot_consume_this_design"] is True
    assert d["support_rules"]["false_accepts_allowed"]==0
    assert d["support_rules"]["positive_negative_and_accepted_min_distinct_run_groups"]==2
    # Remove all modal support from the metadata count; the validator cannot
    # claim the full prospective floor when classes lose support.
    weak=deepcopy(d["run_designs"])
    for run in weak:
        for s in run["scene_designs"]:
            if s["state"]!="modal":continue
            s["state"]="busy"
            sp=p.SceneSpec(**{**{k:s[k] for k in p.RENDER_FIELDS},"split":"train","toggles":tuple(s["toggles"])})
            s["projected_render_signature"]=p.render_signature(sp)
    c=p._count_support(weak)
    assert not c["state"]["modal"]["planned_support_pass"]
    assert not c["targets"]["modal_confirm"]["planned_support_pass"]
