"""Prospective separate calibration-only WGC scene metadata; no acquisition.

Uses the same controlled single-window widget geometry solely as a projection.
The existing immutable schema-3 train/val registry is NOT extended or relabeled.
The renderer has no 'calibration' split, so these designs deliberately have no
collector-compatible split field. A separately reviewed acquisition and
calibrator route would be required before any native run.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict
from itertools import product
import json
from pathlib import Path
import sys

_TOOLS=Path(__file__).resolve().parent
sys.path[:0]=[str(_TOOLS.parent),str(_TOOLS)]
from openskydive.duplex import FOREGROUND_APPS,STATES,TARGETS,SETTINGS_TARGETS
from openskydive.duplex.passive_scene_runner import SceneSpec
from duplex_passive_audit import canonical,digest
from duplex_shard_audit import P2_SCHEMA,P2_DOMAIN,BACKEND,INPUT_BACKEND,validate_registry,strict_json
from duplex_shard_plan import History,collect_history,expected_oracle,render_signature,source_geometry_pins,_as_spec

SCHEMA="duplex_wgc_calibration_only_whole4_prospective_v1"
ROLE="calibration_only_no_refit"
STATUS="prospective_unpinned_not_acquired"
BASE_REF="research/duplex_wgc_p2_whole4_binding_v1/registry.json"
BASE_PIN="f0b66211ec85ae88c4d1b4cdbe5c2d22ed84505ee5ae8e888a6c69795777ed59"
DEFAULT_ID="wgc-calibration-only-v1"
DEFAULT_SEED=860100
RUNS=9
PER_RUN=4
FRAMES=RUNS*PER_RUN
TARGET_MIN=3
CONTEXT_MIN=2
GROUP_MIN=2
# Four occurrences in four distinct runs per foreground class. Modal evidence
# is intentionally not used for editor/calculator/settings widget positives.
APP_STATES={
    "none":("ready","unfocused","modal","busy"),
    "notepad":("ready","busy","saved","unfocused"),
    "notes":("saved","ready","busy","unfocused"),
    "calc":("ready","busy","saved","unfocused"),
    "settings":("ready","saved","unfocused","busy"),
    "files":("modal","ready","busy","saved"),
    "calendar":("busy","modal","ready","unfocused"),
    "mail":("unfocused","ready","modal","saved"),
    "terminal":("saved","busy","modal","ready"),
}
RENDER_FIELDS=set(SceneSpec.__dataclass_fields__)-{"split"}
DESIGN_FIELDS=RENDER_FIELDS|{"role","projected_render_signature"}
TRAIN_LAYOUTS=("left_narrow","left_wide")
TRAIN_FONTS=("Segoe UI","Tahoma")
HOLDOUT_LAYOUTS=("right_narrow","right_wide")
HOLDOUT_FONTS=("Arial","Calibri")


class CalibrationPlanRejected(ValueError):
    pass


def need(ok,reason):
    if not ok:raise CalibrationPlanRejected(reason)


def _norm(o):return json.loads(canonical(o))


def _base(base,pin):
    need(pin==BASE_PIN and isinstance(base,dict) and base.get("schema")==P2_SCHEMA and base.get("domain")==P2_DOMAIN,
         "separate_calibration_requires_immutable_P2_base")
    shards=validate_registry(base,pin,base.get("helper_sha256"),base.get("source_bundle_sha256"))
    specs=[_as_spec(s) for sh in shards for s in sh["scenes"]]
    need(len(specs)==48,"base_registry_not_complete_scene_design")
    train=[s for s in specs if s.split=="train"];val=[s for s in specs if s.split=="val"]
    need(len(train)==len(val)==24
         and {s.layout_family for s in train}==set(TRAIN_LAYOUTS)
         and {s.font_family for s in train}==set(TRAIN_FONTS)
         and {s.layout_family for s in val}==set(HOLDOUT_LAYOUTS)
         and {s.font_family for s in val}==set(HOLDOUT_FONTS),
         "base_layout_font_family_contract_changed")
    return shards,specs


def _projection(raw):
    need(isinstance(raw,dict) and set(raw)==DESIGN_FIELDS and raw.get("role")==ROLE
         and "split" not in raw,"not_a_separate_nonexecutable_calibration_design")
    s=SceneSpec(**{**{k:raw[k] for k in RENDER_FIELDS},"split":"train","toggles":tuple(raw["toggles"])})
    # Projection's internal split='train' only satisfies existing geometry
    # dataclass validation. It is never exported or interpreted as membership.
    need(render_signature(s)==raw["projected_render_signature"],"projected_signature_mismatch")
    return s


def _design(s):
    d=_norm(asdict(s));d.pop("split")
    return {**d,"role":ROLE,"projected_render_signature":render_signature(s)}


def _id_ok(x):
    return isinstance(x,str) and 1<=len(x)<=72 and all(c.isascii() and (c.isalnum() or c in "-_") for c in x)


def _history_block(base,pin,h):
    shards,specs=_base(base,pin)
    return (set(h.render_signatures)|{render_signature(s) for s in specs},
            {s.scene_id.casefold() for s in specs}|{x.casefold() for x in h.scene_ids},
            {s.seed for s in specs},
            {s["run_id"].casefold() for s in shards}|{x.casefold() for x in h.run_ids},
            {s["shard_id"].casefold() for s in shards}|{x.casefold() for x in h.shard_ids})


def _schedule():
    seen=Counter();out=[]
    for run in range(RUNS):
        rows=[]
        for slot in range(PER_RUN):
            app=FOREGROUND_APPS[(run+2*slot)%len(FOREGROUND_APPS)]
            k=seen[app];seen[app]+=1
            state=APP_STATES[app][k]
            slider=(15,35,65,85)[k] if app in ("calc","settings") else 47
            toggles=(bool(k&1),bool(k&2),bool((k^(k>>1))&1)) if app=="settings" else (False,True,False)
            rows.append((app,state,slider,toggles))
        out.append(rows)
    need(set(seen)==set(FOREGROUND_APPS) and all(n==4 for n in seen.values()),"invalid_calibration_schedule")
    return out


def _variant_group(specs,run,seed_base,design_id,blocked):
    # Tiny constrained search; exactly one of four train-side layout/font
    # pairs and exactly two examples per launcher page in every short run.
    # Stop at first deterministic feasible assignment, never use actual pixels.
    pairs=list(product(TRAIN_LAYOUTS,TRAIN_FONTS))
    def build(slot,selected,pairs_used,pages,signatures):
        if slot==PER_RUN:return selected
        app,state,slider,toggles=specs[slot]
        seed=seed_base+run*PER_RUN+slot
        preferred=(TRAIN_LAYOUTS[(run+slot//2)%2],TRAIN_FONTS[(run+slot%2)%2])
        page_pref=(run+slot)%2;theme_pref=(run+2*slot)%3
        pair_order=[preferred]+[x for x in pairs if x!=preferred]
        for layout,font in pair_order:
            if (layout,font) in pairs_used:continue
            for page in (page_pref,1-page_pref):
                if pages[page]>=2:continue
                for theme in (theme_pref,(theme_pref+1)%3,(theme_pref+2)%3):
                    s=SceneSpec(f"{design_id}-s{seed}","train",seed,layout,font,app,state,page,theme,slider,toggles)
                    sig=render_signature(s)
                    if sig in blocked or sig in signatures:continue
                    p=pages.copy();p[page]+=1
                    result=build(slot+1,selected+[s],pairs_used|{(layout,font)},p,signatures|{sig})
                    if result is not None:return result
        return None
    return build(0,[],set(),[0,0],set())


def _count_support(runs):
    rows=[];settings={t:{str(v).lower():set() for v in (False,True)} for t in SETTINGS_TARGETS}
    for r in runs:
        for raw in r["scene_designs"]:
            s=_projection(raw);oracle=expected_oracle(s);rid=r["run_id"]
            rows.append((rid,s,{x.name for x in oracle.targets}))
            if s.app=="settings" and s.state!="modal":
                for t,value in zip(SETTINGS_TARGETS,s.toggles):settings[t][str(value).lower()].add(rid)
    def one(predicate,minimum):
        yes=[(r,s) for r,s,t in rows if predicate(s,t)]
        no=[(r,s) for r,s,t in rows if not predicate(s,t)]
        pr=len({r for r,_ in yes});nr=len({r for r,_ in no})
        ok=len(yes)>=minimum and len(no)>=minimum and pr>=GROUP_MIN and nr>=GROUP_MIN
        return {"positive_examples":len(yes),"negative_examples":len(no),"positive_run_groups":pr,
                "negative_run_groups":nr,"planned_support_pass":ok,
                "planned_failure_reason":None if ok else "insufficient_positive_or_negative_examples_or_run_support"}
    target={t:one(lambda _s,ts,t=t:t in ts,TARGET_MIN) for t in TARGETS}
    if target["page_flip"]["negative_examples"]==0:
        target["page_flip"]["planned_failure_reason"]="always_present_in_current_renderer_no_true_absent_domain"
    foreground={a:one(lambda s,_ts,a=a:s.app==a,CONTEXT_MIN) for a in FOREGROUND_APPS}
    state={a:one(lambda s,_ts,a=a:s.state==a,CONTEXT_MIN) for a in STATES}
    return {"planned_frames":len(rows),"planned_run_groups":len({r for r,_,_ in rows}),
            "targets":target,"foreground":foreground,"state":state,
            "target_support_pass_count":sum(x["planned_support_pass"] for x in target.values()),
            "foreground_support_pass_count":sum(x["planned_support_pass"] for x in foreground.values()),
            "state_support_pass_count":sum(x["planned_support_pass"] for x in state.values()),
            "target_support_failed":[t for t,x in target.items() if not x["planned_support_pass"]],
            "foreground_support_failed":[t for t,x in foreground.items() if not x["planned_support_pass"]],
            "state_support_failed":[t for t,x in state.items() if not x["planned_support_pass"]],
            "settings_desired_value_run_groups":{t:{v:len(rs) for v,rs in values.items()} for t,values in settings.items()},
            "planned_layout_font_pair_counts":{f"{a}|{b}":sum(s.layout_family==a and s.font_family==b for _,s,_ in rows)
                                                for a,b in product(TRAIN_LAYOUTS,TRAIN_FONTS)},
            "page_counts":{str(p):sum(s.page==p for _,s,_ in rows) for p in (0,1)},
            "theme_counts":{str(p):sum(s.theme==p for _,s,_ in rows) for p in range(3)}}


def _validate_designs(base,pin,h,design_id,seed_base,runs):
    blocked,ids,seeds,run_ids,shard_ids=_history_block(base,pin,h)
    need(_id_ok(design_id) and type(seed_base) is int and 1<=seed_base<=2**31-FRAMES,
         "invalid_calibration_design_identity_or_seed_range")
    need(isinstance(runs,list) and len(runs)==RUNS,"calibration_requires_nine_whole4_run_designs")
    schedule=_schedule()
    for j,r in enumerate(runs):
        sid=f"{design_id}-{j+1:02d}";rid=sid+"-run"
        need(isinstance(r,dict) and set(r)=={"role","run_id","shard_id","scene_designs"}
             and r["role"]==ROLE and r["shard_id"]==sid and r["run_id"]==rid
             and rid.casefold() not in run_ids and sid.casefold() not in shard_ids,
             "calibration_role_identity_or_historical_run_overlap")
        run_ids.add(rid.casefold());shard_ids.add(sid.casefold())
        rr=r["scene_designs"];need(isinstance(rr,list) and len(rr)==4,"incomplete_whole4_design")
        seen_pairs=set();pages=Counter()
        for i,raw in enumerate(rr):
            s=_projection(raw);seed=seed_base+j*4+i
            need(s.seed==seed and s.scene_id==f"{design_id}-s{seed}"
                 and s.seed not in seeds and not h.blocked_seed(s.seed)
                 and s.scene_id.casefold() not in ids,"calibration_historical_base_or_internal_seed_scene_overlap")
            need(s.layout_family in TRAIN_LAYOUTS and s.font_family in TRAIN_FONTS
                 and s.layout_family not in HOLDOUT_LAYOUTS and s.font_family not in HOLDOUT_FONTS,
                 "calibration_holdout_layout_font_overlap_or_unknown_domain")
            need((s.app,s.state,s.slider_value,s.toggles)==schedule[j][i],
                 "unreviewed_calibration_schedule_change")
            sig=render_signature(s);need(sig not in blocked,"calibration_historical_base_or_internal_projected_crop_overlap")
            blocked.add(sig);ids.add(s.scene_id.casefold());seeds.add(seed)
            seen_pairs.add((s.layout_family,s.font_family));pages[s.page]+=1
        need(seen_pairs==set(product(TRAIN_LAYOUTS,TRAIN_FONTS)) and pages=={0:2,1:2},
             "calibration_run_layout_font_or_page_balance_missing")
    c=_count_support(runs)
    need(c["planned_frames"]==36 and c["planned_run_groups"]==9
         and c["foreground_support_pass_count"]==9 and c["state_support_pass_count"]==5
         and c["target_support_pass_count"]==35 and c["target_support_failed"]==["page_flip"]
         and all(x["positive_examples"]==x["positive_run_groups"]==4 for x in c["foreground"].values())
         and all(v=={"false":2,"true":2} for v in c["settings_desired_value_run_groups"].values()),
         "prospective_calibration_support_floor_not_met")
    return c


def make_calibration_plan(base,base_pin,history,*,design_id=DEFAULT_ID,seed_base=DEFAULT_SEED):
    """Design metadata only. Neither this function nor CLI can run capture."""
    blocked,ids,seeds,run_ids,shard_ids=_history_block(base,base_pin,history)
    need(_id_ok(design_id) and type(seed_base) is int and 1<=seed_base<=2**31-FRAMES,
         "invalid_calibration_design_identity_or_seed_range")
    need(not any(seed_base+i in seeds or history.blocked_seed(seed_base+i) for i in range(FRAMES)),
         "calibration_seed_range_overlaps_historical_or_preregistered_base")
    runs=[]
    for j,specs in enumerate(_schedule()):
        sid=f"{design_id}-{j+1:02d}";rid=sid+"-run"
        need(rid.casefold() not in run_ids and sid.casefold() not in shard_ids,
             "calibration_historical_run_or_shard_overlap")
        group=_variant_group(specs,j,seed_base,design_id,blocked)
        need(group is not None,"no_fresh_balanced_calibration_group_projection")
        blocked.update(render_signature(s) for s in group)
        runs.append({"role":ROLE,"shard_id":sid,"run_id":rid,"scene_designs":[_design(s) for s in group]})
    coverage=_validate_designs(base,base_pin,history,design_id,seed_base,runs)
    return {"schema":SCHEMA,"status":STATUS,"calibration_design_id":design_id,"role":ROLE,
            "base_registry":{"registry_id":base["registry_id"],"registry_sha256":base_pin,
                             "historical_source_bundle_sha256":base["source_bundle_sha256"],
                             "historical_helper_sha256":base["helper_sha256"],
                             "base_train_val_immutable":True,"base_rgb_opened":False},
            "proposed_same_owned_window_domain":P2_DOMAIN,"capture_backend":BACKEND,"input_backend":INPUT_BACKEND,
            "seed_range":[seed_base,seed_base+FRAMES-1],"run_designs":runs,"run_designs_sha256":digest(canonical(runs)),
            "support_rules":{"target_min_positive":3,"target_min_negative":3,"target_min_correct_accept":3,
                "context_min_positive":2,"context_min_negative":2,"context_min_correct_accept":2,
                "positive_negative_and_accepted_min_distinct_run_groups":2,"min_recall":.5,
                "false_accepts_allowed":0,"weak_or_missing_classes_abstain":True},
            "planned_support":coverage,
            "split_policy":{"calibration_independent_whole_runs":True,"reuse_base_scene_or_seed":False,
                "reuse_projected_crop":False,"base_holdout_layout_font_overlap":False,
                "base_train_layout_font_overlap":True,
                "reason":"All four renderer layout/font families belong to base train or holdout. Reuse train-side families only; exact scene/seed/projected signatures must be fresh. No new domain or font/layout isolation from train is claimed.",
                "no_base_val_access_for_calibration_or_selection":True},
            "threshold_policy":{"only_frozen_checkpoint":True,"no_weight_updates_or_refit":True,
                "no_model_variant_selection_using_calibration":True,"do_not_pool_base_cv01":True,
                "zero_false_accept_and_support_gates_unchanged":True,
                "page_flip_absence_gate_disabled":True,"actual_acceptance_unknown":True,
                "existing_two_run_calibrator_cannot_consume_this_design":True},
            "history_rechecked":history.report(),
            "registry_sha256":None,"new_source_bundle_sha256":None,"new_helper_sha256":None,
            "actual_rgb_records":0,"candidate_index_records":0,"causal_action_pairs":0,"causal_receipt_pairs":0,
            "acquisition_supported":False,"authorized_to_collect":False,"training_authorized":False,
            "runtime_release":False,"model_training":False,"native_acquisition":False,
            "pending":["Independent review of design and fresh history before any new binding.",
                "Separate calibration-only role/schema with owned-WGC generation/ACK/QPC audit; do not relabel base acquisition.",
                "Re-pin reviewed source/helper for separate route and independently verify actual observed labels, unique RGB across base+new, whole-run/session owners, no partial/replay/diagnostic admission.",
                "Explicitly reviewed multi-run calibration extension preserving existing numerical support/abstention rules; freeze checkpoint before calibration; evaluate six immutable heldout runs once thereafter."],
            "limitations":["Predicted source geometry/support only, not actual captures or successful model accepts.",
                "36 frames in nine renderer-correlated groups are small research evidence, not high-confidence deployment qualification.",
                "page_flip is always drawn in this renderer; no legitimate true absent example, so threshold remains disabled.",
                "No causal verification training, input or real desktop task success evidence."]}


def plan_digest(plan):return digest(canonical(plan))


def main():
    # Intentionally stdout only. No registry binding, no writes, no collector.
    repo=_TOOLS.parent; base=strict_json(repo/BASE_REF)
    history=collect_history(repo)
    p=make_calibration_plan(base,BASE_PIN,history)
    p["source_geometry_sha256"]=source_geometry_pins(repo)
    print(json.dumps({"plan_sha256":plan_digest(p),"draft":p},ensure_ascii=False,indent=2))


if __name__=="__main__":main()
