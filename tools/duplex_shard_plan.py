"""Prospective whole-run WGC shard registry planner (CPU metadata only).

Uses the current owned single-window renderer's declared scene geometry to
plan target coverage. Predicted boxes are NOT captured labels or training
data. No window, helper, GPU, collector, or input is launched. Draft output
is deliberately unpinned/non-executable until independently approved exact
helper binary and source-bundle SHA256 pins are supplied, with a fresh
historical overlap recheck.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
from itertools import product
import json
from pathlib import Path
import random
import sys

_TOOLS=Path(__file__).resolve().parent
sys.path[:0]=[str(_TOOLS.parent),str(_TOOLS)]
from duplex_passive_audit import canonical,digest
from duplex_wgc_passive_audit import is_sha,recorded_id
from duplex_shard_audit import (
    DOMAIN,BACKEND,INPUT_BACKEND,SCHEMA,PURPOSE,MINIMUM,FOLDS,MAX_SHORT_SHARD,
    validate_registry,registry_digest,assignment_for,
)
from openskydive.duplex import (
    APP_CODES,APP_TO_TARGET,ARENA_H,ARENA_W,CALC_TARGETS,FOREGROUND_APPS,
    SETTINGS_TARGETS,STATES,TARGETS,TARGET_INDEX,
)
from openskydive.duplex.passive_scene_runner import SceneSpec,SceneOracle,TargetBox
from openskydive.duplex.passive_scene_tk import HEADER_H
from openskydive.duplex.passive_scene_wgc_manifest import RESERVED


DRAFT_SCHEMA="duplex_wgc_whole4_prospective_plan_v1"
DRAFT_STATUS="prospective_unpinned_not_acquired"
DRAFT_PER_FOLD=24
FIELDS=set(SceneSpec.__dataclass_fields__)
LAYOUT_FONT={"train":(("left_narrow","left_wide"),("Segoe UI","Tahoma")),
             "val":(("right_narrow","right_wide"),("Arial","Calibri"))}
# Same broad task labels across folds are intentional coverage, not a claim
# of unseen task types. Val order is permuted; layouts/fonts/run IDs/seed
# families/render signatures must be disjoint.
SCENARIO_SCHEDULE=(
    ("none","ready"),("notepad","ready"),("notes","saved"),("calc","ready"),
    ("settings","ready"),("files","modal"),("calendar","busy"),("mail","unfocused"),
    ("terminal","saved"),("notepad","busy"),("notes","ready"),("calc","busy"),
    ("settings","saved"),("files","ready"),("calendar","modal"),("mail","ready"),
    ("terminal","busy"),("notepad","unfocused"),("notes","busy"),("calc","saved"),
    ("settings","unfocused"),("none","modal"),("calc","unfocused"),("settings","busy"),
)
GEOMETRY_FILES=("openskydive/duplex/__init__.py","openskydive/duplex/passive_scene_runner.py",
                "openskydive/duplex/passive_scene_tk.py")
# Minimum source bundle to independently review/pin after whole-run collector
# integration. This list is not a claim those exact sources were selected.
REQUIRED_REVIEWED_SOURCE_FILES=GEOMETRY_FILES+(
    "openskydive/duplex/passive_scene_wgc.py","openskydive/duplex/passive_scene_wgc_tk.py",
    "openskydive/duplex/passive_scene_wgc_manifest.py","openskydive/duplex/wgc_owned_provider.py",
    "openskydive/duplex/native_guard.py","tools/native_wgc_helper/wgc_owned_helper.cpp",
    "tools/native_wgc_helper/build.ps1",
)


class InvalidPlan(ValueError):
    pass


def need(ok,reason):
    if not ok:raise InvalidPlan(reason)


def js(o):return json.loads(json.dumps(o,ensure_ascii=False))


def spec_dict(spec):return js(asdict(spec))


def _as_spec(d):
    need(isinstance(d,dict) and set(d)==FIELDS,"incomplete_scene_definition")
    try:return SceneSpec(**{**d,"toggles":tuple(d["toggles"])})
    except (ValueError,TypeError,KeyError) as exc:raise InvalidPlan("invalid_scene_definition") from exc


def expected_oracle(s:SceneSpec)->SceneOracle:
    """Predicted source geometry ONLY; actual capture must measure owned widgets.

    Mirrors TkSceneRenderer.apply coordinates in content space after stripping
    the 24px witness. The source files are hashed in each draft; refresh the
    planner if geometry changes. Never use predicted geometry as captured truth.
    """
    need(s.layout_family in {x for a,_ in LAYOUT_FONT.values() for x in a},
         "unknown_singlewindow_layout_family")
    dock_w=250 if s.layout_family.endswith("wide") else 210
    dock_x,work_x=(0,dock_w) if s.layout_family.startswith("left") else (ARENA_W-dock_w,0)
    h,w=ARENA_H-HEADER_H,ARENA_W-dock_w
    boxes={}
    def target(name,box,offset):
        x0,y0,x1,y1=map(float,box)
        need(0<=x0<x1<=(dock_w if offset==dock_x else w) and 0<=y0<y1<=h,
             "predicted_canvas_bounds")
        need(name not in boxes,"duplicate_predicted_target")
        boxes[name]=TargetBox(name,(x0+offset,y0+HEADER_H,x1+offset,y1+HEADER_H))
    for i,app in enumerate(APP_CODES[4*s.page:4*s.page+4]):
        y0=64+i*91;target(APP_TO_TARGET[app],(18,y0,dock_w-18,y0+72),dock_x)
    target("page_flip",(18,h-76,dock_w-18,h-22),dock_x)
    def slider(y):
        x0,x1=100,w-100;x=x0+s.slider_value/100*(x1-x0)
        target("slider_start",(x0-8,y-8,x0+8,y+8),work_x)
        target("slider_end",(x1-8,y-8,x1+8,y+8),work_x)
        target("slider_knob",(x-12,y-12,x+12,y+12),work_x)
    if s.state=="modal":
        target("modal_dismiss",(88,266,w/2-10,336),work_x)
        target("modal_confirm",(w/2+10,266,w-88,336),work_x)
    elif s.app=="calc":
        sy,rh,gap=148,57,9;col_w=(w-56-3*gap)/4
        entries=(("7","8","9","mul"),("4","5","6","minus"),("1","2","3","plus"),("clear","0","eq",None))
        for row,vals in enumerate(entries):
            for col,label in enumerate(vals):
                if label is None:continue
                x0=28+col*(col_w+gap);y0=sy+row*(rh+gap)
                target("calc_"+label,(x0,y0,x0+col_w,y0+rh),work_x)
        slider(480)
    elif s.app in ("notes","notepad"):
        target("notes_input" if s.app=="notes" else "notepad_editor",(28,82,w-28,356),work_x)
        if s.app=="notes":
            target("notes_save",(28,384,w/2-10,454),work_x)
            target("notes_clear",(w/2+10,384,w-28,454),work_x)
    elif s.app=="settings":
        for i,name in enumerate(SETTINGS_TARGETS):
            y0=86+i*91;target(name,(w-152,y0+12,w-45,y0+61),work_x)
        slider(450)
    return SceneOracle(s.scene_id,s.app,s.state,s.page,s.layout_family,s.font_family,
                       tuple(sorted(boxes.values(),key=lambda b:TARGET_INDEX[b.name])))


def render_signature(s:SceneSpec)->str:
    """Projected model-crop signature excluding scene ID/generation/witness.

    Seed matters only where the renderer actually prints a seed-derived number.
    Irrelevant toggle/slider fields cannot make a generic scene look unique.
    This is NOT observed RGB deduplication.
    """
    d={"app":s.app,"state":s.state,"page":s.page,"layout":s.layout_family.casefold(),
       "font":s.font_family.casefold(),"theme":s.theme}
    if s.state!="modal":
        if s.app=="calc":d.update(display=(s.seed*7)%1009,slider=s.slider_value)
        elif s.app in ("notes","notepad"):d.update(note=s.seed%997)
        elif s.app=="settings":d.update(slider=s.slider_value,toggles=s.toggles)
    return digest(canonical(d))


def _pairs(pairs):
    out={}
    for k,v in pairs:
        need(k not in out,"duplicate_historical_json_key");out[k]=v
    return out


def load_meta(path):
    need(path.stat().st_size<=2*1024*1024,"oversized_historical_metadata")
    return json.loads(path.read_text(encoding="utf-8-sig"),object_pairs_hook=_pairs)


def merge_ranges(ranges):
    out=[]
    for lo,hi in sorted(ranges):
        need(type(lo) is int and type(hi) is int and 0<=lo<=hi<=2**31-1,
             "invalid_historical_seed_range")
        if out and lo<=out[-1][1]+1:out[-1]=(out[-1][0],max(hi,out[-1][1]))
        else:out.append((lo,hi))
    return tuple(out)


@dataclass
class History:
    ranges:tuple[tuple[int,int],...]
    scene_ids:set[str]
    scene_hashes:set[str]
    render_signatures:set[str]
    run_ids:set[str]
    shard_ids:set[str]
    files:tuple[dict,...]

    def blocked_seed(self,seed):
        return any(lo<=seed<=hi for lo,hi in self.ranges)

    def report(self):
        return dict(seed_ranges=[list(x) for x in self.ranges],
            known_scene_ids=len(self.scene_ids),exact_scene_definitions=len(self.scene_hashes),
            projected_render_signatures=len(self.render_signatures),known_run_ids=len(self.run_ids),
            metadata_sources=list(self.files),
            scope="metadata-only historical inventory plus source RESERVED ranges; no screen/NPZ reads")


def history_paths(repo:Path):
    root=repo.resolve()
    candidates=[]
    research=root/"research"
    for p in research.glob("duplex_*.json"):
        n=p.name.casefold()
        if n.startswith(("duplex_wgc","duplex_native","duplex_passive","duplex_shard")) and any(
            token in n for token in ("plan","smoke","pilot","diagnostic","protocol","registry","manifest")):
            candidates.append(p)
    for p in (root/"artifacts"/"duplex").glob("*/planned_manifest.json"):
        candidates.append(p)
    # A P2 whole-run registry reserves even its not-yet-acquired scenes once
    # pinned. New nested acquisition manifests also remain historical evidence.
    candidates.extend(research.glob("duplex_wgc_p2_whole4_binding_*/registry.json"))
    candidates.extend((root/"artifacts"/"duplex"/"native_singlewindow_wgc_p2_whole_run_shards_v1").glob("*/*/planned_manifest.json"))
    for p in sorted(set(candidates)):
        actual=p.resolve()
        need(actual.is_relative_to(root),"historical_metadata_outside_project")
        yield actual


def collect_history(repo:Path)->History:
    """Read only known project JSON metadata, never image/NPZ/GUI sources."""
    root=repo.resolve()
    ranges=list(RESERVED); ids,full,visual,runs,shards=set(),set(),set(),set(),set()
    files=[]
    def single(value):
        if type(value) is int and 0<=value<=2**31-1:ranges.append((value,value))
    def walk(obj):
        if isinstance(obj,dict):
            if FIELDS.issubset(obj):
                s=_as_spec({k:obj[k] for k in FIELDS})
                ids.add(s.scene_id);single(s.seed)
                full.add(digest(canonical(spec_dict(s))))
                visual.add(render_signature(s))
            for key,val in obj.items():
                if key=="scene_id" and isinstance(val,str):ids.add(val)
                if key=="run_id" and isinstance(val,str):runs.add(val)
                if key=="shard_id" and isinstance(val,str):shards.add(val.casefold())
                if key in ("seed","train_seed","val_seed"):single(val)
                if key in ("source_seeds","train_seeds","val_seeds") and isinstance(val,list):
                    for v in val:single(v)
                if key in ("train_seed_range","val_seed_range","source_seed_range"):
                    need(isinstance(val,list) and len(val)==2 and all(type(v) is int for v in val),
                         "invalid_historical_seed_range")
                    ranges.append(tuple(val))
                if key in ("train_seed_base","val_seed_base") and type(val) is int:
                    fold=key.split("_")[0]
                    known=[s for s in obj.get("scenes",[]) if isinstance(s,dict) and s.get("split")==fold]
                    count=len(known) or obj.get(f"{fold}_count") or 512  # unknown old plan: reserve conservative cap
                    need(type(count) is int and 1<=count<=512,"invalid_historical_seed_base_count")
                    ranges.append((val,val+count-1))
                if key in ("scenes","selected_specs") and isinstance(val,list):
                    # Explicit frozen capture plan lists must be complete, not
                    # silently ignored if an unfamiliar schema appears.
                    for s in val:
                        need(isinstance(s,dict) and FIELDS.issubset(s),"incomplete_historical_scene_list")
                walk(val)
        elif isinstance(obj,list):
            for v in obj:walk(v)
    for p in history_paths(root):
        raw=p.read_bytes()
        need(len(raw)<=2*1024*1024,"oversized_historical_metadata")
        obj=json.loads(raw.decode("utf-8-sig"),object_pairs_hook=_pairs)
        rel=p.relative_to(root).as_posix();sha=digest(raw)
        # Unpinned planner drafts themselves are not captured or reserved
        # evidence. All actual artifact plans and pinned registries are read.
        if rel.startswith("research/") and isinstance(obj,dict) and obj.get("schema")==DRAFT_SCHEMA and obj.get("status")==DRAFT_STATUS:
            files.append({"path":rel,"sha256":sha,"role":"unpinned_draft_not_acquired"});continue
        walk(obj)
        files.append({"path":rel,"sha256":sha,"role":"historical_metadata"})
    return History(merge_ranges(ranges),ids,full,visual,runs,shards,tuple(files))


def source_geometry_pins(repo:Path):
    root=repo.resolve();out={}
    for rel in GEOMETRY_FILES:
        p=(root/rel).resolve()
        need(p.is_relative_to(root) and p.is_file(),"missing_source_geometry_definition")
        out[rel]=digest(p.read_bytes())
    return out


def planned_coverage(shards):
    out={}
    for fold in FOLDS:
        rows=[_as_spec(s) for sh in shards if sh["fold"]==fold for s in sh["scenes"]]
        positives=Counter()
        apps=Counter(s.app for s in rows);states=Counter(s.state for s in rows)
        for s in rows:
            positives.update(t.name for t in expected_oracle(s).targets)
        low_pos=[t for t in TARGETS if positives[t]<MINIMUM["min_target_positives_per_fold"]]
        low_neg=[t for t in TARGETS if t!="page_flip" and len(rows)-positives[t]<MINIMUM["min_target_negatives_per_fold"]]
        toggle_values={t:{str(v).lower():sum(1 for s in rows if s.app=="settings" and s.state!="modal" and s.toggles[i] is v)
                          for v in (False,True)} for i,t in enumerate(SETTINGS_TARGETS)}
        layout_count=len({s.layout_family for s in rows});font_count=len({s.font_family for s in rows})
        run_count=sum(sh["fold"]==fold for sh in shards)
        sig_count=len({render_signature(s) for s in rows})
        passed=(len(rows)>=DRAFT_PER_FOLD and sig_count==len(rows) and run_count>=MINIMUM["min_runs_per_fold"]
                and layout_count>=2 and font_count>=2 and all(apps[a]>=2 for a in FOREGROUND_APPS)
                and all(states[s]>=2 for s in STATES) and not low_pos and not low_neg
                and len({s.theme for s in rows})==3 and {s.page for s in rows}=={0,1}
                and all(min(v.values())>=1 for v in toggle_values.values()))
        out[fold]={"planned_scenes":len(rows),"runs":run_count,"projected_unique_crops":sig_count,
                   "layout_families":sorted({s.layout_family for s in rows}),"font_families":sorted({s.font_family for s in rows}),
                   "foreground_apps":dict(apps),"states":dict(states),"pages":dict(Counter(s.page for s in rows)),
                   "themes":dict(Counter(s.theme for s in rows)),
                   "target_positive":{t:positives[t] for t in TARGETS},
                   "target_negative":{t:len(rows)-positives[t] for t in TARGETS},
                   "undercovered_positive":low_pos,"undercovered_negative":low_neg,
                   "toggle_values_expected":toggle_values,
                   "slider_values_expected":[s.slider_value for s in rows if s.app in ("calc","settings") and s.state!="modal"],
                   "all_36_planned_coverage_pass":bool(passed)}
    return out


def _check_history(shards,h:History):
    ids=set();seeds=set();signatures=set()
    for sh in shards:
        need(sh["run_id"] not in h.run_ids and sh["shard_id"].casefold() not in h.shard_ids,
             "historical_run_or_shard_id_overlap")
        for raw in sh["scenes"]:
            s=_as_spec(raw)
            sig=render_signature(s)
            need(not h.blocked_seed(s.seed) and s.seed not in seeds,"historical_or_internal_seed_overlap")
            need(s.scene_id not in h.scene_ids and s.scene_id not in ids
                 and digest(canonical(raw)) not in h.scene_hashes,"historical_or_internal_exact_scene_overlap")
            need(sig not in h.render_signatures and sig not in signatures,
                 "historical_or_internal_projected_render_overlap")
            ids.add(s.scene_id);seeds.add(s.seed);signatures.add(sig)


def make_draft(repo:Path,registry_id:str,train_seed_base:int,val_seed_base:int,history:History|None=None):
    need(recorded_id(registry_id) and len(registry_id)<=80,"invalid_prospective_registry_id")
    h=history or collect_history(repo)
    need(all(type(x) is int and 1<=x<=2**31-DRAFT_PER_FOLD for x in (train_seed_base,val_seed_base)),
         "invalid_prospective_seed_base")
    ranges=[set(range(b,b+DRAFT_PER_FOLD)) for b in (train_seed_base,val_seed_base)]
    need(not ranges[0]&ranges[1] and not any(h.blocked_seed(s) for s in ranges[0]|ranges[1]),
         "prospective_seed_range_overlaps_history_or_other_fold")
    shards=[];used=set(h.render_signatures)
    for fold,base in zip(FOLDS,(train_seed_base,val_seed_base)):
        layouts,fonts=LAYOUT_FONT[fold]
        specs=[];app_counts=Counter()
        for i in range(DRAFT_PER_FOLD):
            j=i if fold=="train" else (5*i)%DRAFT_PER_FOLD
            app,state=SCENARIO_SCHEDULE[j];seed=base+i;k=app_counts[app];app_counts[app]+=1
            page=(i+(fold=="val"))%2
            slider=(15,35,65,85)[k%4] if app in ("calc","settings") else 47
            toggles=(bool(k&1),bool(k&2),bool((k^(k>>1))&1)) if app=="settings" else (False,True,False)
            preferred=(layouts[(i//2)%2],fonts[i%2],(i+(fold=="val"))%3)
            alternatives=list(product(layouts,fonts,range(3)))
            random.Random(seed).shuffle(alternatives)
            options=[preferred]+[v for v in alternatives if v!=preferred]
            selected=None
            for layout,font,theme in options:
                s=SceneSpec(f"{registry_id}-{fold}-s{seed}",fold,seed,layout,font,app,state,page,theme,slider,toggles)
                if render_signature(s) not in used:
                    selected=s;used.add(render_signature(s));break
            need(selected is not None,"no_fresh_projected_scene_variant")
            specs.append(spec_dict(selected))
        for i in range(0,DRAFT_PER_FOLD,MAX_SHORT_SHARD):
            sid=f"{registry_id}-{fold}-{i//MAX_SHORT_SHARD+1:02d}"
            shards.append({"shard_id":sid,"run_id":sid+"-run","fold":fold,
                           "scenes":specs[i:i+MAX_SHORT_SHARD]})
    _check_history(shards,h)
    planned=planned_coverage(shards)
    need(all(planned[f]["all_36_planned_coverage_pass"] for f in FOLDS),"prospective_target_coverage_not_met")
    template={"schema":SCHEMA,"registry_id":registry_id,"domain":DOMAIN,"capture_backend":BACKEND,
              "input_backend":INPUT_BACKEND,"purpose":PURPOSE,"helper_sha256":None,"source_bundle_sha256":None,
              "coverage_policy":dict(MINIMUM),"shards":shards}
    return {"schema":DRAFT_SCHEMA,"status":DRAFT_STATUS,"native_acquisition":False,"training":False,
            "registry_template":template,"draft_template_sha256":registry_digest(template),
            "registry_sha256":None,"actual_rgb_records":0,"candidate_index_records":0,
            "history":h.report(),"source_geometry_sha256":source_geometry_pins(repo),
            "required_reviewed_source_bundle_minimum":list(REQUIRED_REVIEWED_SOURCE_FILES),
            "planned_coverage":planned,"target_vocabulary_count":len(TARGETS),
            "pending":"Choose and independently approve exact helper binary and executed source bundle after whole-run collector integration; pin registry before any run.",
            "limitations":["Predicted source geometry/visibility only, not captured RGB or oracle; actual complete-only audit must recheck all 36 targets, exact and near duplicates.",
                           "Page_flip always rendered; no planned negative examples for that class.",
                           "Six 4-scene runs per fold are distinct run groups but not arbitrary UI/task/domain holdout or continuous 16-scene proof.",
                           "No source/helper deployment approval or collection is implied by this draft."]}


def bind_pins(repo:Path,draft:dict,expected_unpinned_template_sha256:str,helper_sha256:str,
              source_bundle_sha256:str,history:History|None=None):
    """Create a *preregistration candidate*, never launch collection."""
    need(draft.get("schema")==DRAFT_SCHEMA and draft.get("status")==DRAFT_STATUS
         and is_sha(expected_unpinned_template_sha256) and is_sha(helper_sha256) and is_sha(source_bundle_sha256),
         "invalid_draft_or_independent_pins")
    template=draft["registry_template"]
    need(template.get("helper_sha256") is None and template.get("source_bundle_sha256") is None
         and registry_digest(template)==expected_unpinned_template_sha256==draft.get("draft_template_sha256"),
         "draft_template_changed_or_already_pinned")
    need(source_geometry_pins(repo)==draft.get("source_geometry_sha256"),"renderer_geometry_source_changed_replan")
    h=history or collect_history(repo)
    _check_history(template["shards"],h)
    need(all(x["all_36_planned_coverage_pass"] for x in planned_coverage(template["shards"]).values()),
         "prospective_target_coverage_not_met")
    reg={**template,"helper_sha256":helper_sha256,"source_bundle_sha256":source_bundle_sha256}
    pin=registry_digest(reg)
    validate_registry(reg,pin,helper_sha256,source_bundle_sha256)
    return {"status":"pinned_preregistration_candidate_no_acquisition","native_acquisition":False,"training":False,
            "registry":reg,"registry_sha256":pin,"assignments":[assignment_for(reg,s,pin) for s in reg["shards"]],
            "history_rechecked":h.report(),"actual_rgb_records":0,"candidate_index_records":0}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo-root",type=Path,default=_TOOLS.parent)
    sub=p.add_subparsers(dest="cmd",required=True)
    d=sub.add_parser("draft")
    d.add_argument("--registry-id",default="wgc-whole4-candidate-v1")
    d.add_argument("--train-seed-base",type=int,default=660100)
    d.add_argument("--val-seed-base",type=int,default=760100)
    b=sub.add_parser("bind-pins")
    b.add_argument("--draft",type=Path,required=True)
    b.add_argument("--expected-unpinned-template-sha256",required=True)
    b.add_argument("--helper-sha256",required=True)
    b.add_argument("--source-bundle-sha256",required=True)
    a=p.parse_args()
    try:
        result=(make_draft(a.repo_root,a.registry_id,a.train_seed_base,a.val_seed_base) if a.cmd=="draft"
                else bind_pins(a.repo_root,load_meta(a.draft),a.expected_unpinned_template_sha256,
                               a.helper_sha256,a.source_bundle_sha256))
    except (InvalidPlan,ValueError,TypeError,KeyError,OSError) as exc:
        p.exit(2,f"prospective planner rejected: {exc}\n")
    print(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False))


if __name__=="__main__":main()
