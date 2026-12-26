"""Bind the untouched prospective whole4 draft to a reviewed P2 acquisition registry.

This helper only reads source/helper bytes and writes immutable JSON plans when
explicitly invoked. It never launches the helper, captures a window, trains a
model, or authorizes acquisition. The existing schema-2 diagnostic artifacts
are not inputs; only the unacquired scene design can be promoted into a new
schema/domain after source/helper review and fresh history checks.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

_TOOLS=Path(__file__).resolve().parent
sys.path[:0]=[str(_TOOLS.parent),str(_TOOLS)]
from duplex_passive_audit import canonical,digest
from duplex_wgc_passive_audit import is_sha
from duplex_shard_audit import (SCHEMA,DOMAIN,P2_SCHEMA,P2_DOMAIN,SOURCE_BUNDLE_SCHEMA,FOLDS,assignment_for,
                                registry_digest,validate_registry,strict_json)
from duplex_shard_plan import (DRAFT_SCHEMA,DRAFT_STATUS,collect_history,source_geometry_pins,
                               planned_coverage,_check_history)
from openskydive.duplex.passive_scene_wgc_pulse import policy as pulse_policy, SOURCE_FILES as PULSE_SOURCE_FILES

P2_HELPER_SHA256="75093dea61bd0bb98ec5b0a2471de065e7d8eebec42eb3c97a51585145982029"
ORIGINAL_DRAFT_REF="research/duplex_wgc_whole4_registry_draft.json"
ORIGINAL_DRAFT_RAW_SHA256="7a5e0f341010125a4ba32423f4810d7e87314b1c52fb469ccde84d40bbb1e0a3"
ORIGINAL_TEMPLATE_SHA256="d61a0af76c09b47b9ba8f3d0f492b7eb79cf4670da1b1eb94a211524004b7bf5"
CAPTURE_PLAN_SCHEMA="duplex_wgc_p2_whole_run_capture_plan_v1"
BINDING_SCHEMA="duplex_wgc_p2_whole_run_binding_report_v1"
# Literal reviewed inventory; the two acquisition modules are distinct from
# the existing history/diagnostic path. No recursive source-directory guessing.
SOURCE_FILES=(
    "tools/native_wgc_helper/wgc_owned_helper.cpp",
    "tools/native_wgc_helper/stage_trace_policy.h",
    "tools/native_wgc_helper/stage_trace_policy_test.cpp",
    "tools/native_wgc_helper/build.ps1",
    "tools/native_wgc_helper/strict_qpc_policy.h",
    "tools/native_wgc_helper/strict_qpc_policy_test.cpp",
    "openskydive/duplex/wgc_owned_provider.py",
    "openskydive/duplex/wgc_owned_stage_provider.py",
    "openskydive/duplex/passive_scene_wgc.py",
    "openskydive/duplex/passive_scene_wgc_tk.py",
    "openskydive/duplex/__init__.py",
    "openskydive/duplex/passive_scene_wgc_manifest.py",
    "openskydive/duplex/passive_scene_runner.py",
    "openskydive/duplex/passive_scene_tk.py",
    "openskydive/duplex/passive_scene_capture.py",
    "openskydive/duplex/native_guard.py",
    "openskydive/duplex/passive_scene_wgc_pulse.py",
    "openskydive/duplex/win32_driver.py",
    "openskydive/__init__.py",
    "openskydive/studio/__init__.py",
    "openskydive/studio/capture.py",
    "openskydive/continuum/__init__.py",
    "openskydive/duplex/passive_scene_wgc_shard.py",
    "openskydive/duplex/passive_scene_wgc_shard_tk.py",
)


class InvalidBinding(ValueError):
    pass


def need(ok,reason):
    if not ok:raise InvalidBinding(reason)


def source_bundle_candidate(repo:Path):
    """Read exact 24 files; merely proposing a hash is not approval."""
    need(tuple(PULSE_SOURCE_FILES)==SOURCE_FILES[:22] and len(SOURCE_FILES)==24,
         "reviewed_P2_source_inventory_changed")
    root=Path(repo).resolve()
    pins={}
    for ref in SOURCE_FILES:
        p=(root/ref).resolve()
        need(p.is_relative_to(root) and p.is_file(),"missing_acquisition_source_"+ref)
        pins[ref]=digest(p.read_bytes())
    return {"schema":SOURCE_BUNDLE_SCHEMA,"source_sha256":pins}


def source_bundle_digest(bundle):
    need(isinstance(bundle,dict) and set(bundle)=={"schema","source_sha256"}
         and bundle["schema"]==SOURCE_BUNDLE_SCHEMA and isinstance(bundle["source_sha256"],dict)
         and set(bundle["source_sha256"])==set(SOURCE_FILES)
         and all(is_sha(x) for x in bundle["source_sha256"].values()),
         "malformed_exact_acquisition_source_bundle")
    return digest(canonical(bundle))


def verify_source_bundle(repo,bundle,expected_sha):
    need(is_sha(expected_sha) and source_bundle_digest(bundle)==expected_sha,
         "source_bundle_differs_from_independently_reviewed_pin")
    need(source_bundle_candidate(repo)==bundle,"acquisition_source_changed_after_review")
    return expected_sha


def verify_helper_binary(helper,expected_sha):
    p=Path(helper).resolve()
    need(expected_sha==P2_HELPER_SHA256 and p.name.casefold()=="openskydive_wgc_owned.exe"
         and p.is_file() and digest(p.read_bytes())==expected_sha,
         "actual_P2_helper_binary_differs_from_reviewed_pin")
    return p


def derive_p2_registry(repo,draft,expected_template_sha,helper_sha,source_sha,*,history=None):
    """Pure promotion of a scene DESIGN, never of historical captured records."""
    need(draft.get("schema")==DRAFT_SCHEMA and draft.get("status")==DRAFT_STATUS
         and draft.get("native_acquisition") is False and draft.get("training") is False
         and draft.get("actual_rgb_records")==0 and draft.get("registry_sha256") is None
         and is_sha(expected_template_sha) and helper_sha==P2_HELPER_SHA256 and is_sha(source_sha),
         "not_an_unacquired_unpinned_draft_or_missing_reviewed_P2_pins")
    template=draft["registry_template"]
    need(template.get("schema")==SCHEMA and template.get("domain")==DOMAIN
         and template.get("helper_sha256") is None and template.get("source_bundle_sha256") is None
         and registry_digest(template)==expected_template_sha==draft["draft_template_sha256"],
         "unacquired_scene_template_changed")
    need(source_geometry_pins(repo)==draft.get("source_geometry_sha256"),
         "renderer_geometry_source_changed_replan")
    h=history or collect_history(repo)
    _check_history(template["shards"],h)
    need(all(c["all_36_planned_coverage_pass"] for c in planned_coverage(template["shards"]).values()),
         "prospective_all_target_coverage_not_met")
    reg={**template,"schema":P2_SCHEMA,"domain":P2_DOMAIN,
         "helper_sha256":helper_sha,"source_bundle_sha256":source_sha}
    pin=registry_digest(reg)
    validate_registry(reg,pin,helper_sha,source_sha)
    return reg,pin,h.report()


def capture_plan_for(registry,shard,pin,source_bundle):
    """The exact P2 acquisition collector's proposed external plan object."""
    need(registry.get("schema")==P2_SCHEMA and registry.get("domain")==P2_DOMAIN
         and registry.get("helper_sha256")==P2_HELPER_SHA256
         and registry_digest(registry)==pin
         and source_bundle_digest(source_bundle)==registry.get("source_bundle_sha256")
         and shard in registry.get("shards",[]) and len(shard["scenes"])==4
         and all(s["split"]==shard["fold"] for s in shard["scenes"]),
         "invalid_P2_preregistered_shard_or_source_plan_inputs")
    return {"schema":CAPTURE_PLAN_SCHEMA,"selected_specs":shard["scenes"],
            "stage_helper_sha256":registry["helper_sha256"],
            "header_pulse_policy":pulse_policy(),"training_admissible":False,
            "shard_assignment":assignment_for(registry,shard,pin),
            "source_sha256":source_bundle["source_sha256"],"max_seconds":14}


def capture_plan_bytes(registry,shard,pin,source_bundle):
    # Raw external plan digest includes exactly this final LF. Any reformat,
    # even the same JSON object, is not the preregistered raw byte sequence.
    return canonical(capture_plan_for(registry,shard,pin,source_bundle))+b"\n"


def verify_original_draft(repo,draft,expected_template_sha):
    root=Path(repo).resolve()
    p=(root/ORIGINAL_DRAFT_REF).resolve()
    need(p.is_relative_to(root) and p.is_file()
         and digest(p.read_bytes())==ORIGINAL_DRAFT_RAW_SHA256
         and strict_json(p)==draft and expected_template_sha==ORIGINAL_TEMPLATE_SHA256,
         "original_unacquired_whole4_draft_raw_or_template_pin_mismatch")


def build_binding(repo,draft,expected_template_sha,helper_binary,expected_helper_sha,
                  source_bundle,expected_source_bundle_sha):
    # Real binding route is exactly the reviewed original draft. The pure
    # derive function remains useful for synthetic protocol tests, not launch.
    verify_original_draft(repo,draft,expected_template_sha)
    helper=verify_helper_binary(helper_binary,expected_helper_sha)
    verify_source_bundle(repo,source_bundle,expected_source_bundle_sha)
    reg,pin,history=derive_p2_registry(repo,draft,expected_template_sha,expected_helper_sha,
                                       expected_source_bundle_sha)
    plan_table=[]
    for s in reg["shards"]:
        data=capture_plan_bytes(reg,s,pin,source_bundle)
        plan_table.append({"shard_id":s["shard_id"],"run_id":s["run_id"],"fold":s["fold"],
            "scene_count":len(s["scenes"]),"plan_ref":f'plans/{s["shard_id"]}.json',
            "capture_plan_sha256":digest(data),"assignment":assignment_for(reg,s,pin)})
    first=[next(x["shard_id"] for x in reg["shards"] if x["fold"]==fold) for fold in FOLDS]
    root=Path(repo).resolve()
    report={"schema":BINDING_SCHEMA,"status":"pinned_preregistration_candidate_no_acquisition",
            "registry_sha256":pin,"source_bundle_sha256":expected_source_bundle_sha,
            "helper_sha256":expected_helper_sha,"helper_relative_ref":helper.relative_to(root).as_posix() if helper.is_relative_to(root) else helper.name,
            "unacquired_draft_raw_sha256":ORIGINAL_DRAFT_RAW_SHA256,
            "unacquired_draft_template_sha256":expected_template_sha,
            "registry_schema":P2_SCHEMA,"domain":P2_DOMAIN,"registry_ref":"registry.json",
            "source_bundle_ref":"source_bundle.json","capture_plans":plan_table,
            "initial_review_order":first,"initial_scope":"one fresh whole train shard then one fresh whole val shard; only after explicit review/authorization",
            "capture_output_root":f'artifacts/duplex/native_singlewindow_wgc_p2_whole_run_shards_v1/{reg["registry_id"]}',
            "history_rechecked":history,"planned_coverage":planned_coverage(reg["shards"]),
            "native_acquisition":False,"authorized_to_collect":False,"training_admissible":False,"training_admitted":False,
            "actual_rgb_records":0,"candidate_index_records":0,
            "note":"All 12 plans pinned before collection; missing/partial/diagnostic runs cannot enter aggregate candidate index. Separate independent P2 per-run audit and root review required."}
    return reg,source_bundle,report


def write_binding(repo,output,registry,bundle,report):
    """Exclusive new research metadata directory, no capture paths touched."""
    root=Path(repo).resolve();out=Path(output).resolve()
    need(out.parent==root/"research" and out.name.startswith("duplex_wgc_p2_whole4_binding_")
         and not out.exists(),"binding_output_must_be_new_research_child")
    need(report["registry_sha256"]==registry_digest(registry)
         and report["source_bundle_sha256"]==source_bundle_digest(bundle)
         and report["authorized_to_collect"] is False and report["actual_rgb_records"]==0,
         "invalid_nonexecuting_binding_report")
    byid={s["shard_id"]:s for s in registry["shards"]}
    rows=report.get("capture_plans")
    need(isinstance(rows,list) and len(rows)==len(byid)
         and {row["shard_id"] for row in rows}==set(byid),"binding_plan_inventory_incomplete")
    files={}
    for row in rows:
        data=capture_plan_bytes(registry,byid[row["shard_id"]],report["registry_sha256"],bundle)
        need(row["plan_ref"]==f'plans/{row["shard_id"]}.json' and digest(data)==row["capture_plan_sha256"],
             "capture_plan_hash_changed_before_write")
        files[row["plan_ref"]]=data
    out.mkdir();(out/"plans").mkdir()
    def put(path,data):
        with path.open("xb") as f:
            f.write(data);f.flush();os.fsync(f.fileno())
    put(out/"registry.json",canonical(registry)+b"\n")
    put(out/"source_bundle.json",canonical(bundle)+b"\n")
    for ref,data in files.items():put(out/ref,data)
    # Final marker only after every preregistered plan is durably present.
    put(out/"binding_report.json",canonical(report)+b"\n")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo-root",type=Path,default=_TOOLS.parent)
    sub=p.add_subparsers(dest="cmd",required=True)
    sub.add_parser("source-preview",help="propose exact source bundle hash, NOT approval")
    b=sub.add_parser("bind-reviewed")
    b.add_argument("--draft",type=Path,required=True)
    b.add_argument("--expected-unpinned-template-sha256",required=True)
    b.add_argument("--helper-binary",type=Path,required=True)
    b.add_argument("--expected-helper-sha256",required=True)
    b.add_argument("--reviewed-source-bundle",type=Path,required=True)
    b.add_argument("--expected-source-bundle-sha256",required=True)
    b.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    try:
        if a.cmd=="source-preview":
            bundle=source_bundle_candidate(a.repo_root)
            print(json.dumps({"status":"source_hash_candidate_not_reviewed","source_bundle_sha256":source_bundle_digest(bundle),
                              "source_bundle":bundle,"native_acquisition":False},indent=2))
            return
        reg,bundle,report=build_binding(a.repo_root,strict_json(a.draft),a.expected_unpinned_template_sha256,
            a.helper_binary,a.expected_helper_sha256,strict_json(a.reviewed_source_bundle),a.expected_source_bundle_sha256)
        write_binding(a.repo_root,a.output,reg,bundle,report)
        print(json.dumps({"status":report["status"],"registry_sha256":report["registry_sha256"],
                          "source_bundle_sha256":report["source_bundle_sha256"],"plans":len(report["capture_plans"]),
                          "initial_review_order":report["initial_review_order"],"native_acquisition":False,
                          "authorized_to_collect":False},indent=2))
    except (InvalidBinding,ValueError,TypeError,KeyError,OSError) as exc:
        p.exit(2,f"P2 binding rejected: {exc}\n")


if __name__=="__main__":main()
