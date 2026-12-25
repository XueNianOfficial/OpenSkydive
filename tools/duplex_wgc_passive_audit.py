"""Read-only independent schema-2 WGC passive provenance audit.

No live capture/device, Tk, helper launch, CUDA or input. Never accepts the
PrintWindow schema/domain. Checks exact pinned helper identity, one owned root
and one WGC session, fresh QPC proof, visual witness bytes, immutable oracle,
atomic accepted-journal files and final acknowledged inventory. Complete
localization evidence is distinct from actual desktop action/receipt data.

The expected helper SHA must come from an independently reviewed build, not
from the artifact being checked. Offline attestations do not re-query HWND
ownership or independently prove Windows capture occurred.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path, PurePosixPath
import sys
import zipfile

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(_ROOT), str(_ROOT / "tools")]
from openskydive.duplex import TARGETS, ARENA_X, ARENA_Y
from duplex_passive_audit import (
    canonical, digest, expected_arrays, finite, read_marker, safe_record_path,
    coverage, InvalidPassiveRecord, KEYS,
)

DOMAIN = "native_singlewindow_wgc_passive_v1"
BACKEND = "owned_hwnd_wgc_createforwindow"
INPUT_BACKEND = "passive_only_no_input"
TRANSFORM = {"full_hwnd_size":[960,624], "crop_xyxy":[0,24,960,624], "content_size":[960,600]}
QPC_100NS = 10_000_000
MAX_WGC_FRAMES = 16


class InvalidWgcRecord(ValueError):
    pass


def need(condition, reason):
    if not condition:
        raise InvalidWgcRecord(reason)


def is_sha(x):
    return isinstance(x,str) and len(x)==64 and all(c in "0123456789abcdef" for c in x)


def recorded_id(x):
    return isinstance(x,str) and 1 <= len(x) <= 128 and all(c.isascii() and (c.isalnum() or c in "_-") for c in x)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def context_for(plan, manifest, expected_sha):
    need(is_sha(expected_sha), "invalid_independently_pinned_helper_hash")
    context = {k:manifest.get(k) for k in (
        "schema_version","run_id","domain","capture_backend","input_backend","helper_sha256",
        "coordinate_transform","pair_provenance","causal_transition_pairs","receipt_pairs",
        "capture_generation_proof","journal_policy")}
    need(type(context["schema_version"]) is int and context["schema_version"] == 2 and context["domain"] == DOMAIN
         and context["capture_backend"] == BACKEND and context["input_backend"] == INPUT_BACKEND,
         "wrong_wgc_schema_domain_backend")
    need(recorded_id(context["run_id"]) and context["helper_sha256"] == expected_sha,
         "wrong_run_or_unreviewed_helper")
    need(context["coordinate_transform"] == TRANSFORM, "wrong_wgc_content_crop")
    need(context["pair_provenance"] == "none_passive_localization"
         and type(context["causal_transition_pairs"]) is int and context["causal_transition_pairs"] == 0
         and type(context["receipt_pairs"]) is int and context["receipt_pairs"] == 0,
         "nonpassive_or_invented_causal_pairs")
    need(context["capture_generation_proof"]=="one-slot immutable READY + actual WGC marker/QPC + exact owner/provider session binding"
         and context["journal_policy"]=="Durable accepted-ACK files are diagnostic without a verified complete final manifest; incomplete runs are not training data",
         "wrong_wgc_journal_or_generation_policy")
    need(all(plan.get(k)==v for k,v in context.items()), "plan_final_context_mismatch")
    return context


def validate_owner(owner):
    keys = ("hwnd","pid","tid","creation_filetime","left","top","width","height","input_tick")
    need(isinstance(owner,dict) and set(owner)==set(keys)
         and all(type(owner[k]) is int for k in keys), "invalid_owned_hwnd_attestation")
    need(all(owner[k] > 0 for k in ("hwnd","pid","tid","creation_filetime"))
         and (owner["left"],owner["top"],owner["width"],owner["height"]) == (ARENA_X,ARENA_Y-24,960,624)
         and 0 <= owner["input_tick"] <= 0xffffffff, "invalid_owner_extent_or_identity")
    return owner


def check_wgc_proof(entry, context):
    w = entry.get("wgc")
    proof_keys={"run_id","session_id","helper_sha256","owner","ready_generation","ready_digest",
               "ready_published_at","ready_deadline","qpc_frame_100ns","qpc_capture_start_100ns",
               "qpc_capture_end_100ns","received_at","witness_sha256","full_rgb_sha256"}
    need(isinstance(w,dict) and set(w)==proof_keys, "missing_or_wrong_wgc_provider_proof")
    need(w.get("run_id")==context["run_id"] and w.get("helper_sha256")==context["helper_sha256"]
         and isinstance(w.get("session_id"),str) and len(w["session_id"])==32
         and all(c in "0123456789abcdef" for c in w["session_id"]), "provider_run_session_helper_mismatch")
    owner = validate_owner(w.get("owner"))
    g = entry["generation"]
    need(type(w.get("ready_generation")) is int and w["ready_generation"]==g
         and w.get("ready_digest")==entry["scene_digest"]
         and w.get("ready_published_at")==entry["ready_at"]
         and w.get("ready_deadline")==entry["deadline"], "provider_ready_digest_generation_mismatch")
    t = entry["ready_at"]
    begin, stamp, end = (w.get(k) for k in ("qpc_capture_start_100ns","qpc_frame_100ns","qpc_capture_end_100ns"))
    received = w.get("received_at")
    need(all(type(x) is int and x > 0 for x in (begin,stamp,end)) and finite(received),
         "invalid_wgc_qpc_proof")
    ready_qpc = math.ceil(t * QPC_100NS)
    need(ready_qpc <= stamp <= end and ready_qpc <= begin < end
         and end / QPC_100NS <= received
         and t<=received<entry["deadline"] and received<=entry["persisted_at"],
         "stale_or_out_of_bounds_wgc_qpc")
    need(entry["capture_start"]==begin/QPC_100NS and
         entry["capture_end"]==end/QPC_100NS, "capture_timestamps_not_bound_to_qpc")
    need(is_sha(w.get("witness_sha256")) and is_sha(w.get("full_rgb_sha256")),
         "missing_provider_rgb_hashes")
    return w, owner


def journal_expected_ref(g):
    return f"ack_journal/generation-{g:05d}.json"


def journal_validate(root, entry, context):
    g = entry["generation"]
    ref = entry.get("ack_journal_ref")
    need(ref == journal_expected_ref(g), "invalid_or_missing_ack_journal_ref")
    p = (root / Path(*PurePosixPath(ref).parts)).resolve()
    need(p.is_relative_to(root.resolve()) and p.is_file(), "missing_or_external_ack_journal")
    raw = p.read_bytes()
    need(is_sha(entry.get("ack_journal_sha256")) and digest(raw)==entry["ack_journal_sha256"],
         "ack_journal_hash_mismatch")
    j = json.loads(raw.decode("utf-8-sig"))
    need(isinstance(j, dict), "invalid_ack_journal")
    record = {k:v for k,v in entry.items() if k not in ("ack_journal_ref","ack_journal_sha256")}
    need(all(j.get(k)==v for k,v in context.items()) and j.get("accepted")==record,
         "ack_journal_record_or_context_mismatch")


def validate_entry(root, entry, specs, context):
    need(isinstance(entry,dict), "invalid_wgc_accepted_record")
    g=entry.get("generation")
    need(type(g) is int and 1<=g<=len(specs), "generation_not_planned")
    need(all(type(entry.get(k)) is int and entry[k]==g for k in ("before_generation","after_generation")),
         "wrong_frozen_generation")
    spec, oracle = entry.get("spec"),entry.get("oracle")
    need(isinstance(spec,dict) and isinstance(oracle,dict) and spec==specs[g-1],
         "wgc_scene_not_planned")
    need(all(spec.get(k)==oracle.get(k) for k in ("scene_id","app","state","page","layout_family","font_family"))
         and spec.get("split") in ("train","val") and type(spec.get("seed")) is int and
         all(recorded_id(spec.get(k)) for k in ("scene_id","layout_family")), "wgc_oracle_scene_mismatch")
    need(isinstance(spec.get("font_family"),str) and bool(spec["font_family"]), "missing_font_family")
    labels=expected_arrays(oracle)
    sha=digest(canonical({"spec":spec,"oracle":oracle}))
    marker="d3"+f"{g:04x}"+sha[:6]
    need(entry.get("scene_digest")==sha and entry.get("witness_hex")==marker, "wgc_digest_or_marker_mismatch")
    times=tuple(entry.get(k) for k in ("ready_at","capture_start","capture_end","persisted_at","accepted_at","deadline"))
    need(all(finite(t) for t in times) and times[0]<=times[1]<times[2]<=times[3]<=times[4]<times[5],
         "late_or_unordered_wgc_ack")
    w,owner=check_wgc_proof(entry,context)
    journal_validate(root,entry,context)
    p=safe_record_path(root,entry.get("frame_ref"),g)
    need(is_sha(entry.get("file_sha256")) and digest(p.read_bytes())==entry["file_sha256"], "wgc_frame_file_hash_mismatch")
    with np.load(p,allow_pickle=False) as d:
        need(all(k in d.files for k in KEYS+("rgb","witness_rgb","meta")), "incomplete_wgc_npz")
        rgb,header=d["rgb"],d["witness_rgb"]
        need(rgb.shape==(600,960,3) and rgb.dtype==np.uint8 and np.any(rgb), "invalid_wgc_content_rgb")
        need(read_marker(header)==marker, "actual_wgc_visual_witness_mismatch")
        # The actual marker strip is never an input feature. Fail even on a
        # decodable different generation's marker found in the model crop.
        try:
            read_marker(rgb[:24])
        except InvalidPassiveRecord:
            pass
        else:
            raise InvalidWgcRecord("visual_witness_present_inside_model_crop")
        rgbbytes,headbytes=rgb.tobytes(),header.tobytes()
        rgbsha=digest(rgbbytes)
        need(rgbsha==entry.get("rgb_sha256") and digest(headbytes)==w["witness_sha256"], "wgc_raw_content_or_header_hash_mismatch")
        full=sha256()
        full.update(headbytes)
        full.update(rgbbytes)
        need(full.hexdigest()==w["full_rgb_sha256"], "wgc_full_raster_hash_mismatch")
        for key,expected in labels.items():
            actual=d[key]
            need(actual.dtype==expected.dtype and actual.shape==expected.shape
                 and np.array_equal(actual,expected), "wgc_labels_disagree_with_oracle_"+key)
        meta=json.loads(str(d["meta"].item()))
        identity={**context,"generation":g,"spec":spec,"oracle":oracle,"scene_digest":sha,"witness_hex":marker,
                  "rgb_sha256":rgbsha, "ready_at":entry["ready_at"],"deadline":entry["deadline"],
                  "capture_start":entry["capture_start"],"capture_end":entry["capture_end"],"wgc":w}
        need(isinstance(meta,dict), "invalid_wgc_npz_metadata")
        for k,v in identity.items():
            need(meta.get(k)==v, "wgc_npz_metadata_mismatch_"+k)
    labelsha=digest(b"".join(np.ascontiguousarray(labels[k]).tobytes() for k in KEYS))
    targets=[t for t,present in zip(TARGETS,labels["target_present"]) if present]
    return {"generation":g,"spec":spec,"rgb_sha256":rgbsha,"label_sha256":labelsha,
            "visible_targets":targets,"valid_boxes":targets,"times":times,
            "qpc_frame":w["qpc_frame_100ns"],"qpc_start":w["qpc_capture_start_100ns"],
            "qpc_end":w["qpc_capture_end_100ns"],"received_at":w["received_at"],
            "owner":owner,"session_id":w["session_id"],"frame_ref":entry["frame_ref"],
            "ack_journal_ref":entry["ack_journal_ref"]}


def audit(root, manifest, plan, expected_sha):
    context=context_for(plan,manifest,expected_sha)
    specs=plan.get("scenes")
    need(isinstance(specs,list) and 1<=len(specs)<=MAX_WGC_FRAMES and all(isinstance(s,dict) for s in specs),
         "missing_or_oversized_wgc_plan")
    need(len({s.get("seed") for s in specs})==len(specs) and len({s.get("scene_id") for s in specs})==len(specs),
         "repeated_planned_seed_or_scene")
    need(plan.get("planned_count")==manifest.get("planned_count")==len(specs), "wgc_planned_count_mismatch")
    accepted=manifest.get("accepted_frames")
    need(type(manifest.get("complete")) is bool and isinstance(accepted,list), "missing_final_wgc_acceptance_manifest")
    faults=Counter()
    if manifest.get("accepted_count")!=len(accepted): faults["accepted_count_mismatch"]+=1
    if manifest.get("ack_journal_count")!=len(accepted): faults["ack_journal_count_mismatch"]+=1
    if manifest.get("training_admissible") is not False or manifest.get("training_admissibility") != "Requires separate independent audit and sufficient qualified coverage":
        faults["premature_writer_training_admission"]+=1
    if manifest.get("diagnostic_failed") is not False:
        faults["diagnostics_not_confirmed_clean"]+=1
    if any(manifest.get(s+"_frames")!=sum(e.get("spec",{}).get("split")==s for e in accepted if isinstance(e,dict)) for s in ("train","val")):
        faults["split_count_mismatch"]+=1
    if manifest.get("worker_still_live_at_shutdown") is not False:
        faults["worker_shutdown_not_attested"]+=1
    if manifest.get("complete") and len(accepted)!=len(specs):
        faults["completed_count_disagrees_with_plan"]+=1
    if not manifest["complete"] and not manifest.get("abort_reason"):
        faults["incomplete_without_reason"]+=1
    evs=manifest.get("events")
    if not isinstance(evs,list) or not all(isinstance(e,dict) and type(e.get("generation")) is int
        and finite(e.get("at")) and isinstance(e.get("kind"),str) for e in evs):
        evs=[]
        faults["missing_fsm_event_history"]+=1
    elif any(b["at"]<a["at"] for a,b in zip(evs,evs[1:])):
        faults["nonmonotonic_fsm_event_history"]+=1
    if manifest["complete"] and (not evs or evs[-1]["kind"]!="complete" or any(e["kind"]=="abort" for e in evs)):
        faults["missing_clean_completion_event"]+=1
    validated=[]
    claimed_frames,claimed_journals=set(),set()
    session,owner=None,None
    last_frame_tick=last_capture_end=-1
    last_accepted=-float("inf")
    for i,entry in enumerate(accepted):
        try:
            if isinstance(entry,dict):
                if isinstance(entry.get("frame_ref"),str):claimed_frames.add(entry["frame_ref"])
                if isinstance(entry.get("ack_journal_ref"),str):claimed_journals.add(entry["ack_journal_ref"])
            row=validate_entry(root,entry,specs,context)
            g=row["generation"]
            need(g==i+1, "duplicate_reordered_or_nonprefix_generation")
            need(row["qpc_frame"]>last_frame_tick and row["qpc_start"]>=last_capture_end
                 and row["times"][0]>last_accepted, "nonmonotonic_wgc_generation_capture")
            if session is None:
                session,owner=row["session_id"],row["owner"]
            need(row["session_id"]==session and row["owner"]==owner, "wgc_session_or_exact_owner_changed")
            ts=[]
            for k in ("render_applied","witness_rendered","ready_published","ack_accepted"):
                got=[e["at"] for e in evs if e["generation"]==g and e["kind"]==k]
                need(len(got)==1, "missing_or_duplicate_wgc_fsm_event")
                ts.append(got[0])
            need(ts==sorted(ts) and ts[1]<=row["times"][0]<=ts[2]<=ts[3]
                 and row["times"][4]<=ts[3]<row["times"][5], "wgc_fsm_event_time_conflict")
            last_frame_tick,last_capture_end,last_accepted=row["qpc_frame"],row["qpc_end"],row["times"][4]
            validated.append(row)
        except (InvalidWgcRecord,InvalidPassiveRecord,ValueError,KeyError,TypeError,AttributeError,OSError,EOFError,zipfile.BadZipFile) as exc:
            faults[str(exc) if isinstance(exc,(InvalidWgcRecord,InvalidPassiveRecord)) else "malformed_wgc_record"]+=1
    if len(validated)!=len(accepted): faults["invalid_committed_records"]+=len(accepted)-len(validated)
    frame_files={p.relative_to(root).as_posix() for p in (root/"frames").iterdir() if p.is_file()} if (root/"frames").is_dir() else set()
    journal_files={p.relative_to(root).as_posix() for p in (root/"ack_journal").iterdir() if p.is_file()} if (root/"ack_journal").is_dir() else set()
    orphan_frame=len(frame_files-claimed_frames)
    orphan_journal=len(journal_files-claimed_journals)
    if orphan_frame: faults["unacknowledged_frame_artifact"]+=orphan_frame
    if orphan_journal: faults["unacknowledged_journal_artifact"]+=orphan_journal
    by_rgb=defaultdict(list)
    for row in validated: by_rgb[row["rgb_sha256"]].append(row)
    unique=[]
    dup_same=0
    for rs in by_rgb.values():
        if len({r["label_sha256"] for r in rs})!=1:
            faults["identical_rgb_conflicting_labels"]+=len(rs)
        elif len({r["spec"]["split"] for r in rs})>1:
            faults["identical_rgb_cross_split"]+=len(rs)
        else:
            unique.append(rs[0]);dup_same+=len(rs)-1
    groups={s:[r for r in unique if r["spec"]["split"]==s] for s in ("train","val")}
    overlap={}
    for axis in ("seed","scene_id","layout_family","font_family"):
        overlap[axis]=len({r["spec"][axis] for r in groups["train"]}&{r["spec"][axis] for r in groups["val"]})
        if overlap[axis]:faults["split_overlap_"+axis]+=overlap[axis]
    complete=bool(manifest["complete"] and not faults and all(groups.values()))
    return {"domain":DOMAIN,"backend":BACKEND,"capture_backend_metadata_verified":True,
            "scope":"offline WGC evidence integrity only; no OS ownership re-query, live capture proof, QPC calibration re-query or causal labels",
            "pinned_helper_sha256":expected_sha,"planned_records":len(specs),
            "manifest_complete":manifest["complete"],"declared_accepted_records":len(accepted),
            "verified_acknowledged_records":len(validated),"unique_rgb_records":len(unique),
            "identical_same_split_removed":dup_same,"orphan_frames":orphan_frame,"orphan_journals":orphan_journal,
            "faults":dict(faults),"group_overlap":overlap,"run_disjoint_holdout":False,
            "coverage":{s:coverage(groups[s]) for s in groups},
            "complete_provenance_for_localization":complete,
            "provenance_verified_localization_records":len(unique) if complete else 0,
            "visual_training_eligible_records":0,
            "training_admitted_by_auditor":False,
            "meets_minimum_candidate_training_coverage": all(
                len(groups[s])>=8 and not coverage(groups[s])["missing_apps"]
                and not coverage(groups[s])["missing_navigation_targets"] for s in groups),
            "causal_action_pairs":0,"causal_receipt_pairs":0}


def audit_path(root, expected_sha, helper=None):
    need(is_sha(expected_sha),"invalid_independently_pinned_helper_hash")
    if helper is not None:
        need(helper.name.casefold()=="openskydive_wgc_owned.exe" and helper.is_file()
             and digest(helper.read_bytes())==expected_sha, "reviewed_helper_binary_hash_mismatch")
    if not (root/"manifest.json").is_file():
        # Crash/incomplete final state: journals never imply complete corpus.
        count=len(list((root/"ack_journal").glob("generation-*.json"))) if (root/"ack_journal").is_dir() else 0
        return {"domain":DOMAIN,"status":"missing_final_manifest","diagnostic_journal_files":count,
                "visual_training_eligible_records":0,"complete_provenance_for_localization":False}
    report=audit(root,read_json(root/"manifest.json"),read_json(root/"planned_manifest.json"),expected_sha)
    report["helper_binary_hash_reverified"]=helper is not None
    return report


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--dataset",required=True,type=Path)
    p.add_argument("--expected-helper-sha256",required=True,
                   help="independently reviewed helper SHA256, not taken from dataset manifest")
    p.add_argument("--helper-binary",type=Path,help="optional reviewed executable to read/hash; never runs it")
    p.add_argument("--report",type=Path)
    a=p.parse_args()
    try:
        result=audit_path(a.dataset,a.expected_helper_sha256.lower(),a.helper_binary)
    except (InvalidWgcRecord,InvalidPassiveRecord,ValueError,TypeError,KeyError,OSError) as exc:
        result={"domain":DOMAIN,"status":"not_verified","faults":{str(exc):1},
                "visual_training_eligible_records":0,"complete_provenance_for_localization":False}
    text=json.dumps(result,indent=2)
    print(text)
    if a.report: a.report.write_text(text+"\n",encoding="utf-8")
    return 0 if result.get("complete_provenance_for_localization") else 1


if __name__=="__main__":
    raise SystemExit(main())
