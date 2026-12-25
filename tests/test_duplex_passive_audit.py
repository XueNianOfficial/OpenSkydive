"""Offline synthetic protocol fixtures; do not instantiate Tk or native capture."""
from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from duplex_passive_audit import audit, InvalidPassiveRecord, digest, canonical
from openskydive.duplex import TARGET_INDEX
from openskydive.duplex.passive_scene_runner import (
    SceneSpec, SceneOracle, TargetBox, oracle_arrays, manifest_scenes,
)

TRANSFORM = {"full_hwnd_size": [960, 624], "crop_xyxy": [0, 24, 960, 624],
             "content_size": [960, 600]}
CTX = {"schema_version":1,"run_id":"synthetic_cpu_fixture","domain":"native_singlewindow_passive_v1",
       "capture_backend":"owned_hwnd_printwindow","input_backend":"passive_only_no_input",
       "coordinate_transform":TRANSFORM,"pair_provenance":"none_passive_localization",
       "causal_transition_pairs":0,"receipt_pairs":0}


def js(obj):
    return json.loads(json.dumps(obj))


def header_for(marker):
    out = np.empty((24, 960, 3), dtype=np.uint8)
    for i, bit in enumerate(f"{int(marker, 16):048b}"):
        out[:, i*20:(i+1)*20] = (24,232,208) if bit == "1" else (224,32,176)
    return out


def write_record(root, generation, spec, *, fill=None):
    spec_json = js(asdict(spec))
    boxes = (
        TargetBox("app_calc", (10., 20., 100., 60.)),
        TargetBox("page_flip", (120., 20., 150., 60.)),
        TargetBox("slider_start", (400., 300., 410., 315.)),
        TargetBox("slider_end", (700., 300., 710., 315.)),
        TargetBox("slider_knob", (499., 300., 510., 315.)),
    )
    oracle = SceneOracle(spec.scene_id, spec.app, spec.state, spec.page, spec.layout_family,
                         spec.font_family, tuple(sorted(boxes, key=lambda b:TARGET_INDEX[b.name])))
    oracle_json = js(asdict(oracle))
    scene_sha = digest(canonical({"spec":spec_json, "oracle":oracle_json}))
    marker = "d3" + f"{generation:04x}" + scene_sha[:6]
    rgb = np.full((600,960,3), fill if fill is not None else generation*20, dtype=np.uint8)
    rgb_sha = digest(rgb.tobytes())
    t = generation*10.
    meta = {**deepcopy(CTX),"generation":generation,"spec":spec_json,"oracle":oracle_json,
            "scene_digest":scene_sha,"witness_hex":marker,"rgb_sha256":rgb_sha,
            "ready_at":t,"deadline":t+2.,"capture_start":t+.1,"capture_end":t+.2}
    path = root/"frames"/f"generation-{generation:05d}.npz"
    np.savez_compressed(path, rgb=rgb,witness_rgb=header_for(marker),
                        **oracle_arrays(oracle),meta=json.dumps(meta))
    t = generation*10.
    return {"generation":generation,"spec":spec_json,"oracle":oracle_json,
            "scene_digest":scene_sha,"witness_hex":marker,
            "frame_ref":path.relative_to(root).as_posix(),"rgb_sha256":rgb_sha,
            "file_sha256":digest(path.read_bytes()),
            "ready_at":t,"capture_start":t+.1,"capture_end":t+.2,"persisted_at":t+.3,
            "accepted_at":t+.4,"deadline":t+2.,"before_generation":generation,"after_generation":generation}


def data(tmp_path, *, specs=None, fills=None):
    specs = specs or manifest_scenes(2,2)
    (tmp_path/"frames").mkdir()
    entries = [write_record(tmp_path,i+1,spec,fill=None if fills is None else fills[i])
               for i,spec in enumerate(specs)]
    plan = {**deepcopy(CTX),"scenes":[js(asdict(s)) for s in specs]}
    events = []
    for e in entries:
        g,t = e["generation"],e["ready_at"]
        events.extend({"generation":g,"at":at,"kind":k} for k,at in
                      (("render_applied",t-.2),("witness_rendered",t-.1),("ready_published",t),
                       ("ack_accepted",t+.41)))
    events.append({"kind":"complete","generation":len(entries),"at":entries[-1]["accepted_at"]+.1})
    m = {**deepcopy(CTX),"planned_count":len(specs),"complete":True,"abort_reason":"",
         "accepted_frames":entries,"accepted_count":len(entries),
         "train_frames":sum(s.split=="train" for s in specs),
         "val_frames":sum(s.split=="val" for s in specs),"worker_still_live_at_shutdown":False,
         "events":events}
    return m,plan


def rewrite(root, entry, change):
    path = root/entry["frame_ref"]
    with np.load(path,allow_pickle=False) as arr:
        row = {k:arr[k].copy() for k in arr.files}
    change(row)
    np.savez_compressed(path,**row)
    entry["file_sha256"] = digest(path.read_bytes())


def test_complete_owned_fixture_and_scope(tmp_path):
    m,p = data(tmp_path)
    r = audit(tmp_path,m,p)
    assert r["verified_atomic_records"] == r["unique_eligible_records"] == 4
    assert r["strict_complete_provenance"] and not r["faults"]
    assert not r["meets_minimum_candidate_training_coverage"]
    assert r["coverage"]["train"]["present_targets"]["slider_knob"] == 2
    assert not any(r["group_overlap_counts"].values())
    assert r["run_disjoint_holdout"] is False
    assert r["causal_action_pairs"] == r["causal_receipt_pairs"] == 0


def test_actual_pixels_wrong_witness_even_if_metadata_and_file_hash_match(tmp_path):
    m,p = data(tmp_path)
    entry = m["accepted_frames"][0]
    def mutate(row):
        # Well-formed witness from another generation, not a corrupted cell.
        row["witness_rgb"] = header_for(m["accepted_frames"][1]["witness_hex"])
    rewrite(tmp_path,entry,mutate)
    r = audit(tmp_path,m,p)
    assert r["faults"]["captured_visual_witness_mismatch"] == 1
    assert not r["strict_complete_provenance"]


def test_one_aliased_pixel_rejects_cell(tmp_path):
    m,p = data(tmp_path)
    def mutate(row):
        row["witness_rgb"][8,6] = [0,0,0]
    rewrite(tmp_path,m["accepted_frames"][0],mutate)
    r = audit(tmp_path,m,p)
    assert r["faults"]["unreadable_visual_witness_cell"] == 1


def test_stale_ack_late_ack_duplicate_generation(tmp_path):
    m,p = data(tmp_path)
    m["accepted_frames"][0]["before_generation"] = 2
    m["accepted_frames"][1]["accepted_at"] = m["accepted_frames"][1]["deadline"]
    m["accepted_frames"].append(deepcopy(m["accepted_frames"][-1]))
    r = audit(tmp_path,m,p)
    assert r["faults"]["mismatched_ack_generation"] == 1
    assert r["faults"]["late_or_out_of_order_capture"] == 1
    assert r["faults"]["duplicate_or_nonprefix_generation"] == 1


def test_changed_label_rejected_even_hash_updated(tmp_path):
    m,p = data(tmp_path)
    def mutate(row):
        row["target_xy"][TARGET_INDEX["slider_knob"],1] += 24
    rewrite(tmp_path,m["accepted_frames"][0],mutate)
    r = audit(tmp_path,m,p)
    assert r["faults"]["npz_label_differs_from_oracle_target_xy"] == 1


def test_meta_wrong_generation_rejected(tmp_path):
    m,p = data(tmp_path)
    def mutate(row):
        meta = json.loads(row["meta"].item())
        meta["generation"] = 2
        row["meta"] = np.asarray(json.dumps(meta))
    rewrite(tmp_path,m["accepted_frames"][0],mutate)
    r = audit(tmp_path,m,p)
    assert r["faults"]["npz_metadata_conflict_generation"] == 1


def test_rgb_duplicate_conflicting_label_rejected(tmp_path):
    m,p = data(tmp_path,fills=[20,20,60,80])
    r = audit(tmp_path,m,p)
    assert r["identical_conflicting_label_rows_excluded"] == 2
    assert r["unique_eligible_records"] == 2
    assert not r["strict_complete_provenance"]


def test_cross_split_duplicates_rejected_independent_of_label_conflict(tmp_path):
    a = SceneSpec("train-a","train",1,"left","Segoe UI","calc","ready",0,0)
    b = SceneSpec("val-b","val",2,"right","Arial","calc","ready",0,0)
    m,p = data(tmp_path,specs=(a,b),fills=[20,20])
    r = audit(tmp_path,m,p)
    assert r["identical_cross_split_rows_excluded"] == 2
    assert r["unique_eligible_records"] == 0


def test_same_font_group_invalidates_holdout(tmp_path):
    a = SceneSpec("train-a","train",1,"left","Arial","calc","ready",0,0)
    b = SceneSpec("val-b","val",2,"right","Arial","calc","ready",0,0)
    m,p = data(tmp_path,specs=(a,b))
    r = audit(tmp_path,m,p)
    assert r["group_overlap_counts"]["font_family"] == 1
    assert not r["within_native_domain_disjoint_layout_font_seed"]


def test_incomplete_and_orphan_frames_not_accepted(tmp_path):
    m,p = data(tmp_path)
    m["complete"] = False
    m["accepted_frames"] = m["accepted_frames"][:1]
    r = audit(tmp_path,m,p)
    assert r["verified_atomic_records"] == 1
    assert r["orphan_frame_count"] == 3
    assert not r["strict_complete_provenance"]


def test_crop_and_domain_fail_closed(tmp_path):
    m,p = data(tmp_path)
    m["coordinate_transform"]["crop_xyxy"] = [0,0,960,600]
    with pytest.raises(InvalidPassiveRecord,match="coordinate_transform|capture_context"):
        audit(tmp_path,m,p)
    m["domain"] = "native_multiwindow"
    with pytest.raises(InvalidPassiveRecord,match="capture_domain"):
        audit(tmp_path,m,p)


def test_manifest_has_no_fallback_to_unacknowledged_old_pt(tmp_path):
    m,p = data(tmp_path)
    del m["accepted_frames"]
    with pytest.raises(InvalidPassiveRecord,match="acceptance_manifest"):
        audit(tmp_path,m,p)

def test_fsm_event_and_context_integrity(tmp_path):
    m,p = data(tmp_path)
    m["events"] = [e for e in m["events"] if not(e["generation"]==1 and e["kind"]=="ready_published")]
    r = audit(tmp_path,m,p)
    assert r["faults"]["missing_or_duplicate_fsm_generation_event"] == 1
    assert not r["strict_complete_provenance"]
    m["causal_transition_pairs"] = 5
    with pytest.raises(InvalidPassiveRecord,match="pair_provenance"):
        audit(tmp_path,m,p)
