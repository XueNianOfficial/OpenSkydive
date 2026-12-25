"""Synthetic CPU tests for rejected-only WGC diagnostics. No native calls."""
from dataclasses import asdict
from pathlib import Path
import hashlib
import json
import sys

import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools")]
from duplex_wgc_qpc_audit import (parse_failure,parse_structured,recompute,inspect_failure_trace,
    verify_diagnostic_selection,COMPOUND_TITLE,STAMP_TITLE,compare_hashes,PREDICATE_ORDER,
    parse_helper_future,HELPER_FUTURE_TITLE,STRICT_HELPER_SHA256)


def structured(codes,ready=10_000_000,frame=10_100_000,begin=10_050_000,
               end=10_150_000,recv=10_160_000,tol=100000,previous=None):
    return {"schema_version":1,"reason_codes":codes,"ready_qpc_100ns":ready,
            "frame_qpc_100ns":frame,"capture_begin_qpc_100ns":begin,
            "capture_end_qpc_100ns":end,"parent_receive_qpc_100ns":recv,
            "receive_tolerance_100ns":tol,"previous_frame_qpc_100ns":previous}


@pytest.mark.parametrize("reason,kw",[
    ("frame_before_ready",{"frame":9_999_999}),
    ("frame_after_capture_end",{"frame":10_150_001}),
    ("capture_begin_before_ready",{"begin":9_999_999}),
    ("capture_end_before_begin",{"begin":10_150_001}),
    ("capture_end_after_receive_tolerance",{"recv":10_049_999}),
])
def test_each_predeclared_predicate_independently(reason,kw):
    d=parse_structured(structured([reason],**kw))
    assert d["numeric_verified"] and d["recomputed_predicates"]==[reason]
    assert d["signed_margins_ms"][reason]>0


def test_exact_provider_boundary_equality_and_adapter_not_relaxed():
    # Provider permits equal stamp/ready/end and its fixed 100000 receive allowance;
    # the production persistence adapter remains separately stricter.
    assert recompute(100,100,100,100,0,100000)==[]
    bad=parse_structured(structured(["frame_before_ready"])) # no actual violation
    assert not bad["numeric_verified"]


def test_multiple_predicates_exact_order_and_invalid_tolerance():
    names=["frame_before_ready","capture_begin_before_ready","capture_end_before_begin"]
    args={"ready":100,"frame":90,"begin":95,"end":92,"recv":100}
    d=parse_structured(structured(names,**args))
    assert d["numeric_verified"] and d["recomputed_predicates"]==names
    assert not parse_structured(structured(list(reversed(names)),**args))["numeric_verified"]
    assert not parse_structured(structured(names,tol=100001,**args))["numeric_verified"]


def test_nonmonotonic_separate_gate_requires_compound_clear():
    d=parse_structured(structured(["frame_nonmonotonic"],previous=10_100_000))
    assert d["numeric_verified"] and d["previous_minus_frame_ms"]==0
    assert not parse_structured(structured(["frame_nonmonotonic"],previous=10_099_999))["numeric_verified"]
    assert not parse_structured(structured(["frame_nonmonotonic"],frame=1,previous=10_100_000))["numeric_verified"]


def test_legacy_and_truncated_payloads_never_infer_numeric_cause():
    assert parse_failure(COMPOUND_TITLE)["class"]=="compound_qpc_numeric_evidence_missing"
    d=parse_failure(COMPOUND_TITLE+" [frame_before_ready] ready=100 frame=99 begin=101")
    assert not d["numeric_verified"] and d["class"]=="compound_qpc_numeric_evidence_missing"


def test_exact_text_predicate_truth_and_invalid_claim():
    msg=COMPOUND_TITLE+" [frame_before_ready] ready=100 frame=99 begin=101 end=110 recv=120 tol=100000"
    d=parse_failure(msg)
    assert d["numeric_verified"] and d["ticks"]["frame"]==99
    assert not parse_failure(msg.replace("frame_before_ready","frame_after_capture_end"))["numeric_verified"]
    assert parse_failure(STAMP_TITLE+" frame=100 previous=100")["numeric_verified"]


def fake_trace(reason_text,sideband=None,diagnostic=False):
    g=2
    provider=[{"stage":"provider_capture_start","generation":g,"at":1.01,"detail":""}]
    if sideband is not None:
        provider.append({"stage":"provider_qpc_rejection","generation":g,"at":1.15,
                         "detail":"","qpc_rejection":sideband})
    provider += [{"stage":"provider_failure","generation":g,"at":1.16,"detail":reason_text},
                 {"stage":"ack_queued","generation":g,"at":1.161,"detail":"failure"}]
    gui=[{"kind":"ready_published","generation":g,"at":1.0,"detail":""},
         {"kind":"abort","generation":g,"at":1.17,"detail":"RuntimeError: "+reason_text}]
    manifest={"complete":False,"training_admissible":False,"abort_reason":reason_text,
              "events":gui,"accepted_frames":[{"generation":1,"wgc":{"qpc_frame_100ns":9_000_000}}]}
    if diagnostic:manifest["diagnostic"]={"purpose":"qpc_rejection_diagnostic_only"}
    return manifest,provider,gui


def test_sideband_binds_abort_even_if_generic_text_truncated():
    m,p,g=fake_trace(COMPOUND_TITLE+" [frame_before_ready]",structured(["frame_before_ready"],frame=9_999_999),True)
    r=inspect_failure_trace(m,p,g)
    assert not r["trace_consistency_issues"]
    assert r["structured_qpc_rejection_count"]==1
    assert r["rejections"][0]["diagnostic_source"]=="structured_provider_qpc_rejection"
    assert r["rejections"][0]["classification"]["numeric_verified"]


def test_missing_instrumented_sideband_not_rescued_by_text():
    m,p,g=fake_trace(COMPOUND_TITLE,diagnostic=True)
    r=inspect_failure_trace(m,p,g)
    assert "instrumented_qpc_rejection_missing_structured_sideband" in r["trace_consistency_issues"]
    assert not r["rejections"][0]["classification"]["numeric_verified"]


def test_duplicate_sideband_and_later_capture_inconsistent():
    m,p,g=fake_trace(COMPOUND_TITLE,structured(["frame_before_ready"],frame=9_999_999),True)
    p.insert(2,dict(p[1]))
    p.append({"stage":"provider_capture_start","generation":3,"at":1.18,"detail":""})
    r=inspect_failure_trace(m,p,g)
    assert "duplicate_structured_rejection_sideband" in r["trace_consistency_issues"]
    assert "rejected_generation_or_later_capture_after_abort" in r["trace_consistency_issues"]


def test_nonmonotonic_previous_stamp_must_bind_accepted_prefix():
    # The compound proof is individually valid, but previous claim conflicts
    # with generation 1's independently accepted stamp.
    m,p,g=fake_trace(STAMP_TITLE,structured(["frame_nonmonotonic"],previous=10_100_000))
    r=inspect_failure_trace(m,p,g)
    assert "nonmonotonic_previous_stamp_not_bound_to_accepted_prefix" in r["trace_consistency_issues"]


def test_numeric_sideband_text_conflict():
    text=COMPOUND_TITLE+" [frame_before_ready] ready=10000000 frame=9999998 begin=10050000 end=10150000 recv=10160000 tol=100000"
    m,p,g=fake_trace(text,structured(["frame_before_ready"],frame=9_999_999),True)
    r=inspect_failure_trace(m,p,g)
    assert "numeric_rejection_disagrees_across_provider_gui_manifest" in r["trace_consistency_issues"]


def test_no_stale_acceptance_or_complete_promotion():
    m,p,g=fake_trace(COMPOUND_TITLE,structured(["frame_before_ready"],frame=9_999_999),True)
    m["complete"]=True
    m["accepted_frames"].append({"generation":2})
    r=inspect_failure_trace(m,p,g)
    assert "complete_manifest_contains_rejection_or_abort" in r["trace_consistency_issues"]
    assert "rejected_generation_or_later_capture_after_abort" in r["trace_consistency_issues"]


def test_exact_frozen_scene_selection_and_hash(tmp_path):
    # Independent frozen-plan fixture; no import from writer's selector.
    specs=[{"scene_id":f"wgc-balanced-{split}-{base+i}","split":split,"seed":base+i,
            "layout_family":("left" if split=="train" else "right")+"_narrow",
            "font_family":("Tahoma" if split=="train" else "Arial"),"app":"calc",
            "state":"ready","page":i%2,"theme":i%3,"slider_value":20+i,
            "toggles":[True,False,True]}
           for split,base,count in (("train",82000,10),("val",128000,6)) for i in range(count)]
    original=tmp_path/"original_plan.json"
    original.write_text(json.dumps({"planned_count":16,"scenes":specs}),encoding="utf8")
    selected=[specs[i-1] for i in (1,2,11,12)]
    diag={"purpose":"qpc_rejection_diagnostic_only","source_plan_sha256":hashlib.sha256(original.read_bytes()).hexdigest(),
          "source_scene_indices_1based":[1,2,11,12],"source_scene_ids":[s["scene_id"] for s in selected],
          "source_seeds":[82000,82001,128000,128001],"training_admissible":False}
    p={"planned_count":4,"scenes":selected,"diagnostic":diag}
    m={"planned_count":4,"training_admissible":False,"diagnostic":diag}
    (tmp_path/"planned_manifest.json").write_text(json.dumps(p),encoding="utf8")
    r=verify_diagnostic_selection(tmp_path,m,original,expected_source_sha=diag["source_plan_sha256"])
    assert r["verified"] and r["training_eligible_records"]==0
    assert verify_diagnostic_selection(tmp_path,m,None)["reason"]=="external_frozen_source_plan_not_supplied"
    p["scenes"][0],p["scenes"][1]=p["scenes"][1],p["scenes"][0]
    (tmp_path/"planned_manifest.json").write_text(json.dumps(p),encoding="utf8")
    assert verify_diagnostic_selection(tmp_path,m,original,expected_source_sha=diag["source_plan_sha256"])["reason"]=="frozen_scene_selection_mismatch"


def test_exact_hash_duplicate_comparison_no_promotion(tmp_path):
    prior=tmp_path/"prior_incomplete"
    prior.mkdir()
    (prior/"manifest.json").write_text(json.dumps({"complete":False,"accepted_frames":[{"rgb_sha256":"a"}]}),encoding="utf8")
    current={"accepted_frames":[{"rgb_sha256":"a"},{"rgb_sha256":"b"}]}
    r=compare_hashes(tmp_path,current,[prior])
    assert r["exact_duplicate_hashes_across_specified_comparisons"]==1
    assert r["comparisons"][0]["manifest_complete"] is False

def test_actual_pinned_source_and_production_selector_agree_cpu(tmp_path):
    from openskydive.duplex.passive_scene_wgc_manifest import choose_wgc_qpc_diagnostic
    source=ROOT/"research"/"duplex_wgc_balanced_pilot_plan.json"
    expected="6334568e3047c70a43b733bbd90ab6a684b226ffe98b11819dbba349d869a956"
    selected,diag=choose_wgc_qpc_diagnostic(expected,source=source)
    p={"planned_count":4,"scenes":json.loads(json.dumps([asdict(s) for s in selected])),"diagnostic":diag}
    m={"planned_count":4,"training_admissible":False,"diagnostic":diag}
    (tmp_path/"planned_manifest.json").write_text(json.dumps(p),encoding="utf8")
    r=verify_diagnostic_selection(tmp_path,m,source)
    assert r["verified"] and r["selected_seeds"]==[82000,82001,128000,128001]


def test_actual_numeric_sideband_generator_agrees_cpu():
    from openskydive.duplex.wgc_owned_provider import WgcQpcRejection
    from openskydive.duplex.passive_scene_wgc_tk import status_event
    obj=WgcQpcRejection(("frame_before_ready",),10_000_000,9_999_999,10_050_000,10_150_000,10_160_000)
    sideband=status_event("provider_qpc_rejection",2,obj.diagnostic_record(),1.15)
    m,p,g=fake_trace(str(obj),diagnostic=True)
    p.insert(1,sideband)
    r=inspect_failure_trace(m,p,g)
    assert not r["trace_consistency_issues"]
    assert r["rejections"][0]["classification"]["numeric_verified"]


def helper_future(**kwargs):
    return {"schema_version":1,"reason_code":"helper_future_frame_discard_timeout",
            "ready_qpc_100ns":10_000_000,"last_frame_qpc_100ns":10_160_000,
            "capture_begin_qpc_100ns":10_050_000,"capture_end_qpc_100ns":10_150_000,
            "discarded_count":3,"parent_receive_qpc_100ns":10_170_000,
            "received_after_ready_deadline":False,**kwargs}


def helper_text(count=3):
    return HELPER_FUTURE_TITLE+f": ready=10000000 frame=10160000 begin=10050000 end=10150000 discarded={count}"


def fake_helper_trace(obj=None,reason_text=None):
    m,p,g=fake_trace(reason_text or helper_text(),diagnostic=True)
    m["helper_sha256"]=STRICT_HELPER_SHA256
    p.insert(1,{"stage":"provider_helper_future_rejection","generation":2,"at":1.15,
                "detail":"strict helper rejected future frame(s); numeric fields retained",
                "helper_future_rejection":obj if obj is not None else helper_future()})
    return m,p,g


def test_helper_future_distinct_class_no_parent_frame_acceptance():
    d=parse_helper_future(helper_future())
    assert d["class"]=="helper_future_frame_discard_timeout" and d["numeric_verified"]
    assert d["frame_after_capture_end_ms"]==1 and d["discarded_count"]==3
    assert d["no_FRAME_acceptance_from_this_receipt"]
    assert not d["deadline_flag_independently_verified"]
    text=parse_failure(helper_text())
    assert text["class"]=="helper_future_timeout_partial_text" and not text["numeric_verified"]


@pytest.mark.parametrize("bad",[
    {"discarded_count":0},{"discarded_count":100001},{"discarded_count":True},
    {"last_frame_qpc_100ns":10_150_000},{"capture_begin_qpc_100ns":9_999_999},
    {"capture_end_qpc_100ns":10_049_999},{"received_after_ready_deadline":1},
    {"reason_code":"frame_after_capture_end"},
])
def test_helper_future_malformed_numeric_never_verified(bad):
    assert not parse_helper_future(helper_future(**bad))["numeric_verified"]


def test_helper_future_equal_begin_end_allowed_but_frame_strictly_future():
    d=parse_helper_future(helper_future(capture_begin_qpc_100ns=10_150_000))
    assert d["numeric_verified"]
    assert not parse_helper_future(helper_future(last_frame_qpc_100ns=10_150_000))["numeric_verified"]


def test_actual_helper_future_structured_event_generator_cpu():
    from openskydive.duplex.wgc_owned_provider import WgcHelperFutureTimeout
    from openskydive.duplex.passive_scene_wgc_tk import status_event
    obj=WgcHelperFutureTimeout(10_000_000,10_160_000,10_050_000,10_150_000,3,10_170_000,False)
    side=status_event("provider_helper_future_rejection",2,obj.diagnostic_record(),1.15)
    m,p,g=fake_trace(str(obj),diagnostic=True)
    m["helper_sha256"]=STRICT_HELPER_SHA256
    p.insert(1,side)
    r=inspect_failure_trace(m,p,g)
    assert not r["trace_consistency_issues"]
    assert r["structured_helper_future_rejection_count"]==1 and r["structured_qpc_rejection_count"]==0
    q=r["rejections"][0]
    assert q["classification"]["numeric_verified"] and q["classification"]["rejection_family"]=="helper_discard_not_parent_frame"
    assert q["diagnostic_source"]=="structured_provider_helper_future_rejection"
    assert not q["helper_rejection_has_FRAME_or_candidate"]


def test_helper_future_requires_pinned_candidate_no_relabel_old_helper():
    m,p,g=fake_helper_trace()
    m["helper_sha256"]="b65b0de36fa539ff96d362d5314732a57ebb51d96c8e57ab9bad3ac82bcddf96"
    r=inspect_failure_trace(m,p,g)
    assert "strict_helper_rejection_not_bound_to_pinned_candidate" in r["trace_consistency_issues"]


def test_helper_future_frame_or_candidate_trace_rejected():
    m,p,g=fake_helper_trace()
    p.insert(1,{"stage":"provider_frame_received","generation":2,"at":1.14,"detail":""})
    r=inspect_failure_trace(m,p,g)
    assert "helper_rejection_has_FRAME_or_candidate_stage" in r["trace_consistency_issues"]
    assert r["rejections"][0]["helper_rejection_has_FRAME_or_candidate"]


def test_helper_future_text_count_mismatch_and_missing_sideband():
    m,p,g=fake_helper_trace(reason_text=helper_text(4))
    r=inspect_failure_trace(m,p,g)
    assert "numeric_rejection_disagrees_across_provider_gui_manifest" in r["trace_consistency_issues"]
    m,p,g=fake_trace(helper_text(),diagnostic=True)
    m["helper_sha256"]=STRICT_HELPER_SHA256
    r=inspect_failure_trace(m,p,g)
    assert "instrumented_qpc_rejection_missing_structured_sideband" in r["trace_consistency_issues"]
    assert not r["rejections"][0]["classification"]["numeric_verified"]


def test_helper_vs_parent_sideband_not_interchangeable():
    m,p,g=fake_helper_trace(reason_text=COMPOUND_TITLE)
    r=inspect_failure_trace(m,p,g)
    assert "helper_vs_parent_rejection_type_conflict" in r["trace_consistency_issues"]
    p.insert(1,{"stage":"provider_qpc_rejection","generation":2,"at":1.14,"detail":"",
                "qpc_rejection":structured(["frame_after_capture_end"],frame=10_160_000)})
    r=inspect_failure_trace(m,p,g)
    assert "duplicate_structured_rejection_sideband" in r["trace_consistency_issues"]


def test_helper_future_parent_receive_after_failure_inconsistent():
    m,p,g=fake_helper_trace(obj=helper_future(parent_receive_qpc_100ns=11_700_000))
    r=inspect_failure_trace(m,p,g)
    assert "reported_receive_tick_after_failure_event" in r["trace_consistency_issues"]
