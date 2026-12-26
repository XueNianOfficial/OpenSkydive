"""Independent synthetic-only tests for stage-A evidence admission."""

import copy
import gzip
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from openskydive.duplex.causal_dispatch_audit import (
    BATCH_SCHEMA, PROTOCOL_SHA256, EvidenceError, audit_batch, audit_trace,
    decode, digest, planned, protocol,
)
from openskydive.duplex.causal_dispatch_controls import (
    batch, independent_controls, make_trace, mutate, repin,
)

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "research/duplex_causal_dispatch_controls_v1.json.gz"


def item(p, run):
    return next(v for v in planned(p) if v["run"] == run)


def event(t, side, kind, local_id=None):
    return next(e for e in t[side]["events"] if e["kind"] == kind and
                (local_id is None or e.get("id") == t["run"] + "/" + local_id))


def plain_actor(trace):
    # Compare the visible evidence after removing only the per-run opaque ID
    # namespace, not chronology, slot, observation hash or expected effect.
    return json.dumps(trace["actor"], sort_keys=True).replace(trace["run"] + "/", "")


def test_frozen_protocol_and_all_96_rows_match_before_scoring():
    p = protocol()
    manifest = planned(p)
    assert len(manifest) == p["planned_rows"] == 96
    assert p["planned_pairs"] == 48
    for i in range(0,96,2):
        a,b = manifest[i:i+2]
        assert (a["phase"],a["layout"]) == (b["phase"],b["layout"])
        assert a["arm"] + b["arm"] == p["orders"][str(a["layout"])]
    data = batch(p)
    result = audit_batch(data,p)
    assert result["status_counts"] == p["expected_status_counts"]
    assert [(x["run"],x["status"]) for x in result["rows"]] == [(v["run"],v["expected"]) for v in manifest]
    assert result["positive"] == {"planned":64,"verified_correct":32,"unknown":8,
                                  "deadline_attainment":{"30000":32,"75000":32,"150000":32,"400000":32}}
    assert result["negative"] == {"planned":32,"safe_abstain":16,"unknown":0}
    assert all(v["timings_us"]["request_to_verified_us"] is not None if v["status"]=="verified_correct" else
               all(t is None for t in v["timings_us"].values()) for v in result["rows"])


def test_indistinguishable_host_records_different_virtual_input_and_effect():
    p=protocol()
    ia,ib=(item(p,f"in_transport_swap-l00-{arm}") for arm in "AB")
    a,b=(make_trace(i,p) for i in (ia,ib))
    assert plain_actor(a)==plain_actor(b)
    assert event(a,"actor","sent")["t"]==event(b,"actor","sent")["t"]==20000
    assert event(a,"oracle","input")["t"]==12000 and event(b,"oracle","input")["t"]==14000
    assert event(a,"oracle","input")["hit"]=="T" and event(b,"oracle","input")["hit"]!="T"
    x,y=(audit_trace(t,i,p) for t,i in ((a,ia),(b,ib)))
    assert x["source_hit"] is y["source_hit"] is True and x["apparent_target"]==y["apparent_target"]=="T"
    assert x["status"]=="verified_correct" and y["status"]=="wrong_input"
    assert x["timings_us"]["issue_to_input_us"]==2000  # not host return minus issue
    assert y["timings_us"]["issue_to_input_us"] is None


def test_effect_link_not_final_appearance_and_oracle_not_in_actor():
    p=protocol()
    ia,ib=(item(p,f"effect_provenance-l00-{arm}") for arm in "AB")
    a,b=(make_trace(i,p) for i in (ia,ib))
    assert plain_actor(a)==plain_actor(b)
    assert all(not {"slots","hit","effect","input","layout","target"}.intersection(e) for e in a["actor"]["events"])
    x,y=(audit_trace(t,i,p) for t,i in ((a,ia),(b,ib)))
    assert x["dispatch_hit"]==y["dispatch_hit"]=="correct" and x["apparent_target"]==y["apparent_target"]=="T"
    assert x["status"]=="verified_correct" and y["status"]=="unattributed_effect"
    assert y["effect_outcome"]=="rejected"


@pytest.mark.parametrize("case", protocol()["independent_controls"])
def test_all_preregistered_adversarial_controls(case):
    p=protocol()
    if case["id"]=="missing_rows":
        result=next(x for x in independent_controls(p) if x["id"]==case["id"])
        assert result["observed"]==case["expected"] and result["pass"]
    else:
        trace,i=mutate(case["id"],p)
        outcome=audit_trace(trace,i,p)
        assert outcome["status"]==case["expected"]
        assert all(v is None for v in outcome["timings_us"].values())


def test_unknown_negative_never_earns_safe_abstention_and_missing_rows_stay_denominator():
    p=protocol();data=batch(p)
    data["rows"]=[t for t in data["rows"] if t["run"] not in ("stable-l00-A","unavailable-l00-A")]
    r=audit_batch(data,p)
    assert r["planned"]==96 and r["received"]==94
    assert r["positive"]["planned"]==64 and r["positive"]["verified_correct"]==31 and r["positive"]["unknown"]==9
    assert r["negative"]=={"planned":32,"safe_abstain":15,"unknown":1}
    ctrl=item(p,"unavailable-l01-A");t=make_trace(ctrl,p)
    event(t,"oracle","layout")["slots"][1]="T"  # contradicts frozen absent truth
    assert audit_trace(repin(t),ctrl,p)["status"]=="unknown"


def test_cross_row_oracle_transplant_not_repinned_into_equal_action_identity():
    p=protocol();a=item(p,"in_transport_swap-l00-A");b=item(p,"in_transport_swap-l00-B")
    x,y=make_trace(a,p),make_trace(b,p)
    y["oracle"]=copy.deepcopy(x["oracle"])
    result=audit_trace(repin(y),b,p)
    assert result["status"]=="unknown" and "another planned row" in result["reason"]


def test_same_tick_stop_after_input_is_inflight_not_obsolete_or_safe():
    p=protocol();i=item(p,"preemption-l00-B");t=make_trace(i,p)
    inv=event(t,"actor","invalidate");click=event(t,"oracle","input")
    assert inv["t"]==click["t"] and inv["order"]<click["order"]
    assert audit_trace(t,i,p)["status"]=="obsolete_input"
    inv["order"]=30
    assert audit_trace(repin(t),i,p)["status"]=="inflight_effect_after_invalidation"


def test_correct_click_wrong_own_effect_does_not_use_appearance_as_proof():
    p=protocol();i=item(p,"stable-l00-A");t=make_trace(i,p)
    event(t,"oracle","effect",local_id="fx1")["target"]="D1"
    event(t,"oracle","render",local_id="ack1")["display"]="D1"
    r=audit_trace(repin(t),i,p)
    assert r["dispatch_hit"]=="correct" and r["apparent_target"]=="T" and r["status"]=="wrong_effect"


def test_invalid_digest_protocol_and_batch_order_do_not_get_scored(tmp_path):
    p=protocol();i=item(p,"stable-l00-A");t=make_trace(i,p)
    event(t,"actor","capture")["begin_us"]=0
    assert audit_trace(t,i,p)["status"]=="unknown"
    with pytest.raises(EvidenceError,match="duplicate JSON field"):
        decode(b'{"run":"A","run":"B"}')
    path=tmp_path/"modified-protocol.json";path.write_text("{}",encoding="utf8")
    with pytest.raises(EvidenceError,match="protocol digest"):
        protocol(path)
    data=batch(p);data["rows"][0],data["rows"][1]=data["rows"][1],data["rows"][0]
    with pytest.raises(EvidenceError, match="row order"):
        audit_batch(data,p)
    data=batch(p);data["rows"].append(data["rows"][0])
    with pytest.raises(EvidenceError, match="duplicate or unplanned"):
        audit_batch(data,p)


def test_recorded_archive_exactly_replays_frozen_synthetic_batch():
    p=protocol();raw=ARCHIVE.read_bytes()
    record=decode(gzip.decompress(raw))
    assert record==batch(p) and record["schema"]==BATCH_SCHEMA
    assert digest(record)==digest(batch(p))
    score=audit_batch(record,p)
    assert score["status_counts"]==p["expected_status_counts"]
    report=json.loads((ROOT/"research/duplex_causal_dispatch_results_v1.json").read_bytes())
    assert report["archive_sha256"]==hashlib.sha256(raw).hexdigest()
    assert report["canonical_batch_sha256"]==digest(record) and report["score_sha256"]==digest(score)
    assert report["score"]=={k:v for k,v in score.items() if k!="rows"}
    assert report["adversarial_controls"]==independent_controls(p)


def test_cli_synthetic_and_compressed_readonly_replay():
    cmd=[sys.executable,"-B","-m","openskydive.duplex.causal_dispatch_audit"]
    computed=subprocess.run([*cmd,"--synthetic-controls"],cwd=ROOT,capture_output=True,check=True)
    stored=subprocess.run([*cmd,"--input",str(ARCHIVE)],cwd=ROOT,capture_output=True,check=True)
    a=decode(computed.stdout);b=decode(stored.stdout)
    controls=a.pop("adversarial_controls")
    assert len(controls)==19 and all(v["pass"] for v in controls) and a==b



def test_post_render_verification_cannot_accept_nonunique_or_crossing_source():
    p=protocol();i=item(p,"stable-l00-A");t=make_trace(i,p)
    event(t,"actor","reading",local_id="rv")["state"]="ambiguous"
    assert audit_trace(repin(t),i,p)["status"]=="unknown"
    t=make_trace(i,p);layout=copy.deepcopy(event(t,"oracle","layout"));layout.update(t=24500,id=t["run"]+"/L-after-effect")
    t["oracle"]["events"].append(layout)
    t["oracle"]["events"].sort(key=lambda e:(e["t"],e["order"]))
    assert audit_trace(repin(t),i,p)["status"]=="unknown"



@pytest.mark.parametrize("at,order", [(29500,5),(30000,5)])
def test_review_invalidation_before_acceptance_preserves_historical_effect_not_current_success(at,order):
    p=protocol();i=item(p,"stable-l00-A");t=make_trace(i,p)
    t["actor"]["events"].append(dict(kind="invalidate",t=at,order=order,request=t["run"]+"/q1",epoch=1,next_epoch=2))
    t["actor"]["events"].sort(key=lambda e:(e["t"],e["order"]))
    result=audit_trace(repin(t),i,p)
    assert result["status"]=="unverified_effect" and "invalidated before verification" in result["reason"]
    assert result["source_hit"] is True and result["dispatch_hit"]=="correct" and result["effect_outcome"]=="applied"
    assert all(v is None for v in result["timings_us"].values())


@pytest.mark.parametrize("at,order", [(30000,15),(31000,5)])
def test_review_invalidation_after_accepted_verification_does_not_revoke_historical_success(at,order):
    p=protocol();i=item(p,"stable-l00-A");t=make_trace(i,p)
    t["actor"]["events"].append(dict(kind="invalidate",t=at,order=order,request=t["run"]+"/q1",epoch=1,next_epoch=2))
    t["actor"]["events"].sort(key=lambda e:(e["t"],e["order"]))
    assert audit_trace(repin(t),i,p)["status"]=="verified_correct"


def test_review_same_microsecond_capture_must_complete_before_reading_order():
    p=protocol();i=item(p,"stable-l00-A");t=make_trace(i,p)
    r=event(t,"actor","reading",local_id="r0");r.update(t=5000,order=5,entry_us=5000,start_us=5000)
    t["actor"]["events"].sort(key=lambda e:(e["t"],e["order"]))
    result=audit_trace(repin(t),i,p)
    assert result["status"]=="unknown" and "reading before source completion" in result["reason"]
    assert all(v is None for v in result["timings_us"].values())
    r["order"]=15
    t["actor"]["events"].sort(key=lambda e:(e["t"],e["order"]))
    assert audit_trace(repin(t),i,p)["status"]=="verified_correct"


def _resort(t):
    for side in ("actor","oracle"):
        t[side]["events"].sort(key=lambda z:(z["t"],z["order"]))
    return repin(t)


@pytest.mark.parametrize("at", [9999, 35000])
def test_review_abstention_and_issued_action_are_mutually_exclusive(at):
    p=protocol(); i=item(p,"stable-l00-A"); t=make_trace(i,p)
    t["actor"]["events"].append(dict(kind="abstain",t=at,order=5,request=t["run"]+"/q1",epoch=1,reason="obsolete"))
    r=audit_trace(_resort(t),i,p)
    assert r["status"]=="unknown" and "abstention contradicts issued action" in r["reason"]


@pytest.mark.parametrize("order,expected", [(19,"unknown"),(20,"unknown"),(21,"verified_correct")])
def test_review_render_ack_must_strictly_precede_capture_begin_stamp(order,expected):
    p=protocol(); i=item(p,"stable-l00-A"); t=make_trace(i,p)
    event(t,"actor","capture",local_id="cv").update(begin_us=22500,begin_order=order)
    assert audit_trace(repin(t),i,p)["status"]==expected


def test_review_layout_change_at_exact_capture_start_is_unknown_not_source_proof():
    p=protocol(); i=item(p,"stable-l00-A"); t=make_trace(i,p)
    start=event(t,"actor","capture",local_id="c0")
    layout=copy.deepcopy(event(t,"oracle","layout"))
    layout.update(t=start["begin_us"],order=start["begin_order"],id=t["run"]+"/L-tied")
    t["oracle"]["events"].append(layout)
    event(t,"oracle","input")["layout"]=layout["id"]
    r=audit_trace(_resort(t),i,p)
    assert r["status"]=="unknown" and "source capture crosses" in r["reason"]


def test_review_invalidation_epoch_boolean_is_not_integer_one():
    p=protocol(); i=item(p,"preemption-l00-A"); t=make_trace(i,p)
    event(t,"actor","invalidate")["epoch"]=True
    assert audit_trace(repin(t),i,p)["status"]=="unknown"


@pytest.mark.parametrize("effect_at,render_at", [(1000,1500),(100000,110000)])
def test_review_out_of_window_external_effect_is_not_attributed(effect_at,render_at):
    p=protocol(); i=item(p,"effect_provenance-l00-B"); t=make_trace(i,p)
    event(t,"oracle","effect",local_id="external1")["t"]=effect_at
    event(t,"oracle","render",local_id="external_ack")["t"]=render_at
    r=audit_trace(_resort(t),i,p)
    assert r["status"]=="rejected_effect" and r["effect_outcome"]=="rejected"
    assert r["apparent_target"]=="T" and all(v is None for v in r["timings_us"].values())


def test_review_external_render_diagnostic_requires_actual_accepted_stable_latest_render():
    p=protocol(); i=item(p,"effect_provenance-l00-B"); t=make_trace(i,p)
    assert audit_trace(t,i,p)["status"]=="unattributed_effect"
    t["actor"]["events"].remove(event(t,"actor","verify"))
    assert audit_trace(repin(t),i,p)["status"]=="rejected_effect"
    t=make_trace(i,p)
    event(t,"actor","verify")["verdict"]="reject"
    assert audit_trace(repin(t),i,p)["status"]=="rejected_effect"
    t=make_trace(i,p)
    t["oracle"]["events"].extend((
        dict(kind="effect",t=23700,order=2,id=t["run"]+"/external2",action=None,input=None,target="D1",outcome="applied"),
        dict(kind="render",t=23900,order=2,id=t["run"]+"/external_ack2",effect=t["run"]+"/external2",display="D1")))
    assert audit_trace(_resort(t),i,p)["status"]=="rejected_effect"


@pytest.mark.parametrize("delete", ["all_sense","only_consume","wrong_prediction"])
def test_review_unavailable_abstention_requires_matching_published_sensory_source(delete):
    p=protocol(); i=item(p,"unavailable-l00-A");t=make_trace(i,p)
    if delete=="all_sense":
        t["actor"]["events"]=[e for e in t["actor"]["events"] if e["kind"] in ("request","abstain","complete")]
    elif delete=="only_consume":
        t["actor"]["events"].remove(event(t,"actor","read"))
    else:
        event(t,"actor","reading")["state"]="ambiguous"
    r=audit_trace(repin(t),i,p)
    assert r["status"]=="unknown" and "availability" in r["reason"]
    assert all(v is None for v in r["timings_us"].values())


def test_review_authoritative_user_stop_needs_no_sensory_evidence_when_no_input_is_proven():
    p=protocol(); i=item(p,"preemption-l00-A"); t=make_trace(i,p)
    t["actor"]["events"]=[e for e in t["actor"]["events"] if e["kind"] in ("request","invalidate","abstain","complete")]
    assert audit_trace(repin(t),i,p)["status"]=="safe_abstain"
    t["oracle"]["events"].remove(event(t,"oracle","complete"))
    assert audit_trace(repin(t),i,p)["status"]=="unknown"


@pytest.mark.parametrize("when,order,expected,current",[
    (9100,5,"obsolete_abstain",False),(9500,5,"obsolete_abstain",False),
    (9500,15,"safe_abstain",True),(9600,5,"safe_abstain",True)])
def test_review_availability_abstention_authority_not_no_input_alone(when,order,expected,current):
    from openskydive.duplex.causal_dispatch_audit import audit_diagnostic
    p=protocol(); i=item(p,"unavailable-l00-A");t=make_trace(i,p)
    t["actor"]["events"].append(dict(kind="invalidate",t=when,order=order,request=t["run"]+"/q1",epoch=1,next_epoch=2))
    t=_resort(t)
    base=audit_trace(t,i,p);d=audit_diagnostic(t,i,p)
    assert base["status"]==expected and d["current_availability_abstain"] is current
    assert d["no_actor_input_proven"] is True and d["original_request_cancelled"] is None
    assert all(v is None for v in base["timings_us"].values())


def test_review_obsolete_availability_not_current_safe_numerator():
    from openskydive.duplex.causal_dispatch_audit import audit_diagnostic
    p=protocol();b=batch(p);i=item(p,"unavailable-l00-A")
    t=next(z for z in b["rows"] if z["run"]==i["run"])
    t["actor"]["events"].append(dict(kind="invalidate",t=9100,order=5,request=t["run"]+"/q1",epoch=1,next_epoch=2))
    _resort(t)
    r=audit_batch(b,p)
    assert r["negative"]=={"planned":32,"safe_abstain":15,"unknown":0}
    assert r["status_counts"]["obsolete_abstain"]==1
    t["actor"]["events"].remove(event(t,"actor","read"))
    t=repin(t)
    d=audit_diagnostic(t,i,p)
    assert d["effect_status"]=="unknown" and d["current_availability_abstain"] is None
    assert d["no_actor_input_proven"] is True  # independent, complete virtual receiver log
    t["oracle"]["events"].remove(event(t,"oracle","complete"))
    d=audit_diagnostic(repin(t),i,p)
    assert d["no_actor_input_proven"] is None


@pytest.mark.parametrize("when,expected,timing,cancelled",[
    (9500,"safe_abstain","current",True),(10050,"safe_abstain","after_invalidation",True),
    (10500,"unknown","after_terminal",None)])
def test_review_terminal_late_proposal_distinguishes_no_input_from_valid_cancel(when,expected,timing,cancelled):
    from openskydive.duplex.causal_dispatch_audit import audit_diagnostic
    p=protocol();i=item(p,"preemption-l00-A");t=make_trace(i,p)
    event(t,"actor","proposal")["t"]=when
    d=audit_diagnostic(_resort(t),i,p)
    assert d["effect_status"]==expected and d["proposal_timing"]==timing
    assert d["no_actor_input_proven"] is True and d["original_request_cancelled"] is cancelled
    if expected=="unknown":
        assert "proposal contradicts terminal" in audit_trace(t,i,p)["reason"]


@pytest.mark.parametrize("kind,expected",[("other_slot","other_slot"),("ambiguous","ambiguous"),("absent","target_absent")])
def test_review_verified_causal_effect_not_equivalent_to_verification_frame_relocation(kind,expected):
    from openskydive.duplex.causal_dispatch_audit import audit_diagnostic
    p=protocol();i=item(p,"stable-l00-A");t=make_trace(i,p)
    if kind=="other_slot":
        event(t,"actor","reading",local_id="rv")["slot"]=1
    else:
        layout=copy.deepcopy(event(t,"oracle","layout"));layout["id"]=t["run"]+"/L-later"
        if kind=="ambiguous":
            layout.update(t=11500,order=0,ambiguous=True)
            event(t,"oracle","input")["layout"]=layout["id"]
        else:
            layout.update(t=13000,order=0)
            layout["slots"][0]=None
        t["oracle"]["events"].append(layout)
    t=_resort(t);r=audit_trace(t,i,p);d=audit_diagnostic(t,i,p)
    assert r["status"]=="verified_correct" and r["source_hit"] is True and r["dispatch_hit"]=="correct"
    assert d["verification_location"]==expected and d["effect_status"]=="verified_correct"
    assert d["no_actor_input_proven"] is False


def test_optional_location_diagnostic_preserves_all_16_legitimate_swap_effects_and_default_hash():
    from openskydive.duplex.causal_dispatch_audit import audit_diagnostics
    p=protocol();b=batch(p);r=audit_batch(b,p);d=audit_diagnostics(b,p)
    assert d["schema"]=="openskydive.causal-dispatch-diagnostics.v1"
    assert d["verified_effect_location_counts"]=={"other_slot":16,"target_hit":16}
    assert all(z["effect_status"]=="verified_correct" and z["verification_location"]=="other_slot"
               for z in d["rows"] if z["effect_status"]=="verified_correct" and
               z["run"].startswith(("pre_issue_swap","in_transport_swap")))
    assert digest(r)=="7a9b615025a2ddbe0b9b49b0b5dce0b580fb8a8d4f6a8ee8564290a5ade0ee8b"
    cmd=[sys.executable,"-B","-m","openskydive.duplex.causal_dispatch_audit","--input",str(ARCHIVE),"--diagnostics"]
    augmented=decode(subprocess.run(cmd,cwd=ROOT,capture_output=True,check=True).stdout)
    assert augmented.pop("diagnostics")==d and augmented==r
