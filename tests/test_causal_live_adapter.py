"""Prospective Stage B controls and isolated mutations of the frozen virtual archive."""

import copy
import gzip
import hashlib
import json
from pathlib import Path

import pytest

from openskydive.duplex.causal_dispatch_audit import decode,digest,EvidenceError
from openskydive.duplex.causal_live_audit import audit_trace,audit_batch,protocol,planned,PROTOCOL_SHA,SCHEMA

ROOT=Path(__file__).resolve().parents[1]
ARCHIVE=ROOT/"research/duplex_causal_live_adapter_controls_v1.json.gz"
P=protocol()


@pytest.fixture(scope="module")
def record():
    raw=ARCHIVE.read_bytes()
    batch=decode(gzip.decompress(raw))
    return raw,batch


def get(record,phase,layout="0",repeat=0):
    item=next(i for i in planned(P) if (i["phase"],i["layout"],i["repeat"])==(phase,layout,repeat))
    return copy.deepcopy(next(x for x in record[1]["rows"] if x["run"]==item["run"])),item


def evt(t,k):
    return next(x for x in t["oracle"]["events"] if x["kind"]==k)


def add(t,*events):
    t["oracle"]["events"].extend(events)
    t["oracle"]["events"].sort(key=lambda e:e["at"])


def pin(t):
    t["actor_sha256"]=digest(t["actor"])
    t["oracle_sha256"]=digest(t["oracle"])
    return t


def status(t,i):
    r=audit_trace(pin(t),i,P)
    return r["status"]


def middle(a,b):
    assert b-a>0.000004,(a,b)
    return (a+b)/2


def test_frozen_complete_and_per_row_expected(record):
    raw,batch=record
    score=audit_batch(batch,P)
    assert score["status_counts"]==P["expected_counts"]
    assert score["planned"]==score["received"]==36
    assert score["positive"]=={"planned":24,"verified_correct":4,"unknown":8}
    assert score["negative"]=={"planned":12,"safe_abstain":8,"unknown":0}
    assert [(r["run"],r["status"]) for r in score["rows"]]==[(i["run"],i["expected"]) for i in planned(P)]
    assert all(row["actor"]["complete"] and row["actor"]["errors"]==[] for row in batch["rows"])
    report=json.loads((ROOT/"research/duplex_causal_live_adapter_results_v1.json").read_bytes())
    assert report["archive_sha256"]==hashlib.sha256(raw).hexdigest()
    assert report["canonical_batch_sha256"]==digest(batch) and report["score_sha256"]==digest(score)
    assert report["score"]=={k:v for k,v in score.items() if k!="rows"}


def test_real_version_not_vision_generation_and_fake_oracle_independent(record):
    t,i=get(record,"stable")
    a=t["actor"]
    prop=a["proposal"]
    r=a["reads"][prop["read"]]
    assert len(a["boundaries"])==2 and a["accepted"]["generation"]>r["generation"]
    assert prop["version"]==a["accepted"]["version_at_return"]==1
    assert a["accepted"]["generation"]!=a["accepted"]["version_at_return"]
    assert all(not {"layout","hit","input_id","effect_id","render_id","target"}.intersection(z) for z in a["readings"])
    assert a["actions"][0]["issue"]<evt(t,"input")["at"]<a["actions"][0]["sent"]
    assert evt(t,"input")["id"]!=evt(t,"effect")["id"]!=evt(t,"render")["id"]
    assert status(t,i)=="verified_correct"


def test_source_swap_and_actual_consumer_after_return(record):
    for layout in ("0","1"):
        t,i=get(record,"transport_swap",layout)
        r=audit_trace(t,i,P)
        assert r["source_hit"] is True and r["actual_hit"]=="B" and r["status"]=="wrong_input"
        a=t["actor"]; vr=a["reads"][a["accepted"]["read"]]
        assert vr["after"]==a["actions"][0]["sent"] and vr["source"]>a["reads"][a["initial_read"]]["source"]
        assert vr["generation"]==a["accepted"]["generation"]
        assert a["accepted"]["verdict"]=="retry"


def test_frozen_stop_controls_and_external_render(record):
    t,i=get(record,"late_guard_stop")
    assert t["actor"]["guard"][0]["result"] is False and not any(x["kind"]=="input" for x in t["oracle"]["events"])
    assert status(t,i)=="safe_abstain"
    t,i=get(record,"early_guard_stop")
    assert t["actor"]["guard"][0]["result"] is True and t["actor"]["requests"][0]["invalidated_at"]<evt(t,"input")["at"]
    assert status(t,i)=="obsolete_input"
    t,i=get(record,"posteffect_stop")
    r=audit_trace(t,i,P)
    assert r["actual_hit"]=="A" and r["effect_outcome"]=="applied" and r["apparent_verdict"]=="accept"
    assert r["status"]=="unverified_effect" and r["selected_version"]==1
    t,i=get(record,"external_render")
    r=audit_trace(t,i,P)
    assert r["actual_hit"]=="A" and r["effect_outcome"]=="rejected" and r["apparent_verdict"]=="accept"
    assert r["status"]=="unattributed_effect"


@pytest.mark.parametrize("name",P["additional_mutations"])
def test_frozen_additional_cases(record,name):
    if name=="missing_row":
        b=copy.deepcopy(record[1]);b["rows"]=[x for x in b["rows"] if x["run"]!="stable-l0-r0"]
        s=audit_batch(b,P)
        assert s["planned"]==36 and s["received"]==35 and s["positive"]["planned"]==24
        assert s["positive"]["verified_correct"]==3 and s["positive"]["unknown"]==9
        return
    if name=="duplicate_row":
        b=copy.deepcopy(record[1]);b["rows"].append(copy.deepcopy(b["rows"][0]))
        with pytest.raises(EvidenceError,match="duplicate"):
            audit_batch(b,P)
        return
    t,i=get(record,"stable")
    a=t["actor"]; o=t["oracle"]; act=a["actions"][0]; initial=a["reads"][a["initial_read"]]
    expected="unknown"
    if name=="unknown_clock":
        o["clock"]="unmapped"
    elif name in ("duplicate_input_id","multiple_distinct_input"):
        x=copy.deepcopy(evt(t,"input"))
        x["at"]=middle(x["at"],evt(t,"effect")["at"])
        if name=="multiple_distinct_input":
            x["id"]=t["run"]+"/input/second"
            expected="duplicate_input"
        add(t,x)
    elif name=="duplicate_effect_id":
        x=copy.deepcopy(evt(t,"effect"))
        x["at"]=middle(x["at"],evt(t,"render")["at"]);add(t,x)
    elif name=="wrong_input_hit":
        evt(t,"input")["hit"]="B"
    elif name=="wrong_effect_cause":
        evt(t,"effect")["input"]=t["run"]+"/input/missing"
    elif name in ("publication_missing","terminal_consumed"):
        x=next(e for e in a["publications"] if e["seq"]==initial["seq"])
        if name=="publication_missing":
            a["publications"].remove(x)
        else:
            x.update(status="terminal_unpublished",terminal_at=x.pop("published_at"),terminal_reason="closing",closing=True)
    elif name=="generation_rebound":
        initial["generation"]+=1
    elif name=="version_rebound":
        a["proposal"]["version"]=2
    elif name=="capture_identity_rebound":
        a["captures"][initial["source"]-1]["id"]=t["run"]+"/capture/missing"
    elif name=="verification_before_render":
        c=a["captures"][a["accepted"]["seq"]-1]
        sample=next(x for x in o["events"] if x["kind"]=="sample" and x["seq"]==c["seq"])
        evt(t,"render")["at"]=middle(c["start"],sample["at"])
        o["events"].sort(key=lambda e:e["at"])
    elif name=="stop_before_final_accept":
        # Move the actual frozen stop phase's invalidation later, rather
        # than inserting a stop into a phase contract that forbids one.
        t,i=get(record,"posteffect_stop"); a=t["actor"]
        stop=middle(a["reads"][a["accepted"]["read"]]["end"],a["accepted"]["at"])
        a["requests"][0].update(end=stop,invalidated_at=stop)
        a["requests"][1].update(submitted_at=stop,registered_at=stop)
        a["demands"]=[d for d in a["demands"] if d[1]==1]+[[stop,2,None]]
        for reading in a["readings"]:
            prior=[d for d in a["demands"] if d[0]<=reading["entry"]]
            reading["version_at_entry"],reading["goal_at_entry"]=prior[-1][1:] if prior else [0,None]
        a["accepted"]["version_at_return"]=2
        expected="unverified_effect"
    elif name=="actor_complete_missing":
        del a["complete"]
    elif name=="oracle_complete_missing":
        o["events"].remove(evt(t,"complete"))
    elif name=="capture_layout_crossing":
        c=a["captures"][initial["source"]-1]
        sample=next(x for x in o["events"] if x["kind"]=="sample" and x["seq"]==c["seq"])
        new=copy.deepcopy(evt(t,"layout")); new["id"]=t["run"]+"/layout/cross"
        new["at"]=middle(c["start"],sample["at"])
        for e in o["events"]:
            if e["kind"] in ("sample","input") and e["at"]>new["at"]:
                e["layout"]=new["id"]
        add(t,new)
    elif name=="cross_row_id":
        a["proposal"]["id"]="external-run/action/0"
    elif name=="missing_transport_guard":
        a["guard"].clear()
    elif name=="false_guard_but_input":
        t,i=get(record,"early_guard_stop");a=t["actor"]
        g=a["guard"][0];g.update(at=middle(a["requests"][0]["invalidated_at"],evt(t,"input")["at"]),current=2,result=False)
    elif name=="render_overwritten":
        old=evt(t,"render")
        vc=a["captures"][a["accepted"]["seq"]-1]
        t1=middle(old["at"],vc["start"]); t2=middle(t1,vc["start"])
        id=t["run"]+"/external-effect"
        add(t,dict(kind="effect",at=t1,id=id,input=None,action=None,target="A",outcome="applied"),
              dict(kind="render",at=t2,id=t["run"]+"/external-render",effect=id,display="A"))
    else:
        raise AssertionError(name)
    assert status(t,i)==expected,name


def test_external_diagnostic_cannot_explain_an_earlier_or_overwritten_capture(record):
    # A later uncorrelated render need not be the source of an accepted view.
    # Keep all samples consistent with the external effect's pixel commit,
    # and move only its independent render ACK after actual acceptance.
    t,i=get(record,"external_render")
    assert status(t,i)=="unattributed_effect"
    a=t["actor"]
    ack=evt(t,"render")
    ack["at"]=middle(a["accepted"]["at"],a["accepted"]["return_at"])
    t["oracle"]["events"].sort(key=lambda e:e["at"])
    assert status(t,i)=="rejected_effect"
    # Two independent render ACKs of the same goal are not equivalent to
    # unique evidence that one of them explained a crossing capture.
    t,i=get(record,"external_render"); a=t["actor"]
    c=a["captures"][a["accepted"]["seq"]-1]
    sample=next(z for z in t["oracle"]["events"] if z["kind"]=="sample" and z["seq"]==c["seq"])
    t1=middle(c["start"],sample["at"]); t2=middle(t1,sample["at"])
    id=t["run"]+"/unrelated"
    add(t,dict(kind="effect",at=t1,id=id,input=None,action=None,target="A",outcome="applied"),
          dict(kind="render",at=t2,id=t["run"]+"/unrelated-ack",effect=id,display="A"))
    assert status(t,i)=="rejected_effect"


def test_wrong_phase_stop_mutation_retained_as_uncertified_source_mismatch(record):
    # The first authored mutation used stable even though its frozen phase
    # explicitly disallows a stop. Preserve that exact negative fixture
    # separately from the coherent posteffect_stop temporal test.
    t,i=get(record,"stable"); a=t["actor"]
    stop=middle(a["reads"][a["accepted"]["read"]]["end"],a["accepted"]["at"])
    a["requests"][0].update(end=stop,invalidated_at=stop)
    a["requests"].append({"version":2,"purpose":"virtual_stop","submitted_at":stop,
                          "registered_at":stop,"invalidated_at":None})
    a["demands"]=[d for d in a["demands"] if d[0]<stop]+[[stop,2,None]]
    a["accepted"]["version_at_return"]=2
    r=audit_trace(pin(t),i,P)
    assert r["status"]=="unknown" and "wrong frozen stop condition" in r["reason"]


@pytest.mark.parametrize("field", ["command_version","boundary_version","accept_return_version"])
def test_review_bool_alias_cannot_certify_actual_request_version(record,field):
    t,i=get(record,"stable");a=t["actor"]
    if field=="command_version":
        row,key=a["commands"][0],"version"
    elif field=="boundary_version":
        row,key=a["boundaries"][0],"version"
    else:
        row,key=a["accepted"],"version_at_return"
    assert row[key]==1 and type(row[key]) is int and status(t,i)=="verified_correct"
    row[key]=True
    assert status(t,i)=="unknown"
    row[key]=1
    assert status(t,i)=="verified_correct"
