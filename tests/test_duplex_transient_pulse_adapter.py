import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from openskydive.duplex.transient_pulse_adapter import adapt, digest

ROOT=Path(__file__).resolve().parents[1]
GOAL=digest("synthetic target")
CLOCK=digest("synthetic monotonic clock")


def example():
    plan=[{"id":"p1","order":"AB","nominal_us":40000,"goal_sha256":GOAL},
          {"id":"p2","order":"BA","nominal_us":40000,"goal_sha256":GOAL}]
    m={"schema":"openskydive.transient-windows.v1","evidence_label":"synthetic",
       "clock_sha256":digest("clock contract"),"observer_sha256":digest("independent observer"),
       "fixture_sha256":digest("fixture"),"policies":{a:digest(a) for a in "AB"},
       "exposure_tolerance_us":1500,"timestamp_error_us":1,"pairs":plan}
    contract={"schema":"openskydive.pulse-exchange-contract.v1",
              "audit_manifest_sha256":digest(m),"producer_sha256":digest("producer"),
              "mapping_receipt_sha256":digest("semantic proof"),"clock_receipt_sha256":digest("clock proof"),
              "annotation_receipt_sha256":digest("observer proof"),"source_clock_error_us":0,
              "timestamp_unit":"decimal_ms_text","readiness":"explicit"}
    rows=[]
    for spot,p in enumerate(plan):
        for a in p["order"]:
            # Distinct windows in same reported mode-level session.
            b=100*spot
            sess=digest("parent-"+a)
            rows.append({"pair":p["id"],"arm":a,"origin_session_sha256":sess,
                         "episode_sha256":digest(p["id"]+a),"window_index":spot,
                         "completeness_sha256":digest("complete"+p["id"]+a),"clock_sha256":CLOCK,
                         "windows":{"begin":str(b+5),"ack":str(b+10),"until":str(b+40),
                                    "end_kind":"next_mutation" if spot==0 else "observation_end",
                                    "clock_sha256":CLOCK},
                         "captures":[{"source":1+spot*100,"start":str(b+15),"end":str(b+20),"clock_sha256":CLOCK}],
                         "readings":[{"seq":1+spot*100,"source":1+spot*100,"start":str(b+21),"end":str(b+25),
                                      "ready":str(b+27),"clock_sha256":CLOCK,"observed_sha256":GOAL,
                                      "annotation_sha256":digest("annotation")}]})
    return {"schema":"openskydive.pulse-exchange.v1","contract":contract,
            "audit_manifest":m,"completed":rows,"stop":None}


def pins(d):
    raw=json.dumps(d).encode()
    return raw,digest(d["contract"]),hashlib.sha256(raw).hexdigest()


def run(d):
    raw,c,e=pins(d)
    return adapt(raw,contract_sha256=c,export_sha256=e)


def test_preserve_parent_session_descriptive_pair_stats():
    d=example()
    r=run(d)
    assert r["status"]=="reported_only"
    assert r["original_sessions"]==2 and r["correlated_window_reuse"]
    assert not r["independent_trials_claimed"]
    assert r["score"]["descriptive_matched_pair_outcomes"]=={"both":2}
    assert "matched_pair_outcomes" not in r["score"]
    assert r["source_joins"][0]["joins"][0]["source"]==1


def test_cached_read_does_not_retime_source():
    d=example()
    row=d["completed"][0]
    row["captures"][0].update(start="7.500",end="9.500")
    row["readings"].append(dict(row["readings"][0],seq=2,ready="29"))
    r=run(d)
    assert r["score"]["trials"][0]["strict"] is False
    assert r["score"]["trials"][0]["frame_diagnostics"]=={"outside":2}
    assert [j["source"] for j in r["source_joins"][0]["joins"]]==[1,1]


def test_out_of_order_source_consumption_join_not_false_fresh():
    d=example()
    row=d["completed"][0]
    row["captures"].append(dict(row["captures"][0],source=2,start="30",end="31"))
    row["readings"]= [
        dict(row["readings"][0],seq=1,source=2,start="32",end="33",ready="34",
             observed_sha256=digest("wrong")),
        dict(row["readings"][0],seq=2,source=1,start="35",end="36",ready="45"),
    ]
    r=run(d)
    assert r["score"]["trials"][0]["strict"] is False
    assert r["score"]["trials"][0]["frame_diagnostics"]=={"late":1,"other_semantics":1}
    assert [j["reading_seq"] for j in r["source_joins"][0]["joins"]]==[2,1]


def test_same_raw_source_across_windows_must_preserve_identity():
    d=example()
    first,second=d["completed"][1],d["completed"][2]  # same origin B
    second["captures"]=[dict(first["captures"][0])]
    second["readings"]=[dict(first["readings"][0])]
    r=run(d)
    assert r["score"]["trials"][2]["strict"] is False
    assert r["score"]["trials"][2]["frame_diagnostics"]=={"outside":1}
    # A relabeled capture using same global source ID becomes invalid rather than fresh.
    second["captures"][0].update(start="115",end="120")
    second["readings"][0].update(start="121",end="125",ready="127")
    with pytest.raises(ValueError,match="identity rebound"):
        run(d)


def test_explicit_ready_not_end_and_boundary_quantization():
    d=example()
    r=d["completed"][0]["readings"][0]
    r.update(end="39.9988",ready="40.002")
    assert run(d)["score"]["trials"][0]["strict"] is False
    # Fractional microsecond rounding cannot manufacture a hit near the left edge.
    r.update(end="26.1259",ready="27.001")
    d["completed"][0]["captures"][0].update(start="10.0029")
    assert run(d)["score"]["trials"][0]["frame_diagnostics"]=={"source_boundary":1}


def test_end_usable_only_with_pinned_readiness_semantics():
    d=example()
    for row in d["completed"]:
        row["readings"][0]["ready"]=None
    assert run(d)["status"]=="unknown"
    d["contract"]["readiness"]="end_attested"
    r=run(d)
    assert r["score"]["arms"]["A"]["strict"]==2
    assert r["score"]["trials"][0]["on_to_first_strict_ready_us"]==15000


@pytest.mark.parametrize("mutate",[
    lambda d:d["contract"].update(clock_receipt_sha256=None),
    lambda d:d["contract"].update(annotation_receipt_sha256=None),
    lambda d:d["contract"].update(mapping_receipt_sha256=None),
    lambda d:d["completed"][0]["windows"].pop("until"),
    lambda d:d["completed"][0]["windows"].update(end_kind=None),
    lambda d:d["completed"][0]["captures"][0].update(start=None),
    lambda d:d["completed"][0]["readings"][0].update(annotation_sha256=None),
    lambda d:d["completed"][0]["readings"][0].update(observed_sha256=None),
    lambda d:d["completed"][0]["readings"][0].update(source=99),
    lambda d:d["completed"][0]["readings"][0].update(ready=None),
    lambda d:d["completed"][0].update(completeness_sha256=None),
    lambda d:d["completed"][0].update(clock_sha256=None),
])
def test_missing_evidence_is_unknown_not_miss(mutate):
    d=example()
    mutate(d)
    r=run(d)
    assert r["status"]=="unknown" and r["score"] is None


@pytest.mark.parametrize("mutate",[
    lambda d:d["completed"][0]["windows"].update(clock_sha256=digest("other")),
    lambda d:d["completed"][0]["captures"][0].update(clock_sha256=digest("other")),
    lambda d:d["completed"][0]["readings"][0].update(clock_sha256=digest("other")),
    lambda d:d["completed"][0]["captures"].append(d["completed"][0]["captures"][0]),
    lambda d:d["completed"][0]["readings"].append(d["completed"][0]["readings"][0]),
    lambda d:d["completed"][1].update(episode_sha256=d["completed"][0]["episode_sha256"]),
    lambda d:d["completed"][2].update(window_index=d["completed"][1]["window_index"]),
    lambda d:d["completed"][0]["windows"].update(end_kind="observation_end"),
    lambda d:d["completed"][2]["captures"][0].update(source=1),
    lambda d:d["completed"][2]["readings"][0].update(seq=1),
    lambda d:d["completed"][0]["windows"].update(until="200"),
    lambda d:d["completed"][0]["readings"][0].update(start="17"),
    lambda d:d["completed"][0]["readings"][0].update(ready="23"),
    lambda d:d["completed"][0]["captures"][0].update(start=15.0),
    lambda d:d["completed"][0]["windows"].update(ack="-10"),
    lambda d:d["completed"].pop(),
    lambda d:d["completed"][0].update(arm="B"),
    lambda d:d["contract"].update(source_clock_error_us=1),
])
def test_malformed_or_uncomparable_evidence_rejected(mutate):
    d=example()
    mutate(d)
    with pytest.raises(ValueError):
        run(d)


def test_external_pins_detect_edited_payload_even_if_envelope_self_consistent():
    d=example()
    raw,c,e=pins(d)
    assert adapt(raw,contract_sha256=c)["status"]=="unknown"
    assert adapt(raw,export_sha256=e)["status"]=="unknown"
    assert adapt(raw,contract_sha256=c,export_sha256=e)["status"]=="reported_only"
    d["completed"][0]["readings"][0]["ready"]="30"
    edited,_,_=pins(d)
    with pytest.raises(ValueError,match="export bytes hash mismatch"):
        adapt(edited,contract_sha256=c,export_sha256=e)
    d["contract"]["readiness"]="end_attested"
    edited,_,e2=pins(d)
    with pytest.raises(ValueError,match="contract hash mismatch"):
        adapt(edited,contract_sha256=c,export_sha256=e2)
    # Duplicate key remains malformed even if a fresh exact payload hash is supplied.
    edited=b'{"schema":"x","schema":"y"}'
    with pytest.raises(ValueError,match="duplicate"):
        adapt(edited,contract_sha256=c,export_sha256=hashlib.sha256(edited).hexdigest())


def test_explicit_partial_and_denominator():
    d=example()
    d["completed"]=d["completed"][:1]
    d["stop"]={"state":"interrupted","next_pair":"p1","next_arm":"B"}
    s=run(d)["score"]
    assert (s["completed"],s["interrupted"],s["not_run"])==(1,1,2)
    assert not s["descriptive_matched_pair_outcomes"]


def test_cli_known_and_unknown(tmp_path):
    p=tmp_path/"pulse.json"
    raw,c,e=pins(example())
    p.write_bytes(raw)
    cmd=[sys.executable,"-B","-m","openskydive.duplex.transient_pulse_adapter",str(p),
         "--contract-sha256",c]
    result=subprocess.run(cmd,cwd=ROOT,text=True,capture_output=True,check=False)
    assert result.returncode==0 and json.loads(result.stdout)["status"]=="unknown"
    result=subprocess.run(cmd+["--export-sha256",e],cwd=ROOT,text=True,capture_output=True,check=False)
    assert result.returncode==0 and json.loads(result.stdout)["status"]=="reported_only"



def test_same_session_owner_cannot_disappear_when_evidence_is_moved():
    # Public synthetic exchange, not an authenticated source. Recompute its
    # exact hypothetical envelope pin after only an in-memory row relocation.
    d = json.loads((ROOT / "research/duplex_pulse_exchange_example_v1.json").read_text(encoding="utf-8"))
    baseline = run(d)
    assert baseline["score"]["descriptive_matched_pair_outcomes"] == {"B_only": 1, "both": 1}
    owner, later = d["completed"][1], d["completed"][2]
    assert owner["origin_session_sha256"] == later["origin_session_sha256"]
    later["captures"] = owner["captures"] + later["captures"]
    later["readings"] = owner["readings"] + later["readings"]
    owner["captures"] = []
    owner["readings"] = []
    report = run(d)
    assert report["status"] == "unknown" and report["score"] is None



def test_same_session_reading_owner_cannot_disappear_while_capture_remains():
    d = example()
    owner, later = d["completed"][1:3]
    # Keep the capture in its owner. Relocate only the original reading, with
    # an immutable capture re-reference in the later row.
    later["captures"] = owner["captures"] + later["captures"]
    later["readings"] = owner["readings"] + later["readings"]
    owner["readings"] = []
    report = run(d)
    assert report["status"] == "unknown" and "reading" in report["reason"]


def test_new_reading_of_retained_historical_source_in_later_window_is_not_fresh():
    d = example()
    owner, later = d["completed"][1:3]
    original = owner["captures"][0]
    later["captures"] = [dict(original)]
    later["readings"] = [dict(owner["readings"][0], seq=101, start="121",end="125",ready="127")]
    report = run(d)
    assert report["status"] == "reported_only"
    assert report["score"]["trials"][1]["strict"] is True
    assert report["score"]["trials"][2]["strict"] is False
    assert report["score"]["trials"][2]["frame_diagnostics"] == {"outside":1}


def test_cross_boundary_source_only_in_unrelated_later_window_is_unknown():
    d = example()
    owner, later = d["completed"][1:3]
    owner["captures"][0].update(start="39",end="41")
    owner["readings"][0].update(start="42",end="43",ready="44")
    assert run(d)["status"] == "reported_only"
    # A crossing acquisition may be a boundary diagnostic, but cannot have
    # its only retained copy moved into a completely unrelated later window.
    later["captures"] = owner["captures"] + later["captures"]
    later["readings"] = owner["readings"] + later["readings"]
    owner["captures"] = []
    owner["readings"] = []
    report = run(d)
    assert report["status"] == "unknown" and "membership" in report["reason"]
