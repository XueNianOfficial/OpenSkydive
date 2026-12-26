import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest

from openskydive.duplex.transient_window_audit import audit, digest, inspect_legacy

ROOT = Path(__file__).resolve().parents[1]
G = digest("goal")


def frame(seq, start, end, ready, goal=G):
    return {"seq":seq, "capture_start_us":start, "capture_end_us":end,
            "ready_us":ready, "observed_sha256":goal}


def example():
    p = [{"id":"p1","order":"AB","nominal_us":40000,"goal_sha256":G},
         {"id":"p2","order":"BA","nominal_us":40000,"goal_sha256":G}]
    m = {"schema":"openskydive.transient-windows.v1","evidence_label":"synthetic",
         "clock_sha256":digest("one_clock"),"observer_sha256":digest("independent_reader"),
         "fixture_sha256":digest("frozen_fixture"),"policies":{a:digest(a) for a in "AB"},
         "exposure_tolerance_us":2000,"timestamp_error_us":0,"pairs":p}
    rows = [{"pair":case["id"],"arm":a,"session_sha256":digest(case["id"]+a),
             "completeness_sha256":digest("sealed"+case["id"]+a), "command_us":5000,
             "confirmed_us":10000,"next_mutation_us":40000,
             "frames":[frame(1,15000,20000,30000)]} for case in p for a in case["order"]]
    return {"manifest":m,"completed":rows,"stop":None}


def run(data):
    return audit(data,digest(data["manifest"]))


def test_actual_window_not_requested_window():
    d = example()
    # 40ms configured, 30ms actually confirmed: readiness at 36ms misses the real window.
    d["completed"][0]["frames"] = [frame(1,31000,35000,46000)]
    r = run(d)
    assert r["arms"]["A"]["nominal_only"] == 1
    assert r["arms"]["A"]["strict"] == 1 and r["arms"]["B"]["strict"] == 2
    assert r["trials"][0]["actual_exposure_us"] == 30000
    assert r["trials"][0]["frame_diagnostics"] == {"late":1}
    assert r["matched_pair_outcomes"] == {"B_only":1,"both":1}


@pytest.mark.parametrize("start,end,ready,expected",[
    (9000,11000,15000,"source_boundary"), # capture spans decode confirmation
    (35000,42000,43000,"source_boundary"), # capture spans next stimulus
    (10000,15000,16000,"source_boundary"), # tied with confirmation: ordering unknown
    (11000,39000,40000,"ready_boundary"),  # ready exactly at end
    (1000,9000,20000,"outside"),          # stale frame delivered in time
    (41000,42000,43000,"outside"),
    (20000,30000,40001,"late"),
    (20000,30000,39999,"strict"),
])
def test_boundary_and_source_cases(start,end,ready,expected):
    d=example()
    d["completed"][0]["frames"]=[frame(1,start,end,ready)]
    row=run(d)["trials"][0]
    assert row["frame_diagnostics"] == {expected:1} and row["strict"] == (expected=="strict")


def test_independently_classified_goal_and_minimum_ready_not_order():
    d=example()
    d["completed"][0]["frames"]=[frame(1,11000,12000,13000,digest("wrong_goal")),
                                  frame(2,14000,15000,22000),frame(3,16000,17000,20000)]
    row=run(d)["trials"][0]
    assert row["on_to_first_strict_ready_us"]==10000
    assert row["frame_diagnostics"]=={"other_semantics":1,"strict":2}


def test_counterfactual_false_negative_and_exposure_mismatch():
    d=example()
    d["completed"][1].update(next_mutation_us=60000, frames=[frame(1,51000,52000,53000)])
    r=run(d)
    assert r["arms"]["B"]["actual_only"]==1
    assert r["pairs"][0]["eligibility"]=="exposure_mismatch"
    assert r["matched_pair_outcomes"]=={"both":1}   # mismatched pair retained, not pooled


def test_clock_error_margin_and_pair_uncertainty():
    d=example()
    d["manifest"].update(timestamp_error_us=100,exposure_tolerance_us=399)
    d["completed"][0]["frames"]=[frame(1,10200,15000,15500),frame(2,15500,16000,39801)]
    r=run(d)
    assert r["trials"][0]["frame_diagnostics"]=={"source_boundary":1,"ready_boundary":1}
    assert r["pairs"][0]["eligibility"]=="exposure_mismatch"
    assert not r["matched_pair_outcomes"]


def test_unresolvable_window_not_a_strict_miss():
    d=example()
    d["manifest"]["timestamp_error_us"]=90
    d["completed"][0]["next_mutation_us"]=10350
    r=run(d)
    assert r["trials"][0]["strict"] is None
    assert r["arms"]["A"]["scorable"]==1
    assert r["pairs"][0]["eligibility"]=="clock_resolution_insufficient"


@pytest.mark.parametrize("state,interrupted,not_run",[("interrupted",1,2),("not_started",0,3)])
def test_partial_preserves_denominators(state,interrupted,not_run):
    d=example()
    d["completed"]=d["completed"][:1]
    d["stop"]={"state":state,"next_pair":"p1","next_arm":"B"}
    r=run(d)
    assert (r["planned"],r["completed"],r["interrupted"],r["not_run"])==(4,1,interrupted,not_run)
    assert not r["session_complete"] and not r["matched_pair_outcomes"]
    assert all(p["eligibility"]=="incomplete" for p in r["pairs"])


@pytest.mark.parametrize("mutation",[
    lambda d:d["completed"][0].update(command_us=True),
    lambda d:d["completed"][0]["frames"][0].update(seq=1.0),
    lambda d:d["completed"][1].update(session_sha256=d["completed"][0]["session_sha256"]),
    lambda d:d["completed"][0]["frames"][0].update(ready_us=13000),
    lambda d:d["completed"][0].update(next_mutation_us=9999),
    lambda d:d["completed"][0].update(arm="B"),
    lambda d:d["completed"][0].update(private_note="unexpected"),
    lambda d:d["completed"].pop(),
    lambda d:d.update(stop={"state":"not_started","next_pair":"p2","next_arm":"A"}),
    lambda d:d["manifest"]["pairs"][1].update(order="AB"),
    lambda d:d["completed"][0]["frames"].append(d["completed"][0]["frames"][0]),
])
def test_invalid_ledger(mutation):
    d=example()
    mutation(d)
    with pytest.raises(ValueError):
        run(d)


def test_pin():
    d=example()
    pin=digest(d["manifest"])
    d["manifest"]["exposure_tolerance_us"]+=1
    with pytest.raises(ValueError):
        audit(d,pin)


def test_archive_counts_and_no_reconstructed_clocks():
    # Hand-written synthetic summary: the old public checkpoint report is
    # intentionally not a main-derived test dependency.
    def arm(matches):
        detail = [
            {"source_release_seq": start, "matched_source_seq": source,
             "ready_latency_ms": 12.0 if source is not None else None,
             "matched_source_age_ms": 4.0 if source is not None else None}
            for start, source in zip((3, 6, 9), matches, strict=True)
        ]
        hits = sum(source is not None for source in matches)
        return {"changes_detail": detail, "changes": 3, "detected": hits,
                "missed_persistent_changes": 3 - hits}

    d = {"scope": "balanced descriptive CPU synthetic repeats", "runs": [
        {"order": order, "frames": 12, "schedule_changes": [2, 5, 8],
         "baseline": arm((3, None, None)), "candidate": arm((4, None, 10))}
        for order in ("AB", "BA")
    ]}
    r = inspect_legacy(d)
    assert r["strict_actual_window_hits"] is None
    assert [(s["baseline"]["sequence_matches"], s["candidate"]["sequence_matches"])
            for s in r["recount"]] == [(1, 2), (1, 2)]
    bad = copy.deepcopy(d)
    bad["runs"][0]["baseline"]["changes_detail"][0]["matched_source_seq"] = 6
    with pytest.raises(ValueError):
        inspect_legacy(bad)


def test_cli_and_json_parser(tmp_path):
    d=example()
    p=tmp_path/"ledger.json"
    p.write_text(json.dumps(d),encoding="utf8")
    cmd=[sys.executable,"-B","-m","openskydive.duplex.transient_window_audit",
         str(p),"--manifest-sha256",digest(d["manifest"])]
    proc=subprocess.run(cmd,cwd=ROOT,text=True,capture_output=True,check=False)
    assert proc.returncode==0 and json.loads(proc.stdout)["matched_pair_outcomes"]=={"both":2}
    p.write_text('{"x":1,"x":2}',encoding="utf8")
    proc=subprocess.run(cmd,cwd=ROOT,text=True,capture_output=True,check=False)
    assert proc.returncode==2 and "duplicate JSON field" in proc.stderr
