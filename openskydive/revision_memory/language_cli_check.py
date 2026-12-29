"""Sanitize, then recheck timings and motion from the four fixed synthetic CLI examples."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
import math


OUT=Path(__file__).resolve().parents[2]/"research/revision_evidence/language_cli/suite.json"
SCHEDULE={"redirect":[100],"burst":[100,150,200],"spaced":[50,300,550],"stop":[125,325]}
LABELS={"first","second","hold","cancel","keep","unsure"}
STATES={"merged_unstarted","adopted","stale_unadopted","missed_last_decision"}


def validate_values(data):
    """Whitelist every nonnumeric value. No prompt, path, identifier or absolute timestamp."""
    if isinstance(data,list):
        for val in data:
            validate_values(val)
    elif isinstance(data,dict):
        for key,val in data.items():
            if not (key.isascii() and key.isidentifier()):
                raise ValueError("Unexpected field")
            validate_values(val)
    elif isinstance(data,str):
        if data not in LABELS|STATES|set(SCHEDULE)|{"lr","wait","single-editor-1","qwen3.5-4b-bf16"}:
            raise ValueError("Unexpected text field")
    elif data is not None:
        if not isinstance(data,(int,float)) or not math.isfinite(data) or abs(data)>1_000_000:
            raise ValueError("Invalid or absolute timestamp")


def select(row,names):
    return {key:row[key] for key in names.split()}


def public(raw):
    out=select(raw,"format cpu_load_ms service_load_ms warmup_ms")
    out["backend"]=raw["worker"]["backend"]
    out["model"]=select(raw["model"],"memory controller")
    out["cases"]=[]
    for item in raw["cases"]:
        case=select(item,"case seed history swap preview stored cached_ms readout direction")
        case["jobs"]=[]
        for job in item["jobs"]:
            info=select(job,"version planned_ms status arrival_ms adopt_tick")
            if job["status"]!="merged_unstarted":
                info.update(select(job,"prediction ready_ms elapsed_ms compute_ms"))
            case["jobs"].append(info)
        case["writers"]=[select(r,"frame source_ms start_ms compute_ms") for r in item["writers"]]
        case["decisions"]=[select(r,"tick newest accepted pending preview active proposed guarded sent "
                                    "cutoff_ms sent_ms compute_ms position_before overrun preview_ready_ms")
                           for r in item["decisions"]]
        case["effects"]=[select(e,"sent_tick effect_tick observed_ms command offset held location") for e in item["effects"]]
        case["deadline"]=select(item["deadline"],"held cancelled location offset terminal_in_flight latest_unadopted")
        case["final"]=select(item["final"],"held cancelled location offset last_effect_tick on_time_released")
        out["cases"].append(case)
    check(out)
    return out


def check(out):
    validate_values(out)
    assert out["format"]=="single-editor-1" and out["backend"]=="qwen3.5-4b-bf16"
    assert out["model"]==dict(memory=49201,controller=731229)
    assert [c["case"] for c in out["cases"]]==list(SCHEDULE)
    for c in out["cases"]:
        assert c["seed"]==73000 and c["history"]=="lr" and c["swap"] and c["preview"]=="wait"
        assert len(c["writers"])==24 and c["stored"][0]<c["stored"][1]
        assert c["cached_ms"][0]<c["cached_ms"][1]<0
        assert c["direction"]==[int(b>a) for a,b in c["readout"]]
        assert len(c["effects"])==len(c["decisions"])==16
        assert [j["planned_ms"] for j in c["jobs"]]==SCHEDULE[c["case"]]
        for version,j in enumerate(c["jobs"],1):
            assert j["version"]==version and j["planned_ms"]<=j["arrival_ms"]
            assert (j["status"]=="adopted")== (j["adopt_tick"] is not None)
            if j["status"]!="merged_unstarted":
                assert j["arrival_ms"]<=j["ready_ms"]
                assert abs(j["ready_ms"]-j["arrival_ms"]-j["elapsed_ms"])<.001
                assert 0<=j["compute_ms"]<=j["elapsed_ms"]+.001
            if j["adopt_tick"] is not None:
                edge=c["decisions"][j["adopt_tick"]]
                assert edge["accepted"]==edge["newest"]==version and edge["cutoff_ms"]>=j["ready_ms"]
        lag=c["effects"][0]["effect_tick"]
        assert lag in (1,2,3)
        offset=0
        terminal=False
        accepted=0
        for i,(decision,effect) in enumerate(zip(c["decisions"],c["effects"],strict=True)):
            assert decision["tick"]==effect["sent_tick"]==i
            assert i*50<=decision["cutoff_ms"]<=decision["sent_ms"]<=effect["observed_ms"]
            assert effect["effect_tick"]==i+lag and effect["observed_ms"]>=(i+lag)*50
            assert decision["sent"]==effect["command"]
            assert decision["position_before"]==(c["effects"][i-lag]["offset"] if i>=lag else 0)
            issued=sum(j["planned_ms"]<=i*50 for j in c["jobs"])
            assert issued==decision["newest"]
            if any(j["adopt_tick"]==i for j in c["jobs"]):
                accepted=issued
            assert decision["accepted"]==accepted
            assert decision["pending"]==(issued!=accepted)
            expected=0 if decision["pending"] or decision["active"]=="unsure" else decision["guarded"]
            a=decision["sent"]
            assert a==expected and a in range(5)
            if terminal:
                assert a==0
            terminal|=a in (3,4)
            offset=max(-5,min(5,offset+int(a==2)-int(a==1)))
            assert effect["offset"]==offset and effect["held"]==(not terminal)
        assert c["final"]["held"]==(not terminal) and c["final"]["offset"]==offset
        assert c["deadline"]["latest_unadopted"]==c["decisions"][-1]["pending"]
        assert c["deadline"]["terminal_in_flight"]==any(
            e["command"] in (3,4) and e["effect_tick"]>16 for e in c["effects"])
        assert c["deadline"]["held"]==c["effects"][16-lag]["held"]
        assert c["deadline"]["offset"]==c["effects"][16-lag]["offset"]
        assert c["final"]["location"]==c["effects"][-1]["location"]
        assert c["final"]["cancelled"]==any(e["command"]==4 for e in c["effects"])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export",type=Path,help="Local fixed-example report, only after inspecting the source")
    parser.add_argument("--out",type=Path,default=OUT)
    args=parser.parse_args()
    if args.export:
        clean=public(json.loads(args.export.read_text(encoding="utf8")))
        args.out.parent.mkdir(parents=True,exist_ok=True)
        with args.out.open("x",encoding="utf8") as stream:
            json.dump(clean,stream,separators=(",",":"),allow_nan=False)
            stream.write("\n")
    out=json.loads(args.out.read_text(encoding="utf8"))
    check(out)
    print("SHA256",hashlib.sha256(args.out.read_bytes()).hexdigest())
    print("Load and warm-up",out["cpu_load_ms"],out["service_load_ms"],out["warmup_ms"])
    for c in out["cases"]:
        print(c["case"],c["stored"],c["direction"],"statuses",[j["status"] for j in c["jobs"]],
              "last",c["jobs"][-1],"deadline",c["deadline"],"final",c["final"])
    for key in ("writers","decisions"):
        clocks=[r["compute_ms"] for c in out["cases"] for r in c[key]]
        print(key,len(clocks),median(clocks),max(clocks))


if __name__=="__main__":
    main()
