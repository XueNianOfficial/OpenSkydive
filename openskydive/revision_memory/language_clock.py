"""Read-only verification of anonymized timings, first-token decisions and actuator interlocks."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path


def _percentiles(values):
    data=sorted(values)
    if not data:
        return None
    def pick(percentile):
        quant=(len(data)-1)*percentile
        a=int(quant)
        return round((data[a]+(quant-a)*(data[min(a+1,len(data)-1)]-data[a]))/1e6,5)
    return {"n":len(data),"p50_ms":pick(.5),"p95_ms":pick(.95),"max_ms":pick(1.)}


def argmax(row):
    assert all(math.isfinite(x) for x in row)
    return max(range(len(row)),key=row.__getitem__)


def check_episode(row,ep,raw_counts):
    assert len(ep["cache_ms"])==2 and ep["cache_ms"][0]<ep["cache_ms"][1]<0
    assert len(ep["initial_read"])==2 and all(len(v)==2 for v in ep["initial_read"])
    sides = list(map(argmax,ep["initial_read"]))
    labels={"first":0,"second":1,"hold":2,"cancel":3,"keep":0,"unsure":0}
    cut = ep["receipt_tick"]
    available = 16 if ep["available_tick"] is None else ep["available_tick"]
    assert cut in (2,4) and cut<=available<=16
    assert all(len(ep[key])==16 for key in ("proposals","guarded","actions","scores","pending",
                                               "start_ns","sent_ns","advanced_ns"))
    committed=False
    for i in range(16):
        pending=cut<=i<available
        assert ep["pending"][i]==pending
        active = "first" if i<available else row["prediction"]
        req=labels[active]
        head=sides[req] if req<2 else req
        assert len(ep["scores"][i])==4 and all(len(v)==5 for v in ep["scores"][i])
        proposal=argmax(ep["scores"][i][head])
        guarded=0 if committed or req==2 else 4 if req==3 else 0 if proposal==4 else proposal
        pause=pending and row["mode"]=="freeze"
        sent=0 if pause or active=="unsure" else guarded
        assert ep["proposals"][i]==proposal and ep["guarded"][i]==guarded and ep["actions"][i]==sent
        assert ep["start_ns"][i]<=ep["sent_ns"][i]<=ep["advanced_ns"][i]
        assert ep["start_ns"][i]>=row["decision_ns"][4-cut+i]
        if i>=available:
            assert row["host_ready_ns"]<=row["decision_ns"][4-cut+i]
        if pending:
            raw_counts["pending_steps"]+=1
            raw_counts["pending_moves"]+=int(sent in (1,2))
            raw_counts["pending_up"]+=int(sent==3)
            raw_counts["pending_up_proposed"]+=int(proposal==3)
            raw_counts["pending_overrides"]+=int(guarded!=sent)
        committed = committed or sent in (3,4)
    raw_counts["branches"]+=1
    raw_counts["unavailable_through_deadline"]+=int(available==16)
    raw_counts["terminal_before_text"]+=int(any(k in (3,4) for k in ep["actions"][:cut]))
    raw_counts["terminal_before_adoption"]+=int(any(k in (3,4) for k in ep["actions"][:available]))


def review(folder):
    summary=json.loads((folder/"summary.json").read_text(encoding="utf8"))
    protocol=json.loads((folder/"protocol.json").read_text(encoding="utf8"))
    path=folder/"traces.jsonl"
    assert hashlib.sha256(path.read_bytes()).hexdigest()==summary["trace_sha256"]
    assert summary["worker"]["prompt_sha256"]==protocol["prompt_sha256"]
    n=summary["messages"]
    assert n=={"dev":12,"mock":2,"formal":92}[summary["mode"]]
    calls=Counter()
    by_mode=defaultdict(Counter)
    delays=defaultdict(list)
    pairs=defaultdict(dict)
    fingerprints={}
    seen=set()
    period=protocol["period_ns"]
    with path.open(encoding="utf8") as trace:
        for i,line in enumerate(trace):
            row=json.loads(line)
            assert row["serial"]==i+protocol["warmup_calls"]+1
            rank=i//2
            assert row["rank"]==rank and row["seed"]==1000+rank
            mode=row["mode"]
            assert mode in ("freeze","continue") and mode not in pairs[rank]
            if i%2==0:
                assert row["id"] not in seen
                seen.add(row["id"])
            else:
                assert row["id"]==previous
            previous=row["id"]
            pairs[rank][mode]=row["prediction"]
            assert row["prediction"]==protocol["labels"][argmax(row["logits"])]
            assert 0<=row["worker_start_ns"]<=row["worker_done_ns"]<=row["host_ready_ns"]
            assert row["latency_ms"]==row["host_ready_ns"]/1e6
            calls["count"]+=1
            calls["raw_single_letter"]+=int(row["raw_token"] in list(protocol["letters"]))
            calls["same_raw_and_restricted"]+=int(row["raw_token"]==protocol["letters"][argmax(row["logits"])])
            delays["language_end_to_end"].append(row["host_ready_ns"])
            delays["language_"+mode].append(row["host_ready_ns"])
            delays["model_worker"].append(row["worker_done_ns"]-row["worker_start_ns"])
            delays["before_model_worker"].append(row["worker_start_ns"])
            delays["return_transport"].append(row["host_ready_ns"]-row["worker_done_ns"])
            assert len(row["decision_ns"])==18 and row["decision_ns"][4]==0
            expected = [(j-4)*period-row["scheduled_arrival_error_ns"] for j in range(18)]
            assert all(a>=b for a,b in zip(row["decision_ns"],expected))
            delays["clock_lag"].extend(a-b for a,b in zip(row["decision_ns"],expected))
            assert len(row["episodes"])==8
            grouped=defaultdict(list)
            for ep in row["episodes"]:
                cut=ep["receipt_tick"]
                grouped[cut].append(ep)
                key=(rank,ep["history"],ep["swap"],cut)
                before=(ep["actions"][:cut],ep["proposals"][:cut],ep["cache_ms"],ep["initial_read"])
                assert fingerprints.setdefault(key,before)==before
                check_episode(row,ep,by_mode[mode])
            starts=defaultdict(list)
            ends=defaultdict(list)
            assert set(grouped)=={2,4}
            for cut,episodes in grouped.items():
                assert {(ep["history"],ep["swap"]) for ep in episodes}=={(1,0),(1,1),(2,0),(2,1)}
                lead=episodes[0]
                for ep in episodes[1:]:
                    for k in ("start_ns","sent_ns","advanced_ns","available_tick"):
                        assert ep[k]==lead[k]
                ready=lead["available_tick"]
                if ready is not None:
                    delays["host_to_first_dispatch_after_adoption"].append(lead["sent_ns"][ready]-row["host_ready_ns"])
                    delays["text_to_first_dispatch_after_adoption"].append(lead["sent_ns"][ready])
                for t in range(16):
                    step=t+4-cut
                    starts[step].append(lead["start_ns"][t])
                    ends[step].append(lead["advanced_ns"][t])
                    delays["one_B4_decision"].append(lead["sent_ns"][t]-lead["start_ns"][t])
                    calls["cohort_deadline_misses"]+=int(lead["sent_ns"][t]>expected[step]+period)
            for step in range(18):
                assert len(starts[step])==(2 if 2<=step<16 else 1)
                if len(starts[step])==2:
                    assert ends[step][0]<=starts[step][1]
                    delays["two_serial_B4_including_dispatch"].append(max(ends[step])-min(starts[step]))
                calls["slot_deadline_misses"]+=int(max(ends[step])>expected[step]+period)
    assert len(pairs)==n and calls["count"]==2*n
    assert all(set(v)=={"freeze","continue"} for v in pairs.values())
    identical=sum(v["freeze"]==v["continue"] for v in pairs.values())
    assert identical==summary["repeated_prediction_matches"]
    return dict(scope=summary["mode"],messages=n,matching_repeats=identical,calls=dict(calls),
                by_mode={k:dict(v) for k,v in by_mode.items()},timings={k:_percentiles(v) for k,v in delays.items()})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    report=review(args.folder)
    if args.out:
        with args.out.open("x",encoding="utf8") as fp:
            json.dump(report,fp,indent=2)
            fp.write("\n")
    print(json.dumps(report))


if __name__=="__main__":
    main()
