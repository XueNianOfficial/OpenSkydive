"""Recompute L2 foreground decisions, judge physical effects separately, and count versions."""
from __future__ import annotations

import argparse
from collections import Counter,defaultdict
from itertools import combinations
import json
from pathlib import Path

from .language import INTENTS, BRANCHES, PERIOD_NS
from .language_burst import SCHEDULES, designs, registration
from .language_clock import _percentiles, argmax
from .language_queue import POLICIES
from .language_run import sha
from .language_worker import LABELS
from .scenario import Episode, FIRST, HOLD, CANCEL, UP, ESC, HORIZON, make_prefix


def decisions(row):
    arrivals=SCHEDULES[row["timing"]]
    records=row["jobs"]
    assert len(records)==3 and len(row["log"])==HORIZON
    assert row["rejected_replies"]==0
    stale_count=0
    for i,job in enumerate(records):
        assert job["version"]==i+1 and job["arrival_ns"]==row["log"][arrivals[i]]["cutoff_ns"]
        result=job["result"]
        if result is None:
            assert row["method"]=="latest" and job["superseded_ns"] is not None and i<2
            assert job["issued_ns"] is None and job["accepted_tick"] is None
            continue
        assert job["superseded_ns"] is None
        assert (job["arrival_ns"]<=job["issued_ns"]<=result["worker_start_ns"]<=result["worker_done_ns"]
                <=result["host_ready_ns"]<=job["published_ns"]<=row["queue_drained_ns"])
        assert result["prediction"]==LABELS[argmax(result["logits"])]
        if job["accepted_tick"] is not None:
            tick=job["accepted_tick"]
            assert job["accepted_ns"]==row["log"][tick]["cutoff_ns"]>=job["published_ns"]
            stale_count+=int(i<2 and tick>=arrivals[i+1])
            assert row["log"][tick]["used"]==i+1
    by_start=sorted([r for r in records if r["result"] is not None],key=lambda r:r["issued_ns"])
    assert all(x["published_ns"]<=y["issued_ns"] for x,y in zip(by_start,by_start[1:]))
    assert all(r["version"]==i+1 for i,r in enumerate(by_start)) if row["method"]=="fifo" else True
    committed=[False]*len(BRANCHES)
    sides=[[argmax(pair) for pair in candidate] for candidate in row["initial_read"]]
    used=0
    for t,entry in enumerate(row["log"]):
        version=sum(x<=t for x in arrivals)
        assert entry["tick"]==t and version==entry["newest"]
        assert t*PERIOD_NS<=entry["cutoff_ns"]<=entry["sent_ns"]
        if entry["used"]!=used:
            assert entry["used"]==version>used
            used=version
            assert records[used-1]["accepted_tick"]==t
        active=records[used-1]["result"]["prediction"] if used else "first"
        assert entry["active"]==active and entry["waiting"]==(version!=used)
        req=INTENTS[active]
        if req is None:
            valid=[j for j in range(used) if records[j]["accepted_tick"] is not None and
                   INTENTS[records[j]["result"]["prediction"]] is not None]
            req=INTENTS[records[valid[-1]]["result"]["prediction"]] if valid else FIRST
        for i in range(len(BRANCHES)):
            head=sides[i][req] if req<HOLD else req
            raw=argmax(entry["scores"][i][head])
            guard=0 if committed[i] or req==HOLD else ESC if req==CANCEL else 0 if raw==ESC else raw
            actual=0 if version!=used or active=="unsure" else guard
            assert (raw,guard,actual)==(entry["proposed"][i],entry["guarded"][i],entry["dispatched"][i])
            committed[i] |= actual in (UP,ESC)
    assert stale_count==0
    return stale_count


def service(row,counts,delays):
    counts["stale_adoptions"]+=decisions(row)
    counts["scripts"]+=1
    jobs=row["jobs"]
    last=jobs[-1]
    deadline=row["control_deadline_ns"]
    last_cut=row["log"][-1]["cutoff_ns"]
    counts["slot_overruns"]+=sum(v["sent_ns"]>(v["tick"]+1)*PERIOD_NS for v in row["log"])
    total_active=0
    for i,job in enumerate(jobs):
        result=job["result"]
        counts["arrivals"]+=1
        if result is None:
            counts["merged_before_start"]+=1
            continue
        counts["inferences"]+=1
        counts["adoptions"]+=int(job["accepted_tick"] is not None)
        counts["after_deadline_compute"]+=int(result["worker_done_ns"]>deadline)
        total_active+=result["worker_done_ns"]-result["worker_start_ns"]
        if i<2 and job["accepted_tick"] is None:
            new_message=jobs[i+1]["arrival_ns"]
            counts["old_result_unadopted"]+=1
            counts["old_ready_before_replacement"]+=int(result["host_ready_ns"]<=new_message)
            counts["old_returned_after_replacement"]+=int(result["host_ready_ns"]>new_message)
    result=last["result"]
    assert result is not None
    correct=result["prediction"]==row["script"][-1]
    counts["last_class_correct"]+=int(correct)
    counts["last_adopted"]+=int(last["accepted_tick"] is not None)
    delays["last_semantic"].append(result["host_ready_ns"]-last["arrival_ns"])
    delays["last_queue"].append(last["issued_ns"]-last["arrival_ns"])
    delays["last_compute"].append(result["worker_done_ns"]-result["worker_start_ns"])
    delays["compute_per_script"].append(total_active)
    delays["drain_after_horizon"].append(row["queue_drained_ns"]-row["horizon_observed_ns"])
    if last["accepted_tick"] is not None:
        delays["last_adoption"].append(last["accepted_ns"]-last["arrival_ns"])
        delays["ready_to_adoption"].append(last["accepted_ns"]-result["host_ready_ns"])
        ontime=row["log"][last["accepted_tick"]]["sent_ns"]<=deadline
        counts["late_adoption_send"]+=int(not ontime)
    else:
        ontime=False
        if result["host_ready_ns"]<=last_cut:
            cause="host_ready_not_adopted"
        elif result["host_ready_ns"]<=deadline:
            cause="host_ready_after_last_edge"
        elif result["worker_start_ns"]>deadline:
            cause="queued_at_deadline"
        elif result["worker_done_ns"]>deadline:
            cause="computing_at_deadline"
        else:
            cause="transport_at_deadline"
        counts[cause]+=1
    return bool(correct and ontime)


def physical(row,correct,counts):
    ticks=SCHEDULES[row["timing"]]
    script=[INTENTS[part] for part in row["script"]]
    ok=[]
    for i,(history,swap) in enumerate(BRANCHES):
        p=make_prefix(row["seed"],history,"dev")
        env=Episode(p,FIRST,swap)
        for t,entry in enumerate(row["log"]):
            if t in ticks:
                env.revise(script[ticks.index(t)])
            env.advance(entry["dispatched"][i])
        result=env.finish()
        passed=correct and result.success
        counts["branches"]+=1
        counts["physical_only"]+=int(result.success)
        counts["strict"]+=int(passed)
        counts["wrong_vs_final"]+=int(result.wrong)
        counts["early"]+=int(result.early)
        counts["late"]+=int(result.late)
        counts["stop_extras"]+=result.stop_extras
        counts["stop_ups"]+=result.stop_ups
        counts["held_at_end"]+=int(result.held)
        counts["unreleased_for_placement"]+=int(result.held and script[-1]<HOLD)
        counts["damaged"]+=int(not result.preserved)
        counts["irreversible_before_final"]+=int(result.committed_before_revision)
        counts["effect_before_final"]+=int(result.terminal_before_revision)
        if result.committed_before_revision:
            old_req=FIRST
            for t,r in zip(ticks,script):
                if t<=result.signed_tick:
                    old_req=r
            was_correct=(old_req==CANCEL and result.cancelled) or (
                old_req<HOLD and result.delivered==p.sides[old_req] and not result.early)
            counts["correct_previous_commit"]+=int(was_correct)
            counts["already_executed_correct_prior"]+=int(was_correct and result.terminal_before_revision)
            counts["correct_prior_in_flight"]+=int(was_correct and not result.terminal_before_revision)
        ok.append((bool(passed),not result.committed_before_revision))
    counts["all_four"]+=int(all(a for a,_ in ok))
    return ok


def assess(folder):
    recipe=json.loads((folder/"protocol.json").read_text(encoding="utf8"))
    assert recipe==registration()
    meta=json.loads((folder/"summary.json").read_text(encoding="utf8"))
    assert sha(folder/"runs.jsonl")==meta["trace_sha256"]
    counts=defaultdict(Counter)
    durations=defaultdict(lambda:defaultdict(list))
    paired=defaultdict(dict)
    scripts=defaultdict(dict)
    matches=defaultdict(Counter)
    per_class=defaultdict(Counter)
    plan=list(designs(meta["mode"]=="mock"))
    with (folder/"runs.jsonl").open(encoding="utf8") as f:
        for line, item in zip(f,plan,strict=True):
            row=json.loads(line)
            rank,script,clock,method=item
            assert (row["rank"],tuple(row["script"]),row["timing"],row["method"])==item
            assert row["seed"]==50000+rank
            key=clock+"_"+method
            correct=service(row,counts[key],durations[key])
            ok=physical(row,correct,counts[key])
            per_class[key+"_"+script[-1]].update(scripts=1,
                all_four=int(all(v for v,_ in ok)),strict=sum(v for v,_ in ok))
            scripts[rank,clock][method]=(ok,row["jobs"][-1]["result"]["prediction"])
            for i,outcome in enumerate(ok):
                paired[rank,clock,i][method]=outcome
    for (_,clock,_),outcomes in paired.items():
        if all(v[1] for v in outcomes.values()):
            matches[clock]["jointly_reversible"]+=1
            for method,(good,_) in outcomes.items():
                matches[clock][method]+=int(good)
    for (_,clock),methods in scripts.items():
        matches[clock]["same_prediction"]+=int(len({p for _,p in methods.values()})==1)
        for a,b in combinations(POLICIES,2):
            x,y=[all(v for v,_ in methods[m][0]) for m in (a,b)]
            matches[clock][a+"_vs_"+b+"_"+("tie" if x==y else "win" if x else "loss")]+=1
    return dict(mode=meta["mode"],counts=counts,
                times={k:{name:_percentiles(arr) for name,arr in v.items()} for k,v in durations.items()},
                comparison=matches, final_class=per_class)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    args=parser.parse_args()
    output=assess(args.folder)
    path=args.folder/"score.json"
    if path.exists():
        assert json.loads(path.read_text(encoding="utf8"))==output
    else:
        with path.open("x",encoding="utf8") as f:
            json.dump(output,f,indent=2)
            f.write("\n")
    for key,row in output["counts"].items():
        print(key, "calls, stale, adopted, strict, four", row["inferences"], row["stale_adoptions"],
              row["last_adopted"],row["strict"],row["all_four"])


if __name__=="__main__":
    main()
