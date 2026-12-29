"""Portable L2 evidence and independent, per-message interval checks. No weights for verification."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
from statistics import median


ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"research/revision_evidence/language_burst"
LABELS=("first","second","hold","cancel","keep","unsure")
MODES=("fifo","latest","preserve")
CLOCKS={"burst":(2,3,4),"spaced":(1,6,11)}
JOB_KEYS=("arrival_ns","issued_ns","worker_start_ns","worker_done_ns","host_ready_ns",
          "published_ns","accepted_tick","prediction","superseded_ns")


def export(run,output):
    from .language_burst_score import assess
    from .scenario import make_prefix
    official=assess(run)
    output.mkdir(exist_ok=False,parents=True)
    buf=io.StringIO()
    writer=csv.writer(buf,lineterminator="\n")
    writer.writerow(["scene","timing","method","script","lag","green","swap_at","decisions","sends",
                     "job1","job2","job3","actions0","actions1","actions2","actions3"])
    with (run/"runs.jsonl").open(encoding="utf8") as f:
        for line in f:
            row=json.loads(line)
            p=make_prefix(row["seed"],1,"dev")
            jobs=[]
            for job in row["jobs"]:
                fields=dict(job,**(job["result"] or {}))
                jobs.append(" ".join(str(fields[k]) if fields.get(k) is not None else "-" for k in JOB_KEYS))
            writer.writerow([row["rank"],row["timing"],row["method"],
                             "".join(str(LABELS.index(v)) for v in row["script"]),p.lag,p.gate_tick,p.swap_tick,
                             " ".join(str(v["cutoff_ns"]) for v in row["log"]),
                             " ".join(str(v["sent_ns"]) for v in row["log"]),*jobs,
                             *("".join(str(v["dispatched"][j]) for v in row["log"]) for j in range(4))])
    compressed=gzip.compress(buf.getvalue().encode("ascii"),mtime=0)
    (output/"dispatch.csv.gz").write_bytes(compressed)
    public=dict(sha256=hashlib.sha256(compressed).hexdigest(),run=json.loads((run/"summary.json").read_text()),
                lock=hashlib.sha256((run/"protocol.json").read_bytes()).hexdigest(),original=official)
    (output/"counts.json").write_text(json.dumps(public,indent=2)+"\n",encoding="utf8")


def physical(sends, branch, script, ticks, lag, green, swap_at, strict, total, windows):
    assert len(sends)==16 and set(sends)<=set(range(5))
    last=ticks[-1]
    targets=(0,1) if branch<2 else (1,0)
    target=script[-1]
    offset=0
    commits=[]
    after=0
    overdue=0
    for i,act in enumerate(sends):
        if act==0:
            continue
        effect=i+lag
        overdue+=int(effect>16)
        if act<3:
            offset=max(-5,min(5,offset+(1 if act==2 else -1)))
            after+=int(bool(commits))
        else:
            delivery=None if act==4 else (-1 if abs(offset)!=4 else int(offset>0)^int(branch%2==1 and effect>=swap_at))
            commits.append((i,effect,act,delivery))
    # Old effects at exactly a receipt tick occur before accepting that request.
    for pos in (0,1):
        req=script[pos]
        if req<2:
            continue
        left,right=ticks[pos:pos+2]
        key=f"message{pos+1}_"+LABELS[req]
        w=windows[key]
        current=sends[left:right]
        issued=sum(a!=0 for a in current)
        allowed=int(req==3 and 4 in current)
        w["branches"]+=1
        w["new_moves"]+=sum(a in (1,2) for a in current)
        w["new_up"]+=current.count(3)
        w["new_escape"]+=current.count(4)
        w["excess"]+=issued-allowed
        w["excess_branches"]+=int(issued>allowed)
        w["no_escape_before_replacement"]+=int(req==3 and not allowed)
        w["older_effect_at_receipt"]+=sum(i+lag==left and a!=0 for i,a in enumerate(sends[:left]))
        w["older_effects_after_receipt"]+=sum(left<i+lag<=right and a!=0 for i,a in enumerate(sends[:left]))
        w["older_up_after_receipt"]+=sum(left<i+lag<=right and a==3 for i,a in enumerate(sends[:left]))
    time,effect,cmd,where=commits[0] if commits else (None,None,None,None)
    wrong=where is not None and (target>=2 or where!=targets[target])
    late=effect is not None and effect>16
    early=any(i<green and a==3 for i,a in enumerate(sends))
    previous=time is not None and time<last
    wall_effect=effect is not None and effect<=last
    suffix=sends[last:]
    extra=(sum(a!=0 for a in suffix)-int(target==3 and 4 in suffix)) if target>=2 else 0
    valid=not(early or late or after or overdue)
    if target==2:
        valid=valid and not commits and extra==0
    elif target==3:
        valid=valid and cmd==4 and not previous and len(commits)==1 and extra==0
    else:
        valid=valid and where==targets[target] and not previous and len(commits)==1
    total.update(branches=1,physical_only=int(valid),strict=int(valid and strict),wrong_vs_final=int(wrong),
                 early=int(early),late=int(late),stop_extras=extra,stop_ups=suffix.count(3) if target>=2 else 0,
                 held_at_end=int(not commits),unreleased_for_placement=int(not commits and target<2),
                 irreversible_before_final=int(previous),effect_before_final=int(wall_effect))
    if previous:
        prior=0
        for t,req in zip(ticks,script):
            if t<=time:
                prior=req
        correct=(prior==3 and cmd==4) or (prior<2 and where==targets[prior] and not early)
        total.update(correct_previous_commit=int(correct),already_executed_correct_prior=int(correct and wall_effect),
                     correct_prior_in_flight=int(correct and not wall_effect))
    return bool(valid and strict),not previous


def verify(path=OUT):
    stored=json.loads((path/"counts.json").read_text(encoding="utf8"))
    zipped=(path/"dispatch.csv.gz").read_bytes()
    assert hashlib.sha256(zipped).hexdigest()==stored["sha256"]
    rows=csv.DictReader(io.StringIO(gzip.decompress(zipped).decode("ascii")))
    totals=defaultdict(Counter)
    windows=defaultdict(lambda:defaultdict(Counter))
    times=defaultdict(list)
    combinations=defaultdict(dict)
    last_commands=defaultdict(dict)
    seen=set()
    assignments={}
    for row in rows:
        rank=int(row["scene"])
        clock,policy=row["timing"],row["method"]
        ticks=CLOCKS[clock]
        key=f"{clock}_{policy}"
        assert policy in MODES and (rank,key) not in seen
        seen.add((rank,key))
        script=list(map(int,row["script"]))
        assert len(set(script))==3 and set(script)<=set(range(4))
        assert assignments.setdefault(rank,script)==script
        count=totals[key]
        count["scripts"]+=1
        cuts=list(map(int,row["decisions"].split()))
        sends=list(map(int,row["sends"].split()))
        assert len(cuts)==len(sends)==16
        for j,(a,b) in enumerate(zip(cuts,sends)):
            assert 50_000_000*j<=a<=b
            count["slot_overruns"]+=int(b>50_000_000*(j+1))
        for i in range(3):
            pieces=row[f"job{i+1}"].split()
            assert len(pieces)==len(JOB_KEYS)
            a,issued,work,done,received,published,adopted,guess,dropped=(
                None if val=="-" else int(val) if label!="prediction" else val
                for label,val in zip(JOB_KEYS,pieces))
            assert a==cuts[ticks[i]]
            count["arrivals"]+=1
            if issued is None:
                assert i<2 and policy=="latest" and dropped is not None and adopted is None
                count["merged_before_start"]+=1
                continue
            count["inferences"]+=1
            count["after_deadline_compute"]+=int(done>800_000_000)
            assert a<=issued<=work<=done<=received<=published
            if adopted is not None:
                count["adoptions"]+=1
                assert published<=cuts[adopted] and ticks[i]<=adopted
                count["stale_adoptions"]+=int(i<2 and adopted>=ticks[i+1])
            elif i<2:
                count["old_result_unadopted"]+=1
                count["old_ready_before_replacement"]+=int(received<=cuts[ticks[i+1]])
                count["old_returned_after_replacement"]+=int(received>cuts[ticks[i+1]])
        assert issued is not None
        correct=guess==LABELS[script[-1]]
        in_time=adopted is not None and sends[adopted]<=800_000_000
        count["last_class_correct"]+=int(correct)
        count["last_adopted"]+=int(adopted is not None)
        count["late_adoption_send"]+=int(adopted is not None and not in_time)
        if adopted is None:
            why=("host_ready_not_adopted" if received<=cuts[-1] else
                 "host_ready_after_last_edge" if received<=800_000_000 else
                 "queued_at_deadline" if work>800_000_000 else
                 "computing_at_deadline" if done>800_000_000 else "transport_at_deadline")
            count[why]+=1
        times[key].append((received-a)/1e6)
        last_commands[rank,clock][policy]=guess
        passed=[]
        for branch in range(4):
            status,free=physical(list(map(int,row[f"actions{branch}"])),branch,script,ticks,
                          int(row["lag"]),int(row["green"]),int(row["swap_at"]),
                          correct and in_time,count,windows[key])
            combinations[rank,clock,branch][policy]=(status,free)
            passed.append(status)
        count["all_four"]+=int(all(passed))
    assert len(seen)==stored["run"]["count"]
    original=stored["original"]
    paired=defaultdict(Counter)
    for (_,clock,_),votes in combinations.items():
        assert set(votes)==set(MODES)
        if all(b for a,b in votes.values()):
            paired[clock]["jointly_reversible"]+=1
            for p,(a,b) in votes.items():
                paired[clock][p]+=int(a)
    for (_,clock),guesses in last_commands.items():
        paired[clock]["same_prediction"]+=int(len(set(guesses.values()))==1)
    for clock,measures in paired.items():
        assert all(original["comparison"][clock].get(k,0)==v for k,v in measures.items())
    for key,c in totals.items():
        expected=Counter(original["counts"][key])
        assert c==expected,(key,c-expected,expected-c)
        assert c["stale_adoptions"]==0
        assert abs(median(times[key])-original["times"][key]["last_semantic"]["p50_ms"])<0.00001
    return totals,windows,paired,times


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export",type=Path)
    parser.add_argument("--out",type=Path,default=OUT)
    args=parser.parse_args()
    if args.export:
        export(args.export,args.out)
    totals,windows,paired,times=verify(args.out)
    intervals=args.out/"intermediate_windows.json"
    if args.export:
        intervals.write_text(json.dumps(windows,sort_keys=True,indent=2)+"\n",encoding="utf8")
    if intervals.exists():
        assert json.loads(intervals.read_text(encoding="utf8"))==windows
    for key,c in sorted(totals.items()):
        print(key,"inferences",c["inferences"],"stale",c["stale_adoptions"],"last adopted",c["last_adopted"],
              "pass",c["strict"],"all four",c["all_four"],"median ms",round(median(times[key]),3))
        for task in ("hold","cancel"):
            overall=sum((value for name,value in windows[key].items() if name.endswith(task)),Counter())
            print("First two messages",task,dict(overall))
    print("Joint reversible and repeated predictions",dict(paired))


if __name__=="__main__":
    main()
