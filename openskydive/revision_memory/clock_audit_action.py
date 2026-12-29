"""T3 paired CPU counterfactual on the already observed T1 admissions. 'verify' uses the standard library."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

from .clock_audit_report import (closed, compare, pair_base, validate as t1_verify,
                                 verify_rows, DRAW_SEED, DRAWS, IDEAL)
from .score_language_fast import check, digest, read, save, tabulate, unpack


EVIDENCE = Path("research/revision_evidence")
PAST = EVIDENCE / "clock"
JUDGE = Path("artifacts/judge")
ROOT = Path("openskydive/revision_memory")
PLAN = "00c1e69655039759c43ccd92ddecf1a70085ce9a24cf814e77c1413f5c117014"
T1 = "36183ac3fc828b358329fb75e66a16f9c68023ccedc9e7853cf4e41b589c2164"
T2 = "7161550f5d64e373ae64fc5d409feffa4be4bc4145af6ae15d502cfb1649928b"
DEV = "573f59fded189a5cc63c16ac85ba03fa92687e142c1fe11dbe9068a11ba53563"
ARMS = ("learned","nearest","offset","onset")
LIMIT = "reachable"
CONTRASTS = ("offset","learned","nearest")
OLD = tuple(ARMS[:2])


def signature():
    import numpy as np
    import torch
    files = [ROOT / f"{item}.py" for item in (
        "clock_audit_action","clock_audit_onset","onset_replay","onset_memory","time_run","time_gate",
        "clock_audit","clock_audit_report","clock_scene","score_language_fast","scenario","control",
        "benchmark","memory_reader","memory_shared","memory_robust","memory_episode","memory")]
    plan = Path("research/REVISION_EVAL_CLOCK_ACTION.zh-CN.md")
    files.extend((plan, PAST/"verified.json", EVIDENCE/"clock_onset/verified.json",
                  Path("artifacts/time/offset01.json"), Path("artifacts/time/lock01/protocol.json"),
                  Path("artifacts/memory/robust/79501.pt"),Path("artifacts/control/locked_731229/full.pt"),
                  *(Path("artifacts/time/train01")/f"{x}.pt" for x in (731351,731352,731353))))
    check(digest(plan)==PLAN and digest(PAST/"verified.json")==T1
          and digest(EVIDENCE/"clock_onset/verified.json")==T2
          and digest(ROOT/"onset_replay.py")=="6d09e749137b8e2aa446fb8cf2210c5b5de282f73b07a6ca07973483423c7086",
          "Unregistered source")
    check(read(Path("artifacts/time/offset01.json"))["offset_ms"]==32, "Changed calibration")
    return dict(paths={p.as_posix():digest(p) for p in files}, seed=DRAW_SEED, draws=DRAWS,
                trace=read(PAST/"verified.json")["trace_sha"], numpy=np.__version__,torch=str(torch.__version__),
                device="cpu", threads=1, primary="onset-offset", methods=list(ARMS), dev_trace=DEV)


def key(r):
    return (int(r["rank"]),r["role"],int(r["history"]),int(r["clock"]),int(r["swap"]),int(r["receipt"]))


def earliest(prefix,lag,gate,switch,swap,side):
    """Absolute offline reachability after a fixed FIFO prefix. No side information enters the policy."""
    ready = len(prefix)
    check(1<=lag<=3 and 0<=ready<=16 and side in (0,1), "Invalid physical state")
    if any(v in (3,4) for v in prefix):
        raise ValueError("Unexpected prior terminal, hold for separate review")
    pos = 0
    for a in prefix:
        check(a in (0,1,2), "Bad prior command")
        pos = max(-5,min(5,pos+(a==2)-(a==1)))
    for issue in range(max(gate,ready),16):
        effect = issue+lag
        goal = 4 if side ^ int(swap and effect>=switch) else -4
        distance = abs(goal-pos)
        if effect<=16 and distance<=issue-ready:
            return prefix+[2 if goal>pos else 1]*distance+[0]*(issue-ready-distance)+[3]+[0]*(15-issue)
    return prefix+[0]*(16-ready)


def exact(record,old):
    check(all(str(record[k])==v for k,v in old.items()),"Replayed T1 physical result changed")


def controls(raw,old,prepared,timing,rank,split,runtime):
    """Generate all four closed loops together. Validate the two originals before scoring the new arms."""
    import numpy as np
    from .clock_audit import physical
    truth,pred = timing["truth"],timing["pred"]
    deferred = []
    prior = {}
    if raw:
        check(raw["prediction"]==pred and rank==raw["rank"]==raw["seed"],"Prediction mismatch")
        prior = {(e["role"],e["history"],e["clock"],int(e["swap"]),e["receipt_tick"]):e
                 for e in raw["episodes"] if e["role"] in OLD}
        check(len(prior)==32,"Missing recorded branches")
    for receipt in (2,4):
        tick = int(timing[f"ready{receipt}"])
        available = tick if tick>=0 else None
        eps = runtime.replay(prepared, receipt, available, pred)
        check(len(eps)==32,"Incomplete CPU replay")
        for ep in eps:
            arm,h,c,x = (ep[k] for k in ("role","history","clock","swap"))
            check(arm in ARMS and ep["receipt_tick"]==receipt and ep["available_tick"]==available,
                  "Admission changed")
            p = prepared.scenes[2*(h-1)+c]
            if arm in OLD:
                if raw:
                    a = prior[arm,h,c,int(x),receipt]
                    for k in ("proposals","guarded","actions","pending","goal","selection","initial_read",
                              "available_tick","cache_ms","delta_ms"):
                        check(ep[k]==a[k],f"Original T1 branch changed at rank {rank}, {arm}, {k}")
                    check(np.array_equal(p.frames[a["cache_indices"]], prepared.cache[2*(h-1)+c].images),
                          "Original retained pixels changed")
                measured = physical(rank,truth,p,pred,ep)
                if split=="formal":
                    exact(measured,old[key(measured)])
            deferred.append((rank,truth,p,pred,ep))
    return deferred


def records(split,portable):
    """Only the writer receives historical images and elapsed timestamps. The actor sees frozen predictions."""
    from .onset_replay import make_runtime
    from .clock_audit import targets
    if split=="formal":
        t1_verify(PAST)
        calls = unpack(PAST/"calls.csv")
        ids = targets(EVIDENCE/"clock_inputs")
        old = {key(x):x for x in unpack(PAST/"branches.csv.gz") if x["role"] in OLD}
        check(len(old)==3072,"Original count")
    else:
        old = {}
        ids = [(f"demo{i}",label,"mock") for i,label in enumerate(("time","first","second","hold","cancel","unclear"))]
    runtime = make_runtime()
    source = Path("artifacts/time")/("formal02" if split=="formal" else "mock01")
    raw = [None]*len(ids)
    if not portable:
        log = source/"traces.jsonl"
        expected = read(PAST/"verified.json")["trace_sha"] if split=="formal" else DEV
        check(digest(log)==expected and digest(source/"protocol.json")==read(PAST/"verified.json")["protocol"],
              "Timing source hash changed")
        raw = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    check(len(raw)==len(ids),"Wrong timing-source length")
    result = []
    for rank,((uid,truth,_),row) in enumerate(zip(ids,raw)):
        if row:
            check(row["id"]==uid,"Sentence order changed")
        if split=="formal":
            timing = calls[rank]
            check(int(timing["rank"])==rank and timing["truth"]==truth,"T1 sentence order")
        else:
            timing = dict(truth=truth,pred=row["prediction"])
            for r in (2,4):
                val = next(ep["available_tick"] for ep in row["episodes"] if ep["receipt_tick"]==r)
                timing[f"ready{r}"] = -1 if val is None else val
        prepared = runtime.prepare(rank,split)
        result.extend(controls(row,old,prepared,timing,rank,split,runtime))
        if (rank+1)%24==0:
            print("Compared original T1 trajectories through sentence",rank+1,flush=True)
    check(len(result)==len(ids)*64, "Incomplete four-arm rollout")
    return result


def audit_caches(records):
    """An independent T2 pass in the original four-row layout verifies all timestamp provenance."""
    import numpy as np
    from .clock_audit_onset import batch
    from .memory_robust import load_robust
    from .time_gate import load_gate, VISUAL
    from .clock_scene import time_target
    memory, gate = load_robust(VISUAL,"full_aug"),load_gate()
    first = {}
    for rank,_,p,_,ep in records:
        first.setdefault((rank,ep["history"],ep["clock"]),p)
    retained = {}
    for rank in range(len(first)//4):
        group = []
        for h in (1,2):
            for c in (0,1):
                p = first[rank,h,c]
                row = dict(pts=p.times_ms.tolist(),h=h,steps=[])
                group.append((row,np.concatenate((p.frames,p.current[None]))))
        for i,r in enumerate(batch(memory,gate,group)):
            p = first[rank,1+i//2,i%2]
            _,a,b,u,v = r["steps"][-1]
            actual = [r["pts"][a],r["pts"][b]]
            onset = [r["pts"][u],r["pts"][v]]
            for receipt in (2,4):
                retained[rank,1+i//2,i%2,receipt] = (actual,onset,r["direction"],
                    time_target(p,receipt),[int(p.times_ms[x]) for x in p.cue_indices])
    return retained


def score(records,formal):
    from .clock_audit import goal_for, physical
    from .clock_scene import time_target
    refs = audit_caches(records)
    prior = {(int(r["rank"]),int(r["history"]),int(r["clock"]),int(r["receipt"])):r
             for r in unpack(PAST/"choice.csv")} if formal else {}
    outcomes, choices = [], []
    for rank,truth,p,pred,ep in records:
        role,h,c,r = [ep[x] for x in ("role","history","clock","receipt_tick")]
        slot = (rank,h,c,r)
        actual,onset,readout,target,real = refs[slot]
        check(ep["cache_ms"]==actual and ep["onset_ms"]==onset and
              [int(z[1]>z[0]) for z in ep["initial_read"]]==readout, "Unverified cache")
        reference = 50*r-1000
        values = [(v-reference-32 if role=="offset" else v-reference) for v in
                  (onset if role=="onset" else actual)]
        check(values==ep["delta_ms"] and (role=="learned" or ep["selection"]==int(abs(values[1])<abs(values[0]))),
              "Selector drift")
        ready = ep["available_tick"]
        check(ep["diagnostic_only"]==(ready is None or pred!="time"),"Time decision had no authorization")
        check(ep["goal"]==(None if ready is None else goal_for(pred,ep["selection"])),"Incorrect routing")
        row = physical(rank,truth,p,pred,ep)
        row.update(proposals="".join(map(str,ep["proposals"])),guarded="".join(map(str,ep["guarded"])),
                   lag=p.lag,permit=p.gate_tick,exchange=p.swap_tick)
        outcomes.append(row)
        if truth=="time":
            if formal and role!="onset":
                check(int(prior[slot][role])==row["selected"],"Original ordinal changed")
            if not row["swap"]:
                choices.append(dict(rank=rank,history=h,clock=c,receipt=r,role=role,target=target,
                                    selected=row["selected"],ms0=actual[0],ms1=actual[1],onset0=onset[0],
                                    onset1=onset[1],true0=real[0],true1=real[1]))
            if role=="learned":
                chosen = time_target(p,r)
                before = ep["actions"][:ready] if ready is not None else ep["actions"]
                actions = earliest(before,p.lag,p.gate_tick,p.swap_tick,ep["swap"],p.sides[chosen])
                witness = dict(ep,role=LIMIT,actions=actions,selection=chosen,goal=chosen)
                optimistic = physical(rank,truth,p,pred,witness)
                check(optimistic["ok"]==int(3 in actions), "Reachability witness failed")
                optimistic.update(proposals="",guarded="",lag=p.lag,permit=p.gate_tick,exchange=p.swap_tick)
                outcomes.append(optimistic)
    return outcomes,choices


def recount(rows,choices,formal):
    """Recount both clock endpoints, preserving original scene clusters and the exact admission prefix."""
    n = 96 if formal else 6
    timed = 48 if formal else 1
    tape = {key(r):r for r in rows}
    check(len(tape)==len(rows)==64*n+16*timed,"Incorrect control-branch count")
    lookup = {(int(q["rank"]),q["role"],int(q["history"]),int(q["clock"]),int(q["receipt"])):q for q in choices}
    check(len(choices)==len(lookup)==8*timed*4,"Incorrect selection count")
    originals = {key(x):x for x in unpack(PAST/"branches.csv.gz")} if formal else {}
    effects = Counter()
    for (rank,arm,h,c,x,r),row in tape.items():
        a = tape[rank,"learned",h,c,x,r]
        check(arm in (*ARMS,LIMIT) and r in (2,4) and c in (0,1) and h in (1,2) and x in (0,1)
              and row["truth"]==a["truth"] and row["pred"]==a["pred"],"Mismatched key")
        if formal and arm in OLD:
            exact(row,originals[rank,arm,h,c,x,r])
        commands = row["issued"]
        ready = int(row["available"])
        stop = ready if ready>=0 else 16
        check(ready==int(a["available"]) and r<=stop<=16 and len(commands)==16 and
              set(commands)<=set("01234") and commands[:stop]==a["issued"][:stop]
              and set(commands[r:stop])<=set("0"),"Bad pre-admission history")
        if arm!=LIMIT:
            check(len(row["proposals"])==len(row["guarded"])==16 and
                  row["proposals"][:stop]==a["proposals"][:stop] and row["guarded"][:stop]==a["guarded"][:stop],
                  "Proposal changed before admission")
            actual = row["guarded"][:r]+"0"*(stop-r)
            actual += row["guarded"][stop:] if row["pred"]!="unsure" else "0"*(16-stop)
            check(commands==actual,"Unexpected command overrides")
            if row["pred"]!="time":
                check(commands==a["issued"] and row["goal"]==a["goal"],"Clock altered an unrelated task")
        if row["truth"]=="time":
            top = tape[rank,LIMIT,h,c,x,r]
            check(int(row["ok"])<=int(top["ok"]), "Controller exceeded physical limit")
            if arm==LIMIT:
                side = divmod(h,2)[int(row["target"])]
                ideal = earliest(list(map(int,commands[:stop])),int(row["lag"]),int(row["permit"]),
                                 int(row["exchange"]),x,side)
                check("".join(map(str,ideal))==commands and int(3 in ideal)==int(row["ok"]),"Bad witness")
                continue
            q = lookup[rank,arm,h,c,r]
            check(int(q["selected"])==int(row["selected"]) and int(q["target"])==int(row["target"]),
                  "Switch information leaked into selection")
            def nearest(field,delay):
                d = [abs(int(q[field+str(j)])-r*50+1000-delay) for j in (0,1)]
                return int(d[1]<d[0])
            check(nearest("true",0)==int(q["target"]),"Incorrect true target")
            if arm!="learned":
                check(nearest("onset" if arm=="onset" else "ms",32 if arm=="offset" else 0)
                      ==int(q["selected"]), "Selection recalculation failed")
            if formal and arm=="onset":
                control = originals[rank,IDEAL,h,c,x,r]
                effects["same_as_true_tape"] += int(row["issued"]==control["issued"])
                effects["same_as_true_outcome"] += int(row["ok"]==control["ok"])
    rates, totals = [], {}
    for arm in (*ARMS,LIMIT):
        subset = [r for r in rows if r["role"]==arm]
        time = [r for r in subset if r["truth"]=="time"]
        groups = dict(time=time,t2=[r for r in time if int(r["receipt"])==2],
                      t4=[r for r in time if int(r["receipt"])==4])
        if arm!=LIMIT:
            groups.update(other=[r for r in subset if r["truth"] not in ("time","unclear")],
                          unclear=[r for r in subset if r["truth"]=="unclear"])
        for group,items in groups.items():
            stats,hits = closed(items)
            rates.append(dict(role=arm,group=group,**stats))
            if group=="time":
                totals[arm] = hits
        if arm!=LIMIT:
            pairs = Counter()
            for q in choices:
                if arm==q["role"]:
                    pairs[q["rank"],q["history"],q["receipt"]] += int(int(q["target"])==int(q["selected"]))
            check(len(pairs)==4*timed,"Missing selection pair")
            effects[arm+"_choices"] = sum(pairs.values())
            effects[arm+"_both"] = sum(v==2 for v in pairs.values())
    return rates,totals,dict(effects)


def validate(out):
    lock = read(out/"verified.json")
    check(lock["protocol"]==PLAN and lock["t1"]==T1 and lock["t2"]==T2 and digest(PAST/"verified.json")==T1,
          "Reference changed")
    for file,value in lock["files"].items():
        check(Path(file).name==file and digest(out/file)==value,"Changed T3 file")
    formal = lock["split"]=="formal"
    rows = unpack(out/"branches.csv.gz")
    choices = unpack(out/"choices.csv.gz")
    rates,totals,effects = recount(rows,choices,formal)
    verify_rows(unpack(out/"rates.csv"),rates)
    check(effects==read(out/"selection.json"),"Selection mismatch")
    if formal:
        t1_verify(PAST)
        results = read(out/"paired.json")
        for arm in CONTRASTS:
            expected,_ = pair_base(totals["onset"],totals[arm],8)
            check(all(results[arm][k]==v for k,v in expected.items()),"Paired effect changed")
    print(f"Verified {len(rows)} T3 branches including reachability witnesses and {len(choices)} selections")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("dev","formal","verify","replay"))
    p.add_argument("--out",type=Path)
    p.add_argument("--lock",type=Path,default=JUDGE/"onset-action-lock.json")
    args = p.parse_args()
    dev = args.mode=="dev"
    out = args.out or (JUDGE/"onset-action-dev" if dev else EVIDENCE/"clock_action")
    if args.mode=="verify":
        validate(out)
        return
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    portable = args.mode=="replay"
    split = "dev" if dev else "formal"
    current = signature()
    if portable:
        validate(out)
        check(all(digest(Path(f))==sha for f,sha in read(args.lock)["paths"].items()),"Changed runtime source")
    else:
        if dev:
            check(not args.lock.exists(),"Do not overwrite a lock")
        else:
            check(read(args.lock)==current,"Executable T3 lock mismatch")
        check(not out.exists(),"Do not overwrite prior results")
        out.mkdir(parents=True)
    data = records(split,portable)
    print("Original controls match. Assessing the alternate selectors.",flush=True)
    rows,choices = score(data,not dev)
    rates,totals,effects = recount(rows,choices,not dev)
    if portable:
        for name,table in (("branches",rows),("choices",choices)):
            verify_rows(unpack(out/(name+".csv.gz")),table)
        print("Every CPU counterfactual and reachability witness was reproduced.")
        return
    check(signature()==current,"Sources changed during the run")
    tabulate(out/"branches.csv.gz",rows)
    tabulate(out/"choices.csv.gz",choices)
    tabulate(out/"rates.csv",rates)
    save(out/"selection.json",effects)
    if not dev:
        save(out/"paired.json",{arm:compare(totals["onset"],totals[arm],8) for arm in CONTRASTS})
    save(out/"verified.json",dict(protocol=PLAN,t1=T1,t2=T2,source=digest(Path(__file__)),split=split,
                                  lock=digest(args.lock) if not dev else None,original=DEV if dev else current["trace"],
                                  seed=DRAW_SEED,draws=0 if dev else DRAWS,
                                  files={p.name:digest(p) for p in sorted(out.iterdir())}))
    validate(out)
    if dev:
        save(args.lock,current)
        print("Locked T3", digest(args.lock))


if __name__=="__main__":
    main()
