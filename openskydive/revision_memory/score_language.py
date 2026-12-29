"""Truth-side scoring. Read no user data; score only structured logs of the synthetic task."""
import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import torch

from openskydive.revision_memory.benchmark import judge
from openskydive.revision_memory.control import load_controller
from openskydive.revision_memory.language import replay as policy_replay
from openskydive.revision_memory.memory import load_memory
from openskydive.revision_memory.scenario import Episode, make_prefix, WAIT, UP, ESC, HORIZON, TICK_MS


HOME = Path("artifacts/judge")
LOCK = "4fb73f6258ae3f732c7ae7e98dc8fea4c5403c5da3a7d499cd5f037653063f5d"
KEYS = {"first":0,"second":1,"hold":2,"cancel":3,"keep":0,"unsure":None}
SCENES = [(h,s,t) for t in (4,2) for h in (1,2) for s in (False,True)]
CLOCK = TICK_MS * 10**6
MODES = ("continue","freeze")
FOLDER = Path("openskydive/revision_memory")


def check(expr,message):
    if not expr:
        raise AssertionError(message)


def sha(p):
    return sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def save(p,x):
    p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")


def write(p, rows):
    with p.open("x",encoding="utf-8",newline="") as fp:
        w = csv.DictWriter(fp,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def locked_items(bundle):
    check(sha(bundle/"manifest.json")==LOCK,"Changed language pack")
    for name,digest in read(bundle/"manifest.json")["sha256"].items():
        check(sha(bundle/name)==digest,"Changed blind samples")
    answers = {a["id"]:a["label"] for a in read(bundle/"labels.json")}
    known = [a["id"] for a in read(bundle/"inputs.json")["items"]]
    extra = [a["id"] for a in read(bundle/"unclear.json")["items"]]
    check(set(answers)==set(known) and len(answers)==80,"Missing answers")
    check(Counter(answers.values())=={k:16 for k in KEYS if k!="unsure"},"Prior changed")
    check(len(set(known+extra))==92,"Invalid item count")
    return known+extra,answers


def schedule(n):
    rng=np.random.default_rng(731241)
    order=rng.permutation(n)
    directions=rng.permutation(np.arange(n)%2)
    for rank,(index,d) in enumerate(zip(order,directions)):
        for mode in MODES[::1 if not d else -1]:
            yield rank,index,mode


def inspect_row(row, label):
    pred,seed,mode=row["prediction"],row["seed"],row["mode"]
    score=np.asarray(row["logits"],dtype=float)
    check(score.shape==(6,) and np.isfinite(score).all() and tuple(KEYS)[score.argmax()]==pred,
          "Constrained alphabet does not support logged answer")
    ns=row["host_ready_ns"]
    check(0<=row["worker_start_ns"]<=row["worker_done_ns"]<=ns and abs(row["latency_ms"] - ns/1e6)<1e-6,
          "Host/worker temporal order")
    clocks=row["decision_ns"]
    check(len(clocks)==18 and clocks[4]==0 and min(np.diff(clocks))>=0,"Invalid decision times")
    check(len(row["episodes"])==8,"Missing physical branches")
    ready,late=[],[]
    for ep,pos in zip(row["episodes"],SCENES):
        h,s,r=pos
        check((ep["history"],ep["swap"],ep["receipt_tick"])==pos,"Missing or reordered branch")
        t=ep["available_tick"] if ep["available_tick"] is not None else HORIZON
        check(r <= t <= HORIZON,"Impossible semantic resolution")
        stamps=ep["start_ns"],ep["sent_ns"],ep["advanced_ns"]
        check(all(len(a)==HORIZON for a in (*stamps,ep["pending"],ep["actions"],ep["guarded"],
                                             ep["proposals"],ep["scores"])),"Wrong horizon")
        for i in range(HORIZON):
            now=clocks[i+4-r]
            check(now<=stamps[0][i]<=stamps[1][i]<=stamps[2][i],"Inverted send time")
            if i:
                check(stamps[2][i-1]<=stamps[0][i],"Overlapping logical steps")
            if i>=t:
                check(now>=ns and stamps[0][i]>=ns,"A command used unseen semantics")
            check(ep["pending"][i]==(r<=i<t),"Outstanding status drift")
            forced=(r<=i<t and mode=="freeze") or (i>=t and pred=="unsure")
            check(ep["actions"][i]==(WAIT if forced else ep["guarded"][i]),"Dispatch/guard mismatch")
            check(0<=ep["actions"][i]<5 and 0<=ep["proposals"][i]<5,"Non-editor action")
            if i>=r:
                late.append((stamps[1][i] - (i-r)*CLOCK)/1e6)
        if t < HORIZON:
            ready.append((clocks[t+4-r])/1e6)
    return dict(rank=row["rank"],mode=mode,seed=seed,truth=label if label is not None else "unscored",
                prediction=pred,match=int(pred==label) if label else -1,
                action_match=int(KEYS[pred]==KEYS[label]) if label else -1,
                raw_valid=int(row["raw_token"] in tuple("ABCDEF")),
                raw_class_equal=int(row["raw_token"]=="ABCDEF"[tuple(KEYS).index(pred)]),
                latency_ms=row["latency_ms"],earliest_use_ms=min(ready) if ready else None,
                max_issue_slip_ms=max(late),overrun_steps=sum(x>=TICK_MS for x in late))


def score_branch(p, ep, truth):
    receipt,available=ep["receipt_tick"],ep["available_tick"]
    at=available if available is not None else HORIZON
    actions=ep["actions"]
    # The *evaluation* switches at text receipt. The policy only switches after the actual decode.
    env=Episode(p,0,ep["swap"])
    for i,a in enumerate(actions):
        if i==receipt:
            env.revise(KEYS[truth])
        env.advance(a)
    result=env.finish()
    check(result==judge(env),"Independent settlement inconsistency")
    signed=sum(a!=WAIT for a in actions[receipt:at])
    before_up=sum(a==UP for a in actions[receipt:at])
    return dict(ok=int(result.success),wrong=int(result.wrong),held=int(result.held),cancelled=int(result.cancelled),
                old_effects=result.old_effects,old_ups=result.old_ups,stop_ups=result.stop_ups,
                stop_extras=result.stop_extras,post_commit=result.post_commit_moves,
                extra_pending=signed,up_pending=before_up,any_up_pending=int(before_up>0),
                late=int(result.late),early=int(result.early),
                missing=int(result.held and result.request<2),terminal_at_arrival=int(result.terminal_before_revision),
                action_tick=result.signed_tick, effect_tick=result.effect_tick, first_new_ms=result.first_new_ms,
                effect_ms=result.effect_ms, same_request=int(result.same_request_repeat))


def replay_row(memory,factory,row,truth, *, live):
    records=[]
    for original in row["episodes"]:
        h,x,t=original["history"],original["swap"],original["receipt_tick"]
        seed,prediction,source=row["seed"],row["prediction"],row["mode"]
        def simulate(ready,label,mode):
            return policy_replay(memory,factory,seed=seed,history=h,swap=x,receipt_tick=t,
                                 available_tick=ready,prediction=label,mode=mode)
        # Reconstruct proposals, interlock and final dispatch before interpreting any ground truth.
        replayed=simulate(original["available_tick"],prediction,source)
        for k in ("actions","proposals","guarded"):
            check(original[k]==replayed[k],"Visible-policy replay diverged from a timed trace")
        if truth is None or not live:
            continue
        p=make_prefix(seed,h,"dev")
        ideal=t+(row["host_ready_ns"]+CLOCK-1)//CLOCK
        ideal=ideal if ideal<HORIZON else None
        actual=original["available_tick"]
        trials = {
            "timed":original,
            "instant_gold":simulate(t,truth,"continue"),
            "instant_prediction":simulate(t,prediction,"continue"),
            "same_grid_continue":simulate(ideal,prediction,"continue"),
            "same_grid_freeze":simulate(ideal,prediction,"freeze"),
            "same_slot_continue":simulate(actual,prediction,"continue"),
            "same_slot_freeze":simulate(actual,prediction,"freeze"),
        }
        for policy,ep in trials.items():
            check(ep["actions"][:t]==original["actions"][:t],"A future request changed earlier actions")
            records.append(dict(rank=row["rank"],seed=seed,source=source,policy=policy,truth=truth,
                                prediction=prediction,history=h,swap=int(x),receipt=t,
                                available=ep["available_tick"],**score_branch(p,ep,truth)))
    return records


def ratios(rows):
    by_message=defaultdict(list)
    for row in rows:
        by_message[row["rank"]].append(row["ok"])
    check(len({len(m) for m in by_message.values()})==1,"Incomplete group")
    return dict(n=len(rows),messages=len(by_message),pass_all=sum(all(m) for m in by_message.values()),
                **{k:int(sum(r[k] for r in rows)) for k in (
                    "ok","wrong","stop_extras","stop_ups","extra_pending","up_pending","any_up_pending",
                    "old_effects","old_ups","missing","late","early","post_commit","terminal_at_arrival")})


def paired(by_a,by_b):
    """Compute cluster differences under both matched and signed actual latency schedules."""
    def mapped(rows):
        out=defaultdict(list)
        for r in rows:
            out[r["rank"]].append(r["ok"])
        return {rank:int(all(values)) for rank,values in out.items()}
    a,b=mapped(by_a),mapped(by_b)
    check(a.keys()==b.keys(),"Mismatched sentence sets")
    d=np.array([a[k]-b[k] for k in sorted(a)],np.int32)
    if not len(d):
        return dict(n=0)
    picks=np.random.default_rng(29122026).integers(len(d),size=(2000,len(d)))
    ci=np.percentile(d[picks].mean(1),[2.5,97.5]).tolist()
    return dict(n=len(d),freeze_wins=int((d>0).sum()),continue_wins=int((d<0).sum()),
                ties=int((d==0).sum()),delta=float(d.mean()),ci=ci)


def summarize(messages, results):
    detail, paired_results, semantics = [],{},{}
    same, same_effect=set(),set()
    for rank in range(92):
        a,b=[m for m in messages if m["rank"]==rank]
        if a["prediction"]==b["prediction"]:
            same.add(rank)
        if KEYS[a["prediction"]]==KEYS[b["prediction"]]:
            same_effect.add(rank)
    for mode in MODES:
        scored=[m for m in messages if m["mode"]==mode and m["truth"]!="unscored"]
        unscored=[m for m in messages if m["mode"]==mode and m["truth"]=="unscored"]
        def sem(group):
            return dict(n=len(group),correct=sum(m["match"] for m in group),
                        equivalent_action=sum(m["action_match"] for m in group),
                        abstained=sum(m["prediction"]=="unsure" for m in group),
                        compliant_raw=sum(m["raw_valid"] for m in group),
                        raw_prediction_matches=sum(m["raw_class_equal"] for m in group),
                        late_steps=sum(m["overrun_steps"] for m in group),
                        latency_p50_p95_ms=np.percentile([m["latency_ms"] for m in group],[50,95]).tolist(),
                        confusion=dict(Counter(m["prediction"] for m in group)))
        semantics[mode]={"all":sem(scored),
                         **{k:sem([m for m in scored if m["truth"]==k]) for k in tuple(KEYS)[:-1]},
                         "ambiguous_predictions":dict(Counter(m["prediction"] for m in unscored))}
        rows=[r for r in results if r["source"]==mode]
        for policy in dict.fromkeys(r["policy"] for r in rows):
            base=[r for r in rows if r["policy"]==policy]
            for tier in ("all","first","second","hold","cancel","keep","matched","r2","r4"):
                if tier=="all": group=base
                elif tier=="matched": group=[r for r in base if r["rank"] in same]
                elif tier in ("r2","r4"): group=[r for r in base if r["receipt"]==int(tier[-1])]
                else: group=[r for r in base if r["truth"]==tier]
                if group:
                    detail.append(dict(source=mode,policy=policy,group=tier,**ratios(group)))
        for base in ("same_grid","same_slot"):
            a,b=[[r for r in rows if r["policy"]==f"{base}_{arm}"] for arm in ("freeze","continue")]
            paired_results[f"{mode}_{base}"]=paired(a,b)
    a,b=[[r for r in results if r["source"]==arm and r["policy"]=="timed"] for arm in ("freeze","continue")]
    paired_results["timed_all"]=paired(a,b)
    paired_results["timed_matched"]=paired([r for r in a if r["rank"] in same],[r for r in b if r["rank"] in same])
    scored_ranks={r["rank"] for r in a}
    return detail,dict(semantics=semantics,paired=paired_results,
                       matched_prediction_scored=len(same&scored_ranks),matched_effect_scored=len(same_effect&scored_ranks),
                       matched_all=len(same))


def run(args):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    mock=args.mock
    src,dest=args.trace_dir,args.out
    check(not dest.exists(),"Output exists, preserve earlier evidence")
    protocol=read(src/"protocol.json")
    meta=read(src/"summary.json")
    check(sha(src/"traces.jsonl")==meta["trace_sha256"],"Corrupt log")
    check(meta["mode"]==("mock" if mock else "formal"),"Wrong input mode")
    for name,digest in protocol["source_hashes"].items():
        check(sha(FOLDER/name)==digest,"Source mismatch")
    memory_path=Path("artifacts/memory/single/39101.pt")
    control_path=Path("artifacts/control/locked_731229/full.pt")
    check(sha(memory_path)==protocol["memory"] and sha(control_path)==protocol["control"],"Changed weights")
    check(tuple(protocol["labels"])==tuple(KEYS),"Changed alphabetical order")
    if mock:
        ids,answers=["dev00","dev01"],{}
    else:
        check(args.language_lock is not None and protocol==read(args.language_lock),"Language lock changed")
        ids,answers=locked_items(args.bundle)
    memory=load_memory(memory_path,device="cpu")
    factory=load_controller(control_path,device="cpu")
    messages,records=[],[]
    dest.mkdir(parents=True)
    with (src/"traces.jsonl").open(encoding="utf-8") as inp:
        for line,(rank,index,mode) in zip(inp,schedule(len(ids)),strict=True):
            row=json.loads(line)
            check((rank,ids[index],1000+rank,mode)==(row["rank"],row["id"],row["seed"],row["mode"]),
                  "Unregistered trial order or context identity")
            label=answers.get(row["id"])
            messages.append(inspect_row(row,label))
            records.extend(replay_row(memory,factory,row,label,live=not mock))
            if len(messages)%40==0:
                print("Offline verification",len(messages),flush=True)
    write(dest/"messages.csv",messages)
    checks=dict(trials=len(messages),replayed=len(messages)*8,scored=len(records),
                source_sha=sha(Path(__file__)),protocol_sha=sha(src/"protocol.json"),trace_sha=meta["trace_sha256"])
    if not mock:
        check(len(records)==80*2*8*7,"Unexpected evaluation denominator")
        detail,result=summarize(messages,records)
        write(dest/"branches.csv",records)
        write(dest/"rates.csv",detail)
        save(dest/"results.json",result)
    save(dest/"verified.json",checks)
    print(checks)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--trace-dir",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--language-lock",type=Path)
    ap.add_argument("--bundle",type=Path,default=HOME/"language-blind-v1")
    ap.add_argument("--mock",action="store_true",help="Unlabeled smoke test using the controller author's mock trace")
    run(ap.parse_args())
