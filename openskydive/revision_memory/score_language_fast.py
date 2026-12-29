"""Independent L3 scoring for synthetic typed messages and simulator sends.

The ground truth is available only here. Ambiguous sentences receive risk counts
and no correctness score. Compact validation needs no language model or GPU.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from functools import lru_cache
import gzip
import hashlib
import io
import json
from pathlib import Path


PACK = "dc7454b355312fe5d4a232d79717feb833257eb8a306ab558095545c2c56a2c8"
INTENTS = {"first":0,"second":1,"hold":2,"cancel":3,"keep":0,"unsure":None}
LIVE = ("wait","rule","learned","seed_a","seed_b","seed_c")
DIAG = ("oracle_preview","oracle_both")
BRANCH = tuple((t,h,x) for t in (4,2) for h in (1,2) for x in (False,True))
UNIT = 50_000_000
H = 16
BOOT = 29122026
N_BOOT = 10000


def check(expr,message):
    if not expr:raise AssertionError(message)


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def save(p,obj):
    with p.open("x",encoding="utf-8",newline="\n") as f:
        f.write(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+"\n")


def tabulate(p,items):
    b=io.StringIO(newline="")
    w=csv.DictWriter(b,fieldnames=list(items[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(items)
    data=b.getvalue().encode()
    if p.suffix==".gz":data=gzip.compress(data,mtime=0)
    with p.open("xb") as f:f.write(data)


def unpack(p):
    data=p.read_bytes()
    if p.suffix==".gz":data=gzip.decompress(data)
    return list(csv.DictReader(io.StringIO(data.decode("utf-8"))))


def roles_to_target(label):
    request=INTENTS[label]
    return request if request in (0,1) else 2


def supervision(root):
    import numpy as np
    check(digest(root/"manifest.json")==PACK,"Changed L3 evaluation pack")
    for name,sha in read(root/"manifest.json")["sha256"].items():
        check(digest(root/name)==sha,"Unsealed item metadata")
    ids=[v["id"] for name in ("inputs","unclear") for v in read(root/(name+".json"))["items"]]
    labels={v["id"]:v["label"] for v in read(root/"labels.json")}
    groups={v["id"]:v["group"] for v in read(root/"audit.json")}
    check(len(ids)==len(set(ids))==96 and set(labels)==set(ids[:80]),"Missing items")
    check(Counter(labels.values())=={k:16 for k in tuple(INTENTS)[:5]},"Unequal intent groups")
    for intent in tuple(INTENTS)[:5]:
        check(Counter(groups[q] for q in labels if labels[q]==intent)==
              {k:4 for k in ("direct","contrast","embedded","twice")},"Unequal form groups")
    return [(ids[i],labels.get(ids[i]),groups[ids[i]]) for i in np.random.default_rng(731306).permutation(96)]


@lru_cache(maxsize=8)
def prefix(seed,history):
    from .scenario import make_prefix
    return make_prefix(seed,history,split="dev")


def physical(seed,ep,truth):
    """A diagnostic may use scene labels. A deployed action generator never receives these."""
    from .scenario import WAIT,LEFT,RIGHT,UP,ESC,Episode
    h,x,r=ep["history"],ep["swap"],ep["receipt_tick"]
    adoption=ep["available_tick"]
    k=H if adoption is None else adoption
    p=prefix(seed,h)
    e=Episode(p,0,x)
    q=INTENTS.get(truth) if truth is not None else None
    sent_offset=0
    premature=pre_moves=away=after_submit=after_up=after_esc=0
    for t,act in enumerate(ep["actions"]):
        if t==r and q is not None:e.revise(q)
        moved=act in (LEFT,RIGHT)
        delta=int(act==RIGHT)-int(act==LEFT)
        after=max(-5,min(5,sent_offset+delta))
        if r<=t<k:
            premature+=int(act in (UP,ESC))
            pre_moves+=int(moved)
            if moved and q in (0,1):
                # Physical direction visible *now*, with old moves projected in issuance order.
                side=p.sides[q]^int(x and t>=p.swap_tick)
                goal=(2*side-1)*4
                away+=int(abs(after-goal)>=abs(sent_offset-goal))
        if k<=t:
            after_submit+=int(act in (UP,ESC))
            after_up+=int(act==UP)
            after_esc+=int(act==ESC)
        sent_offset=after
        e.advance(act)
    result=e.finish()
    check(premature==0,"Terminal action before slow semantic admission")
    return dict(receipt=r,history=h,swap=int(x),available=k if k<H else -1,
                valid=int(truth is not None),ok=int(result.success) if truth is not None else -1,
                premoves=pre_moves,premature=premature,away=away,
                stop_premoves=pre_moves if q in (2,3) else 0,
                stop_extras=int(result.stop_extras) if q in (2,3) else 0,
                stop_ups=int(result.stop_ups) if q in (2,3) else 0,
                post_terminal=after_submit,post_up=after_up,post_esc=after_esc,
                wrong=int(result.wrong) if truth is not None else 0,
                held=int(result.held),cancelled=int(result.cancelled),late=int(result.late),
                missing=int(q in (0,1) and result.held),old_ups=result.old_ups,
                old_effects=result.old_effects if truth is not None else 0,
                overwritten=int(result.committed_before_revision) if truth is not None else 0,
                terminal_at_receipt=int(result.terminal_before_revision) if truth is not None else 0)


def check_timing(row,ep,side,fast_ready):
    r,t=ep["receipt_tick"],ep["available_tick"]
    end=H if t is None else t
    check(r==ep["fast_adopt_tick"] and r<=end<=H,"Fast/slow adoption before receipt")
    check(all(len(ep[k])==H for k in ("proposals","guarded","actions","pending","start_ns","sent_ns","advanced_ns")),
          "Truncated controller run")
    delays=[]
    for i,a in enumerate(ep["actions"]):
        now=row["decision_ns"][i+4-r]
        check(now<=ep["start_ns"][i]<=ep["sent_ns"][i]<=ep["advanced_ns"][i],"Time inversion")
        if i>0:check(ep["advanced_ns"][i-1]<=ep["start_ns"][i],"Overlapping send")
        check((r<=i<end)==ep["pending"][i],"Inconsistent pending state")
        if i>=r:
            delays.append((ep["sent_ns"][i]-(i-r)*UNIT)/1e6)
        if r<=i<end:
            check(ep["sent_ns"][i]>=fast_ready,"Preview sent before availability")
            check(a in (0,1,2) and (side!=2 or a==0),"Invalid pre-resolution action")
        if i>=end:
            check(now>=row["host_ready_ns"],"Read slow answer before a sampling edge")
            check(row["prediction"]!="unsure" or a==0,"Unresolved request issued an action")
    return delays


def timed_call(row,item,memory,factory,replay):
    import numpy as np
    rank=row["rank"]
    uid,truth,style=item
    check(row["id"]==uid and row["seed"]==60000+rank,"Trial assignment mismatch")
    check(len(row["episodes"])==48 and set(row["fast_roles"])==set(LIVE),"Missing fast-policy branch")
    check(0<=row["worker_start_ns"]<=row["worker_done_ns"]<=row["host_ready_ns"],"Invalid worker clock")
    check(abs(row["latency_ms"]-row["host_ready_ns"]/1e6)<1e-6,"Changed latency")
    check(len(row["decision_ns"])==18 and row["decision_ns"][4]==0 and min(np.diff(row["decision_ns"]))>=0,
          "Broken common decision grid")
    logits=np.asarray(row["logits"])
    guess=row["prediction"]
    check(logits.shape==(6,) and np.isfinite(logits).all() and tuple(INTENTS)[int(logits.argmax())]==guess,
          "Invalid classification")
    episodes={(e["role"],e["receipt_tick"],e["history"],e["swap"]):e for e in row["episodes"]}
    check(len(episodes)==48 and row["fast_roles"]["wait"]==2,"Inconsistent role assignment")
    adoption={}
    for r in (2,4):
        avail={ep["available_tick"] for ep in row["episodes"] if ep["receipt_tick"]==r}
        check(len(avail)==1,"Arms used different slow availability")
        adoption[r]=next(iter(avail))
    summary=dict(rank=rank,style=style,truth=truth or "unscored",pred=guess,
                 correct=int(truth==guess) if truth else -1,
                 same_action=int(INTENTS[truth]==INTENTS[guess]) if truth else -1,
                 raw_valid=int(row["raw_token"] in tuple("ABCDEF")),latency_ms=row["latency_ms"])
    rows=[]
    slips=[]
    for role in LIVE+(DIAG if truth is not None else ()):
        side=row["fast_roles"][role] if role in LIVE else roles_to_target(truth)
        check(side in (0,1,2),"Invalid preview head")
        slow=truth if role=="oracle_both" else guess
        if role in LIVE:
            ready=row["fast_ready_ns"][role]
            summary["choice_"+role]=side
            summary["latency_"+role]=ready/1e6
        for r in (4,2):
            recovered=replay(memory,factory,row["seed"],r,adoption[r],slow,side)
            check(len(recovered)==4,"Wrong number of replay branches")
            for rep in recovered:
                h,x=rep["history"],rep["swap"]
                if role in LIVE:
                    ep=episodes[role,r,h,x]
                    for key in ("actions","proposals","guarded","pending","available_tick","fast_adopt_tick"):
                        check(ep[key]==rep[key],"Measured send differed from deterministic replay")
                    slips.extend(check_timing(row,ep,side,ready))
                else:
                    ep=rep
                before=episodes["wait",r,h,x]
                check(ep["actions"][:r]==before["actions"][:r],"Changed action before text was available")
                rows.append(dict(rank=rank,role=role,side=side,truth=truth or "unscored",pred=slow,style=style,
                                 **physical(row["seed"],ep,truth)))
    summary["max_issue_slip_ms"]=max(slips)
    summary["branches_late_steps"]=sum(x>=50 for x in slips)
    return summary,rows


def overlap(bundle,weights):
    """Compute exact normalized intersections without printing or exporting a single utterance."""
    from unicodedata import normalize,category
    from .language_fast_train import generated,development
    rows=generated()
    holdout=development()
    lock=read(weights/"train.json")
    train_sha=hashlib.sha256(json.dumps(rows,ensure_ascii=False).encode()).hexdigest()
    check(train_sha==lock["training_digest"] and len(rows)==lock["samples"],"Unfrozen generation procedure")
    for identifier,values in lock["models"].items():
        check(digest(weights/f"{identifier}.pt")==values["sha256"],"Changed language weights")
    dev_sha=hashlib.sha256(json.dumps(holdout,ensure_ascii=False).encode()).hexdigest()
    seq=supervision(bundle)
    reverse={identifier:i for i,(identifier,_,_) in enumerate(seq)}
    test=[(v["id"],v["text"]) for f in ("inputs","unclear") for v in read(bundle/(f+".json"))["items"]]
    hits=set()
    def normalized(t,mode):
        s=normalize("NFKC",t)
        if "space" in mode:s="".join(a for a in s if not a.isspace())
        if "punctuation" in mode:s="".join(a for a in s if not category(a).startswith("P"))
        return s
    results=[]
    for name,src in (("train",rows),("dev",holdout)):
        for key in ("nfkc","nfkc_no_space","nfkc_no_punctuation","nfkc_no_space_or_punctuation"):
            seen=Counter(normalized(s,key) for s,_ in src)
            exact=[(i,seen[normalized(t,key)]) for i,(uid,t) in enumerate(test) if normalized(t,key) in seen]
            hits.update(reverse[test[i][0]] for i,_ in exact)
            results.append(dict(source=name,condition=key,rows=len(src),distinct=len(seen),matches=len(exact),
                                clear=sum(i<80 for i,_ in exact),unclear=sum(i>=80 for i,_ in exact),
                                all_source_hits=sum(n for _,n in exact)))
    return dict(manifest=PACK,train_sha=train_sha,dev_sha=dev_sha,checks=results,
                union_count=len(hits),union_clear=sum(seq[i][1] is not None for i in hits)),hits


MEASURES=("premoves","premature","away","stop_premoves","stop_extras","stop_ups","post_terminal",
          "post_up","post_esc","wrong","held","cancelled","late","missing","old_ups","old_effects",
          "overwritten","terminal_at_receipt")


def rates(items):
    valid=bool(int(items[0]["valid"]))
    grouped=defaultdict(list)
    for x in items:
        check(valid==bool(int(x["valid"])),"Ambiguous and scored items mixed")
        grouped[int(x["rank"])].append(x)
    check(len({len(t) for t in grouped.values()})==1,"Incomplete cluster")
    data=dict(messages=len(grouped),n=len(items),
              passed=sum(int(x["ok"]) for x in items) if valid else -1,
              pass_all=sum(all(int(x["ok"]) for x in v) for v in grouped.values()) if valid else -1)
    for k in MEASURES:
        data[k]=sum(int(x[k]) for x in items)
        data[k+"_items"]=sum(any(int(x[k]) for x in v) for v in grouped.values())
    return data


def summarize(items):
    table=[]
    for role in LIVE+DIAG:
        trial=[x for x in items if x["role"]==role]
        good=[x for x in trial if int(x["valid"])]
        subsets={"all":good,
                 "ambiguous":[x for x in trial if not int(x["valid"])],
                 "stop":[x for x in good if x["truth"] in ("hold","cancel")],
                 "place":[x for x in good if x["truth"] in ("first","second","keep")],
                 "different":[x for x in good if not int(x["overlap"])]}
        for target in tuple(INTENTS)[:-1]:
            subsets[target]=[x for x in good if x["truth"]==target]
        for form in ("direct","contrast","embedded","twice"):
            subsets[form]=[x for x in good if x["style"]==form]
        for tick in (2,4):
            subsets[f"t{tick}"]=[x for x in good if int(x["receipt"])==tick]
        for exchange in (0,1):
            subsets[f"swap{exchange}"]=[x for x in good if int(x["swap"])==exchange]
        for label,members in subsets.items():
            if members:table.append(dict(role=role,group=label,**rates(members)))
    return table


def grouped(items,role,skip=False):
    groups=defaultdict(list)
    for x in items:
        if x["role"]==role and int(x["valid"]) and not (skip and int(x["overlap"])):
            groups[int(x["rank"])].append(int(x["ok"]))
    check(all(len(v)==8 for v in groups.values()),"Partial message in paired analysis")
    return {k:int(all(v)) for k,v in sorted(groups.items())}


def paired(items,role,skip=False):
    import numpy as np
    a=grouped(items,"learned",skip)
    b=grouped(items,role,skip)
    check(a.keys()==b.keys(),"Different scored sentences")
    differences=np.asarray([a[k]-b[k] for k in a],np.int32)
    n=len(a)
    if n==0:return dict(n=0)
    draws=np.random.default_rng(BOOT).integers(n,size=(N_BOOT,n))
    ci=np.percentile(differences[draws].mean(1),[2.5,97.5])
    return dict(n=n,net=int(differences.sum()),delta=float(differences.mean()),low=float(ci[0]),
                high=float(ci[1]),wins=int((differences>0).sum()),ties=int((differences==0).sum()),
                losses=int((differences<0).sum()))


def validate(root):
    registration=read(root/"verified.json")
    for name,d in registration["files"].items():
        check(digest(root/name)==d,"Compact L3 artifacts changed")
    branches=unpack(root/"branches.csv.gz")
    stats=unpack(root/"rates.csv")
    messages=unpack(root/"calls.csv")
    ids={int(x["rank"]):x for x in messages}
    check(len(ids)==len(messages)==registration["messages"]==96,"Incomplete message catalog")
    unique=set()
    for x in branches:
        i=int(x["rank"])
        key=(i,x["role"],int(x["receipt"]),int(x["history"]),bool(int(x["swap"])))
        check(key not in unique and key[2:] in BRANCH,"Invalid or duplicated physical branch")
        check(ids[i]["truth"]==x["truth"] and int(x["premature"])==0,"Mismatched supervision/early release")
        check(x["role"] in (LIVE+DIAG if int(x["valid"]) else LIVE),"Unknown role")
        check((int(x["ok"]) in (0,1))==bool(int(x["valid"])),"Ambiguous item got a physical score")
        unique.add(key)
    check(len(unique)==96*6*8+80*2*8,"Missing L3 branches")
    expected=summarize(branches)
    check(len(expected)==len(stats),"Missing strata")
    for v,w in zip(stats,expected):
        check(v=={k:str(x) for k,x in w.items()},"Aggregate mismatch")
    claims=read(root/"results.json")
    for label,table in claims["pairing"].items():
        for arm,claim in table.items():
            include=label=="no_normalized_overlap"
            learned=grouped(branches,"learned",include)
            other=grouped(branches,arm,include)
            check(len(learned)==claim["n"] and learned.keys()==other.keys(),"Wrong pair count")
            if learned:
                d=[learned[k]-other[k] for k in learned]
                check(int(claim["wins"])==sum(v>0 for v in d) and int(claim["losses"])==sum(v<0 for v in d)
                      and sum(d)==claim["net"],"Wrong paired wins")
    print("Checked",len(messages),"calls",len(unique),"motion branches",len(stats),"strata")


def timing(row):
    extra=0
    maximum=0
    for step,clock in enumerate(row["decision_ns"]):
        end=max(ep["advanced_ns"][step-4+ep["receipt_tick"]] for ep in row["episodes"]
                if 0<=step-4+ep["receipt_tick"]<H)
        maximum=max(maximum,end-clock)
        extra+=int(end+row["scheduled_arrival_error_ns"]>(step+1-4)*UNIT)
    return extra,maximum/1e6


def run(opts):
    import numpy as np
    import torch
    from .control import load_controller
    from .language_fast_run import registration,replay_fast
    from .language_fast_train import development
    from .memory import load_memory
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    root=opts.trace_dir
    out=opts.out
    mock=opts.mode=="mock"
    experiment=read(root/"protocol.json")
    meta=read(root/"summary.json")
    check(not out.exists(),"Keep earlier evaluation files")
    check(meta["mode"]==("mock" if mock else "formal"),"Wrong source")
    check(digest(root/"traces.jsonl")==meta["trace_sha256"],"Changed communication log")
    check(experiment==registration(opts.weights),"Registered policy changed after measurement")
    if mock:
        data=[(f"dev{i:03d}",None,"test") for i,_ in enumerate(development()) if i%12==0]
        items=[data[i] for i in np.random.default_rng(731306).permutation(len(data))]
        repeated=set()
    else:
        check(opts.lock is not None and experiment==read(opts.lock),"Registration changed")
        items=supervision(opts.bundle)
        common,repeated=overlap(opts.bundle,opts.weights)
    check(len(items)==meta["messages"],"Message count")
    out.mkdir(parents=True)
    memory=load_memory(Path("artifacts/memory/single/39101.pt"),device="cpu")
    factory=load_controller(Path("artifacts/control/locked_731229/full.pt"),device="cpu")
    calls=[]
    all_rows=[]
    with (root/"traces.jsonl").open(encoding="utf-8") as fp:
        for rank,(line,item) in enumerate(zip(fp,items,strict=True)):
            trial=json.loads(line)
            check(trial["rank"]==rank,"Unregistered trial rank")
            record,cases=timed_call(trial,item,memory,factory,replay_fast)
            record["overlap"]=int(rank in repeated)
            record["overrun"],record["slot_work_ms"]=timing(trial)
            calls.append(record)
            for e in cases:e["overlap"]=record["overlap"]
            all_rows.extend(cases)
            if (rank+1)%16==0:print("Independently scored",rank+1,"messages",flush=True)
    check(sum(c["overrun"] for c in calls)==meta["slot_overruns"],"Clock overrun mismatch")
    check(abs(max(c["slot_work_ms"] for c in calls)-meta["slot_work_max_ms"])<1e-5,"Slot work mismatch")
    if mock:
        save(out/"verified.json",dict(calls=len(calls),replayed=len(all_rows),scored=0))
        print("Mock only",len(calls),"calls",len(all_rows),"physical branches")
        return
    check(len(calls)==96 and len(all_rows)==5888,"Full trial count")
    formal=[c for c in calls if c["truth"]!="unscored"]
    pair={key:{role:paired(all_rows,role,skip) for role in ("wait","rule","oracle_preview","oracle_both")}
          for key,skip in (("all",False),("no_normalized_overlap",True))}
    diag=dict(classified=sum(v["correct"] for v in formal),equivalent=sum(v["same_action"] for v in formal),
              compliant=sum(v["raw_valid"] for v in calls),
              uncertain=Counter(v["pred"] for v in calls if v["truth"]=="unscored"),
              worker_ms=np.percentile([v["latency_ms"] for v in calls],[50,95,100]).tolist(),
              ready_ms={k:np.percentile([v["latency_"+k] for v in calls],[50,95,100]).tolist() for k in LIVE},
              overruns=sum(v["overrun"] for v in calls),worst_ms=max(v["slot_work_ms"] for v in calls),
              pairing=pair,bootstrap_seed=BOOT,bootstrap_draws=N_BOOT)
    tabulate(out/"calls.csv",calls)
    tabulate(out/"branches.csv.gz",all_rows)
    tabulate(out/"rates.csv",summarize(all_rows))
    save(out/"results.json",diag)
    save(out/"overlap.json",common)
    save(out/"verified.json",dict(messages=len(calls),timed=4608,additional_gold=1280,
                                  script=digest(Path(__file__)),protocol=digest(root/"protocol.json"),
                                  trace_sha=meta["trace_sha256"],bundle=PACK,
                                  files={f.name:digest(f) for f in sorted(out.iterdir())}))
    validate(out)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("mock","overlap","score","verify"))
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--trace-dir",type=Path)
    p.add_argument("--weights",type=Path,default=Path("artifacts/language/fast_train01"))
    p.add_argument("--bundle",type=Path,default=Path("research/revision_evidence/language_fast_inputs"))
    p.add_argument("--lock",type=Path)
    opts=p.parse_args()
    if opts.mode=="verify":validate(opts.out)
    elif opts.mode=="overlap":
        report,_=overlap(opts.bundle,opts.weights)
        save(opts.out,report)
        print("Complete normalized matches",report["union_count"])
    else:
        if opts.trace_dir is None:p.error("Supply the timed trace directory")
        run(opts)


if __name__=="__main__":
    main()
