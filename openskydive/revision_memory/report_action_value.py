"""Portable M4 re-count. Verification uses the Python standard library only."""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
import gzip
import hashlib
import io
import json
from pathlib import Path


DOMAINS=("clear","faded","overlay")
TRAINED=("action_pair","coverage_pair","action_ordered","coverage_ordered")
FIXED=("raw","pixel","stretch","stretch_clear","stretch_pixel")
ORACLES=("history_oracle","common_index_oracle")
SEEDS=(69401,69402,69403)
PAIR=tuple((i,j) for i in range(24) for j in range(i+1,24))
FLAGS=("success","wrong","early","late","old_ups","stop_ups","stop_extras",
       "committed_before_revision","terminal_before_revision","post_commit_moves","overdue_commands")
SHEETS=("rates.csv","paired.csv","scenes.csv")


def check(condition,message):
    if not condition:raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sheet(path):
    with (gzip.open if path.suffix==".gz" else open)(path,"rt",encoding="utf-8",newline="") as f:
        return list(csv.DictReader(f))


def save(path,rows):
    with path.open("xb") as f,gzip.GzipFile(fileobj=f,mode="wb",filename="",mtime=0) as target:
        with io.TextIOWrapper(target,encoding="utf-8",newline="") as text:
            writer=csv.DictWriter(text,fieldnames=list(rows[0]),lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


def plans():
    for seed in SEEDS:
        for name in TRAINED:yield name,seed
    for name in FIXED+ORACLES:yield name,0



def export(root,out):
    import numpy as np
    from .eval_action_value import verify,world_list
    verify(root)
    run=read(root/"run.json")
    docs=run["manifest"]
    n=run["n_scenes"]
    out.mkdir(parents=True,exist_ok=False)
    for name in SHEETS:
        # The raw run stores platform-native CSV newlines. The public tables use LF.
        text=(root/name).read_text(encoding="utf-8")
        (out/name).write_bytes(text.encode("utf-8"))
    physical=[]
    events=[]
    choices=[]
    with np.load(root/"atlas.npz",allow_pickle=False) as f:
        ledger=f["ledger"]
        actions=f["commands"]
        proposals=f["proposals"]
        for row in range(n*4):
            for head in range(4):
                for branch in range(20):
                    ref=(row,head,branch)
                    physical.append(dict(scene=row//4,history=row%4,head=head,branch=branch,
                        commands="".join(map(str,actions[ref])),proposals="".join(map(str,proposals[ref])),
                        **{k:int(ledger[ref][run["ledger_fields"].index(k)]) for k in FLAGS}))
    save(out/"paths.csv.gz",physical)
    for domain in DOMAINS:
        folder=root/domain
        ps=world_list(run["split"],run["first"],n,domain)
        with np.load(folder/"all_pairs.npz",allow_pickle=False) as f:
            answers=f["answers"]
            for row,p in enumerate(ps):
                events.append(dict(domain=domain,scene=row//4,history=row%4,
                    first=sum(1<<x for x in p.evidence[0]),second=sum(1<<x for x in p.evidence[1]),
                    heads="".join(map(str,answers[row]))))
        for name,seed in plans():
            with np.load(folder/f"{name}_{seed}.npz",allow_pickle=False) as f:
                ids=f["pair"]
                audited=set(map(int,f["audit"]))
                for row,pair in enumerate(ids):
                    choices.append(dict(domain=domain,method=name,seed=seed,scene=row//4,history=row%4,
                                        pair=int(pair),audited=int(row in audited)))
    save(out/"events.csv.gz",events)
    save(out/"choices.csv.gz",choices)
    counts={k:run[k] for k in ("n","n_scenes","first","split","reads","physical","actor_trials","single_check")}
    payload=dict(**counts,source=digest(Path(__file__)),assessment=digest(root/"run.json"),
                 input_audit=run["inputs"],candidate_summary={d:read(root/d/"result.json")["effects"] for d in DOMAINS},
                 ci_seed=docs["bootstrap"],draws=docs["draws"],registration=docs["files"],
                 files={file.name:digest(file) for file in sorted(out.iterdir())})
    (out/"compact.json").write_bytes((json.dumps(payload,indent=2,allow_nan=False)+"\n").encode("utf-8"))



def census(value):
    n=len(value)//4
    rows=[traces for _,_,traces,_ in value]
    ok=[[r[0] for r in row] for row in rows]
    total=20*len(rows)
    correct=sum(x[1] for x in value)
    covered=sum(x[0] for x in value)
    denom=2*n
    passed=sum(map(sum,ok))
    static=sum(sum(row[:8]) for row in ok)
    strict=sum(all(ok[4*s+h][2*i+x] for h in range(4) for i in range(4))
               for s in range(n) for x in range(2))
    by_scene=[sum(map(sum,ok[4*s:4*s+4])) for s in range(n)]
    stats=dict(histories=len(rows),n=total,passed=passed,covered=covered,both=correct,
               both_without_cover=sum(b and not a for a,b,_,_ in value),
               static=static,static_total=8*len(rows),static_strict=strict,static_groups=denom,
               revised=passed-static,revised_total=12*len(rows),
               first_to_second=sum(sum(row[8:14]) for row in ok),
               second_to_first=sum(sum(row[14:]) for row in ok),
               all20=sum(all(row) for row in ok),actor_trials=20*sum(z[3] for z in value),
               single_check=1)
    for i,delay in enumerate((2,6,8)):
        stats["pre"+str(delay)]=sum(row[j+2*i+swap] for row in ok for j in (8,14) for swap in (0,1))
    for pos,key in enumerate(FLAGS[1:],1):
        stats[key]=sum(x[pos] for row in rows for x in row)
    return stats,by_scene


def validate(out):
    meta=read(out/"compact.json")
    for file,signature in meta["files"].items():
        check(Path(file).name==file and digest(out/file)==signature,"Portable file changed")
    n=meta["n_scenes"]
    size=n*4
    def index(x):
        return int(x["scene"])*4+int(x["history"])
    paths={}
    for row in sheet(out/"paths.csv.gz"):
        key=(index(row),int(row["head"]),int(row["branch"]))
        check(key not in paths,"Duplicate path")
        for name in ("commands","proposals"):
            check(len(row[name])==16 and set(row[name])<=set("01234"),"Invalid physical trajectory")
        paths[key]=tuple(int(row[col]) for col in FLAGS)
    check(len(paths)==size*4*20==meta["physical"],"Lost control outcomes")
    tapes={(j,h):tuple(paths[j,h,t] for t in range(20)) for j in range(size) for h in range(4)}
    values={ref:sum(row[0] for row in tape) for ref,tape in tapes.items()}
    data={}
    oracle={}
    for entry in sheet(out/"events.csv.gz"):
        key=(entry["domain"],index(entry))
        marks=(int(entry["first"]),int(entry["second"]))
        check(key not in data and all(0<m<1<<24 for m in marks) and marks[0]&marks[1]==0,"Events changed")
        check(len(entry["heads"])==276 and set(entry["heads"])<=set("0123"),"Missing candidate")
        heads=tuple(map(int,entry["heads"]))
        data[key]=(marks,heads)
        oracle[key]=[values[key[1],h] for h in heads]
    check(len(data)*276==meta["reads"]==3*size*276,"Missing RGB readings")


    upper={}
    for domain in DOMAINS:
        widths=[]
        several=better=0
        for scene in range(n):
            shared=[sum(oracle[domain,scene*4+h][p] for h in range(4)) for p in range(276)]
            upper[domain,scene]=shared.index(max(shared))
            masks=data[domain,4*scene][0]
            check(all(masks==data[domain,4*scene+h][0] for h in range(4)),"History-specific event times")
            full=[shared[p] for p,(i,j) in enumerate(PAIR) if all(m&((1<<i)|(1<<j)) for m in masks)]
            widths.append(max(full)-min(full))
            several+=int(len(full)>1)
            better+=int(max(shared)>max(full))
        diag=meta["candidate_summary"][domain]
        check(widths==diag["pair_widths"] and several==diag["full_multiple"]
              and better==diag["maximum_beats_full"] and sum(widths)==diag["full_range_total"]
              and sum(v>0 for v in widths)==diag["full_different"],"Candidate contrast drift")
    retained={}
    seen=0
    for choice in sheet(out/"choices.csv.gz"):
        domain=choice["domain"]
        name=choice["method"]
        seed=int(choice["seed"])
        j=index(choice)
        key=(domain,name,seed,j)
        pair=int(choice["pair"])
        check(0<=pair<276 and key not in retained,"Bad candidate ID")
        if name=="history_oracle":
            scores=oracle[domain,j]
            check(pair==scores.index(max(scores)),"Per-history optimum")
        if name=="common_index_oracle":
            check(pair==upper[domain,j//4],"Shared-index optimum")
        mask=(1<<PAIR[pair][0])|(1<<PAIR[pair][1])
        members,heads=data[domain,j]
        head=heads[pair]
        audited=int(choice["audited"])
        check(audited in (0,1) and (audited or name not in TRAINED[:2]),"Unaudited primary")
        retained[key]=(all(m&mask for m in members),head==j%4,tapes[j,head],audited)
        seen+=audited
    check(len(retained)*20==meta["n"]==len(DOMAINS)*len(tuple(plans()))*size*20,"Missing choices")
    check(seen*20==meta["actor_trials"],"Unexpected number audited")

    def method_key(r):
        return r["domain"],r["method"],int(r["seed"])
    rows=sheet(out/"rates.csv")
    printed={method_key(r):r for r in rows}
    targets=sheet(out/"scenes.csv")
    reference={(*method_key(r),int(r["scene"])):int(r["ok"]) for r in targets}
    check(len(rows)==len(printed)==meta["single_check"]==3*len(tuple(plans())),"Policy grid")
    check(len(targets)==len(reference)==n*len(printed),"Scene table dimensions")
    for domain in DOMAINS:
        for name,seed in plans():
            key=(domain,name,seed)
            row=printed[key]
            stats,scenes=census([retained[key+(j,)] for j in range(size)])
            for k,value in stats.items():
                check(int(row[k])==value,"Aggregate disagreement: "+str(key)+" "+k)
            check(scenes==[reference[key+(j,)] for j in range(n)],"Scene count disagreement")
    paired=sheet(out/"paired.csv")
    check(len(paired)==4*(4+len(FIXED)+len(ORACLES)),"Contrast grid")
    for item in paired:
        domains=DOMAINS if item["domain"]=="mixed" else (item["domain"],)
        left,right=item["left"],item["right"]
        seeds=SEEDS if right in TRAINED else (0,)*len(SEEDS)
        diffs=[sum(reference[d,left,a,s]-reference[d,right,b,s] for d in domains
                   for a,b in zip(SEEDS,seeds)) for s in range(n)]
        total=n*80*len(domains)*len(SEEDS)
        check(sum(diffs)==int(item["net"]) and total==int(item["base"])
              and abs(sum(diffs)/total-float(item["delta"]))<1e-12,"Paired point estimate drift")
        check(int(item["win"])==sum(x>0 for x in diffs)
              and int(item["tie"])==sum(x==0 for x in diffs)
              and int(item["loss"])==sum(x<0 for x in diffs),"Paired signs drift")
    print("Recounted",meta["reads"],"candidate predictions,",meta["n"],"selected trials,",
          len(reference),"scene totals and",len(paired),"paired means")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("verify","extract"))
    parser.add_argument("--out",type=Path,default=Path("research/revision_evidence/m4"))
    parser.add_argument("--source",type=Path)
    args=parser.parse_args()
    if args.mode=="extract":
        if args.source is None:parser.error("Raw measured source required")
        export(args.source,args.out)
    validate(args.out)


if __name__=="__main__":
    main()
