"""Compact M5 evidence. 'verify' requires only Python's standard library."""
from __future__ import annotations

import argparse
import csv
from collections import Counter
import gzip
import hashlib
import io
import json
from pathlib import Path


MODES=("base","time","camera","both")
SEEDS=(79501,79502,79503)
METHODS=("clean","full_aug","clean_fixed","full_fixed","writer_fixed","m2","pixel","clean_gold","full_gold")
COUNTED=("wrong","early","late","stop_ups","stop_extras","overdue_commands")
AXES={"covered":4,"all4":1,"sixteen":2,"branches":32}
SHEETS=("rates.csv","paired.csv","rule.csv","clock.csv")


def check(x,message):
    if not x:raise ValueError(message)


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def load(file):
    return json.loads(file.read_text(encoding="utf-8"))


def rows(file):
    raw=file.read_bytes()
    if file.suffix==".gz":raw=gzip.decompress(raw)
    return list(csv.DictReader(io.StringIO(raw.decode("utf-8"))))


def mask(vals):
    return sum(int(b)<<j for j,b in enumerate(vals))


def export(source,out):
    import numpy as np
    from .eval_robust import verify
    from .run_eval import JUDGE
    from .memory_episode import make_episode
    verify(source)
    run=load(source/"run.json")
    n=run["n"]
    out.mkdir(exist_ok=False,parents=True)
    for name in SHEETS:
        (out/name).write_bytes((source/name).read_text(encoding="utf-8").encode("utf-8"))
    marks=[]
    for i in range(n):
        p=make_episode(run["first"]+i,0,run["split"])
        marks.append(tuple(sum(1<<x for x in event) for event in p.evidence))
    b=io.StringIO(newline="")
    w=csv.writer(b,lineterminator="\n")
    w.writerow(("mode","seed","model","scene","marks1","marks2","indices","first","second","static","swap",*COUNTED))
    for mode in MODES:
        for seed in (0,*SEEDS):
            for method in (METHODS if seed else ("rule",)):
                folder=source/mode
                path=(folder/str(seed) if seed else folder)/(method+".npz")
                with np.load(path,allow_pickle=False) as data:
                    ledger=data["ledger"].reshape(n,2,16,-1)
                    if seed:
                        answers=data["logits"].argmax(-1).reshape(n,4,2)
                        indices=data["indices"].reshape(n,4,2)
                    for i in range(n):
                        if seed:
                            p,q=mask(answers[i,:,0]),mask(answers[i,:,1])
                            pairs=".".join(str(int(x)) for x in indices[i].ravel())
                        else:
                            p,q=12,10
                            pairs="."
                        won=ledger[i,:,:,JUDGE.index("success")]
                        w.writerow((mode,seed,method,i,*marks[i],pairs,p,q,mask(won[0]),mask(won[1]),
                                    *(int(ledger[i,:,:,JUDGE.index(k)].sum()) for k in COUNTED)))
    (out/"masks.csv.gz").write_bytes(gzip.compress(b.getvalue().encode(),mtime=0))
    payload={key:run[key] for key in ("n","split","first","control","rule","read","scalar","audit")}
    source_data=run["manifest"]
    payload.update(source=digest(Path(__file__)),assessment=digest(source/"run.json"),
                   registration=source_data["files"],ci_seed=source_data["ci_seed"],draws=source_data["draws"],
                   files={p.name:digest(p) for p in sorted(out.iterdir())})
    (out/"compact.json").write_bytes((json.dumps(payload,indent=2,allow_nan=False)+"\n").encode("utf-8"))


def scene(row):
    read1,read2=int(row["first"]),int(row["second"])
    check(0<=read1<16 and 0<=read2<16,"Direction mask")
    paired=15^((read1^12)|(read2^10))
    masks=(int(row["marks1"]),int(row["marks2"]))
    check(all(0<x<1<<24 for x in masks) and masks[0]&masks[1]==0,"Overlapping events")
    if row["model"]=="rule":
        covered=15
    else:
        choices=tuple(map(int,row["indices"].split(".")))
        check(len(choices)==8 and all(0<=a<b<24 for a,b in zip(choices[::2],choices[1::2])),"Invalid frame selection")
        selected=((1<<a)|(1<<b) for a,b in zip(choices[::2],choices[1::2]))
        covered=mask(all(pair&mark for mark in masks) for pair in selected)
    ok=(int(row["static"]),int(row["swap"]))
    check(all(0<=v<65536 for v in ok),"Invalid action mask")
    complete=paired==15
    whole=sum(x==65535 for x in ok)
    stats=dict(scenes=1,histories=4,covered=covered.bit_count(),both=paired.bit_count(),
               matched_when_covered=(covered&paired).bit_count(),matched_without_cover=(paired&~covered).bit_count(),
               first=4-(read1^12).bit_count(),second=4-(read2^10).bit_count(),all4=int(complete),
               n=32,branches=sum(x.bit_count() for x in ok),
               four=sum((x>>(h*4))&15==15 for x in ok for h in range(4)),four_total=8,
               sixteen=whole,sixteen_total=2,stable=int(ok[0]==65535),swapped=int(ok[1]==65535),
               good_read_bad_control=(2-whole) if complete else 0,bad_read_good_control=0 if complete else whole)
    return dict(**stats,**{k:int(row[k]) for k in COUNTED})

def validate(out):
    meta=load(out/"compact.json")
    for fname,signature in meta["files"].items():
        check(Path(fname).name==fname and digest(out/fname)==signature,"Portable digest mismatch")
    n=meta["n"]
    samples=rows(out/"masks.csv.gz")
    expected=4*(1+len(SEEDS)*len(METHODS))*n
    check(len(samples)==expected,"Lost scene entries")
    check(meta["control"]+meta["rule"]==32*expected and meta["rule"]==4*n*32
          and meta["read"]*8==meta["control"],"Wrong sample accounting")
    entries={}
    indices={}
    for x in samples:
        key=(x["mode"],int(x["seed"]),x["model"],int(x["scene"]))
        check(key not in entries,"Duplicate scene")
        entries[key]=scene(x)
        indices[key]=(x["indices"],x["first"],x["second"],x["static"],x["swap"])
    grid=rows(out/"rates.csv")+rows(out/"rule.csv")
    observed=set()
    for result in grid:
        mode=result["mode"]
        seed=int(result.get("seed",0))
        method=result.get("model","rule")
        key=(mode,seed,method)
        check(mode in MODES and key not in observed and ((seed in SEEDS and method in METHODS)
              or (seed==0 and method=="rule")),"Unexpected method")
        observed.add(key)
        results=Counter()
        for i in range(n):
            record=entries[key+(i,)]
            results.update(record)
            if method in ("clean","full_aug"):
                twin="clean_fixed" if method=="clean" else "full_fixed"
                check(indices[mode,seed,twin,i][0]==indices[key+(i,)][0],"Changed cache before readout")
            if method in ("pixel","rule","clean_gold","full_gold"):
                check(record["covered"]==4,"Visible or selected evidence lost")
        check(all(int(result[k])==v for k,v in results.items()),"Action or readout aggregation")
    check(len(observed)*n==len(samples),"Lost methods")
    pairs=rows(out/"paired.csv")
    check(len(pairs)==4*len(AXES)*9,"Lost paired contrast")
    for x in pairs:
        axis=x["axis"]
        left,right=x["left"],x["right"]
        d=[sum(entries[x["mode"],s,left,i][axis]-entries[x["mode"],s,right,i][axis] for s in SEEDS)
           for i in range(n)]
        total=AXES[axis]*len(SEEDS)*n
        check(sum(d)==int(x["net"]) and total==int(x["base"])
              and abs(sum(d)/total-float(x["delta"]))<1e-12,"Paired point drift")
        check(sum(y>0 for y in d)==int(x["wins"]) and sum(y==0 for y in d)==int(x["ties"])
              and sum(y<0 for y in d)==int(x["losses"]),"Paired signs drift")
    clocks=rows(out/"clock.csv")
    check(len(clocks)==2*len(SEEDS)*len(METHODS),"Lost timing contrasts")
    for v in clocks:
        base={"time":"base","both":"camera"}[v["mode"]]
        for i in range(n):
            k=(int(v["seed"]),v["model"],i)
            a=indices[(base,)+k]
            b=indices[(v["mode"],)+k]
            if int(v["indices"])==0:check(a[0]==b[0],"Hidden timing-dependent frames")
            if int(v["correct"])==0:check(a[1:3]==b[1:3],"Hidden timing-dependent answers")
            if int(v["ledger"])==0:check(a[3:]==b[3:],"Hidden timing-dependent effect")
    print("Recounted",meta["control"],"controller paths,",meta["rule"],"rule paths,",
          len(entries),"group records,",len(pairs),"paired means")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("verify","extract"))
    parser.add_argument("--out",type=Path,default=Path("research/revision_evidence/m5"))
    parser.add_argument("--source",type=Path)
    args=parser.parse_args()
    if args.mode=="extract":
        if args.source is None:parser.error("Raw measured source required")
        export(args.source,args.out)
    validate(args.out)


if __name__=="__main__":
    main()
