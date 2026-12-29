"""Export from simulator logs once. Default command recomputes counts with the standard library."""
from __future__ import annotations

import argparse
import csv
import gzip
import json
from math import ceil
from pathlib import Path
from statistics import mean


ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/"artifacts/margin/sealed"
OUT=ROOT/"research/revision_evidence/margin"
POLICIES=("move","wait1","wait2","lag","fixed","table","learned","seed_731250","seed_731251",
          "seed_731252","prefix_oracle","per_future_oracle")


def export():
    import numpy as np
    from .margin import table_index
    from .margin_collect import sha
    decision=json.loads((SOURCE/"decision.json").read_text(encoding="utf8"))
    assert decision["choice_digest"]==sha(SOURCE/"choices.npz")
    out=json.loads((SOURCE/"results.json").read_text(encoding="utf8"))
    assert out["scenes"]==32
    OUT.mkdir(parents=True,exist_ok=False)
    with np.load(SOURCE/"choices.npz",allow_pickle=False) as data:
        cells=table_index(data["features"])
        with (OUT/"summary.csv").open("x",encoding="ascii",newline="") as f:
            w=csv.writer(f,lineterminator="\n")
            w.writerow(["scene","prefix","bin","table","learned","seed_731250","seed_731251","seed_731252",
                        "ticks0","ticks1","ticks2","hits0","hits1","hits2","squared_error","time_abs_error"])
            for s in range(32):
                with np.load(SOURCE/f"family{s:03d}.npz",allow_pickle=False) as raw:
                    assert raw["signature"].item()==decision["choice_digest"]
                    for p in range(4):
                        good=raw["success"][p]
                        time=raw["duration"][p,:,0]
                        bits=["".join(str(int(x)) for x in v) for v in good]
                        brier=float(np.sum((data["later"][s,p]-good[:,1:])**2,dtype=np.float64))
                        err=float(np.abs(data["when"][s,p]@np.arange(1,18)-time).sum())
                        w.writerow([s,p,cells[s,p],*[data["pick_"+k][s,p] for k in POLICIES[5:10]],
                                    *time,*bits,brier,err])
    draws=np.random.default_rng(731253).integers(0,32,(2000,32))
    weights=np.stack([np.bincount(x,minlength=32) for x in draws]).astype(np.uint8)
    (OUT/"bootstrap.bin.gz").write_bytes(gzip.compress(weights.tobytes(),mtime=0))
    info=dict(**decision,training_table=[2,2,2,0,0,0],training_constant=2,
              source_hashes=json.loads((SOURCE/"lock.json").read_text(encoding="utf8")),
              files={n:sha(OUT/n) for n in ("summary.csv","bootstrap.bin.gz")})
    (OUT/"manifest.json").write_text(json.dumps(info,indent=2)+"\n",encoding="utf8")


def quantile(xs,q):
    i=q*(len(xs)-1)
    return xs[int(i)]+(i-int(i))*(xs[ceil(i)]-xs[int(i)])


def verify():
    import hashlib
    meta=json.loads((OUT/"manifest.json").read_text(encoding="utf8"))
    for key in ("summary.csv","bootstrap.bin.gz"):
        assert hashlib.sha256((OUT/key).read_bytes()).hexdigest()==meta["files"][key]
    with (OUT/"summary.csv").open(encoding="ascii",newline="") as f:
        rows=list(csv.DictReader(f))
    assert [(int(x["scene"]),int(x["prefix"])) for x in rows]==[(s,p) for s in range(32) for p in range(4)]
    values={k:[] for k in POLICIES}
    selections={k:[] for k in POLICIES[:-1]}
    for row in rows:
        candidates=[]
        for d in range(3):
            raw=row[f"hits{d}"]
            assert len(raw)==61 and set(raw)<={"0","1"}
            flags=tuple(map(int,raw))
            ticks=int(row[f"ticks{d}"])
            assert 1<=ticks<=17 and (ticks<17)==bool(flags[0])
            candidates.append((ticks,flags))
        def value(pair):
            ticks,y=pair
            return .5*(y[0]+sum(y[1:])/60)-.01*ticks
        index=int(row["bin"])
        choice=dict(move=0,wait1=1,wait2=2,lag=index%3,fixed=meta["training_constant"],
                    table=meta["training_table"][index],prefix_oracle=max(range(3),key=lambda i:value(candidates[i])))
        assert choice["table"]==int(row["table"])
        choice.update({k:int(row[k]) for k in POLICIES[6:10]})
        for k,d in choice.items():
            assert d in (0,1,2)
            selections[k].append(d)
            values[k].append(candidates[d])
        values["per_future_oracle"].append((min(x[0] for x in candidates),
            tuple(map(max,zip(*(x[1] for x in candidates))))))
    stats={}
    scene_values={}
    for k,items in values.items():
        timing=sorted(t*50 for t,y in items if y[0])
        by_label=[sum(sum(y[1+i*15:16+i*15]) for t,y in items) for i in range(4)]
        scene_values[k]=[mean(value(x) for x in items[i:i+4]) for i in range(0,128,4)]
        stats[k]=dict(normal=len(timing),mean_ms=mean(timing) if timing else None,
                      p95_ms=timing[ceil(.95*len(timing))-1] if timing else None,
                      edit=sum(by_label),intent=by_label,utility=mean(scene_values[k]))
        if k!="per_future_oracle":
            stats[k]["same_as_learned"]=sum(a==b for a,b in zip(selections[k],selections["learned"]))
            stats[k]["pauses"]=[selections[k].count(d) for d in range(3)]
    binary=gzip.decompress((OUT/"bootstrap.bin.gz").read_bytes())
    assert len(binary)==64000
    samples=[binary[i:i+32] for i in range(0,len(binary),32)]
    assert all(sum(x)==32 for x in samples)
    for k in ("fixed","table","lag","move","wait1","prefix_oracle"):
        diff=[a-b for a,b in zip(scene_values["learned"],scene_values[k])]
        draws=sorted(sum(a*b for a,b in zip(diff,w))/32 for w in samples)
        stats[k]["learned_delta"]=[mean(diff),quantile(draws,.025),quantile(draws,.975)]
    stats["checks"]=dict(brier=sum(float(row["squared_error"]) for row in rows)/(128*3*60),
                       clock_mae_ms=sum(float(row["time_abs_error"]) for row in rows)*50/(128*3),
                       exact_swap_rule=sum((0 if int(x["bin"])>=3 else 2)==int(x["learned"]) for x in rows))
    return stats


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export",action="store_true")
    args=parser.parse_args()
    if args.export:
        export()
    for name,data in verify().items():
        print(name,json.dumps(data))


if __name__=="__main__":
    main()
