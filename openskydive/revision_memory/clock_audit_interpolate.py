"""T1b: separate, language-free midpoint-clock diagnostic after T1. No physical commands."""
from __future__ import annotations

import argparse
from collections import Counter,defaultdict
from dataclasses import replace
from pathlib import Path

from .clock_audit_report import compare,pair_base,DRAW_SEED,DRAWS
from .score_language_fast import check,digest,read,save,tabulate,unpack


PROTOCOL="02f9251742813669b538fbd2fa2fd8e1c4a8255e65a3ca47bed51b46455c6f1c"
OFFSET="5576bc7a92f8312aa3d0b959a6c16ff668c03e2dcb0b8e7fdb8cf0f1e7920844"
LABELS=("learned","nearest","offset","uniform","fixed","fixed_onsets","onsets")
COMPARISONS=("nearest","offset")
PLAN=Path("research/REVISION_EVAL_CLOCK_B.zh-CN.md")


def make_rows(source,offset):
    import numpy as np
    import torch
    from .clock_audit import materials
    from .memory_robust import load_robust
    from .time_gate import VISUAL,load_gate
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    memory=load_robust(VISUAL,"full_aug")
    gate=load_gate()
    past={(int(r["rank"]),int(r["history"]),int(r["clock"]),int(r["receipt"])):r
          for r in unpack(source/"choice.csv")}
    ids=sorted({k[0] for k in past})
    check(len(ids)==48 and len(past)==384,"T1 denominator")
    out=[]
    for rank in ids:
        streams,idx,times,heads=materials(rank,"formal",memory)
        for h in (1,2):
            a=streams[h,0]
            b=streams[h,1]
            clock=((a.times_ms.astype(np.int64)+b.times_ms.astype(np.int64))//2).astype(np.int32)
            check(clock[0]==a.times_ms[0] and clock[-1]==a.times_ms[-1] and np.diff(clock).min()>=4,
                  "Interpolated endpoint drift")
            mid=replace(a,times_ms=clock)
            cidx=memory.select(mid.frames,mid.elapsed_ms)
            logits=memory.read(mid.frames[cidx],mid.times_ms[cidx],mid.current)
            k=2*(h-1)
            selected=idx[k]
            check(np.array_equal(cidx,selected) and np.array_equal(mid.frames[cidx],a.frames[selected]),
                  "New clock changed selection")
            predicted=heads[k].argmax(-1)
            check(np.array_equal(predicted,logits.argmax(-1)),"New clock changed the visual direction")
            uniform=float(clock[0])+selected.astype(np.float64)*(int(clock[-1])-int(clock[0]))/(len(clock)-1)
            for c,p in enumerate((a,b,mid)):
                ms=p.times_ms[selected].astype(float)
                onsets=p.times_ms[list(p.cue_indices)].astype(float)
                if c==2:check(-887.5<=onsets.mean()<=-812.5,"Invalid midpoint clock")
                for receipt in (2,4):
                    query=receipt*50-1000
                    relative=ms-query
                    votes=gate.votes(np.stack([relative,uniform-query])).mean(1).argmax(-1)
                    decisions=dict(learned=int(votes[0]),nearest=int(abs(relative).argmin()),
                                   offset=int(abs(relative-offset).argmin()),uniform=int(votes[1]),
                                   fixed=int(abs(ms+850).argmin()),fixed_onsets=int(abs(onsets+850).argmin()),
                                   onsets=int(abs(onsets-query).argmin()))
                    if c<2:
                        old=past[rank,h,c,receipt]
                        for name in ("learned","nearest","offset","uniform"):
                            check(decisions[name]==int(old[name]),"T1 endpoint selector disagreement")
                        check(all(int(old[f"ms{j}"])==ms[j] and int(old[f"idx{j}"])==selected[j] and
                                  int(old[f"onset{j}"])==onsets[j] for j in (0,1)),"Unmatched T1 timestamps")
                    out.append(dict(rank=rank,history=h,clock=c,receipt=receipt,ms0=int(ms[0]),ms1=int(ms[1]),
                                    onset0=int(onsets[0]),onset1=int(onsets[1]),uniform0=float(uniform[0]),
                                    uniform1=float(uniform[1]),read0=int(predicted[0]),read1=int(predicted[1]),
                                    target=decisions["onsets"],side=p.sides[decisions["onsets"]],**decisions))
    return out


def summarize(items,offset):
    groups=defaultdict(dict)
    check(len(items)==576,"Expected 576 clock queries")
    for x in items:
        rank,h,c,r=map(int,(x["rank"],x["history"],x["clock"],x["receipt"]))
        check(h in (1,2) and c in (0,1,2) and r in (2,4) and (c,r) not in groups[rank,h],"Unexpected key")
        query=r*50-1000
        def select(a,b,reference):
            return int(abs(int(x[b])-reference)<abs(int(x[a])-reference))
        check(int(x["target"])==int(x["onsets"])==select("onset0","onset1",query),"Wrong true onset")
        check(int(x["nearest"])==select("ms0","ms1",query),"Wrong direct choice")
        check(int(x["offset"])==select("ms0","ms1",query+offset),"Wrong offset")
        check(int(x["fixed"])==select("ms0","ms1",-850) and
              int(x["fixed_onsets"])==select("onset0","onset1",-850),"Wrong fixed query")
        check(int(x["side"])==divmod(h,2)[int(x["target"])],"Wrong target direction")
        groups[rank,h][c,r]=x
    ranks=sorted({rank for rank,_ in groups})
    check(len(groups)==96 and len(ranks)==48,"Changed T1b denominator")
    for values in groups.values():
        check(len(values)==6,"Incomplete six-way test")
        for receipt in (2,4):
            a,b,m=(values[c,receipt] for c in (0,1,2))
            for name in ("onset0","onset1","ms0","ms1"):
                check((int(a[name])+int(b[name]))//2==int(m[name]),"Mean timestamp drift")
            check(int(a["target"])+int(b["target"])==1,"Ordinary endpoints agree")
            check(a["uniform"]==b["uniform"]==m["uniform"],"Clock-blind arm changed")
        check(int(values[2,2]["target"])!=int(values[2,4]["target"]),"Midpoint truth must flip")
    rates=[]
    totals={}
    for name in LABELS:
        for axis in ("choice","direction"):
            counts=Counter()
            mids=Counter()
            ones=Counter()
            for (rank,h),rows in groups.items():
                def hit(x):
                    selected=int(x[name])
                    check(selected in (0,1),"Bad choice")
                    if axis=="choice":return int(x["target"])==selected
                    return int(x[f"read{selected}"])==int(x["side"])
                counts[rank]+=int(all(hit(x) for x in rows.values()))
                mids[rank]+=int(hit(rows[2,2]) and hit(rows[2,4]))
                ones[rank]+=sum(int(hit(x)) for x in rows.values())
            rates.append(dict(method=name,axis=axis,hits=sum(ones.values()),six=sum(counts.values()),
                              twelve=sum(n==2 for n in counts.values()),middle_pair=sum(mids.values())))
            totals[axis,name]={key:counts[key] for key in ranks}
    for key in ("uniform","fixed","fixed_onsets"):
        check(not sum(totals["choice",key].values()),"Clock/reference-insensitive arm solved all six")
    return rates,totals


def validate(out):
    record=read(out/"verified.json")
    for name,value in record["files"].items():
        check(Path(name).name==name and digest(out/name)==value,"Changed evidence file")
    rates,totals=summarize(unpack(out/"decisions.csv"),record["offset"])
    check(unpack(out/"rates.csv")==[{k:str(v) for k,v in row.items()} for row in rates],"Summary mismatch")
    pairs=read(out/"paired.json")
    for axis in ("choice","direction"):
        for other in COMPARISONS:
            expected,_=pair_base(totals[axis,"learned"],totals[axis,other],2)
            check(all(v==pairs[axis][other][k] for k,v in expected.items()),"Paired mean mismatch")
    print("Verified 576 queries, 96 six-condition histories, 48 scenes and 14 method/axis totals")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("run","verify"))
    p.add_argument("--out",type=Path,default=Path("research/revision_evidence/clock_b"))
    p.add_argument("--source",type=Path,default=Path("research/revision_evidence/clock"))
    opts=p.parse_args()
    out=opts.out
    if opts.mode=="run":
        from .clock_audit_report import validate as check_original
        from .clock_audit import CAL
        check(digest(PLAN)==PROTOCOL and digest(CAL)==OFFSET,"Unregistered diagnostic")
        check_original(opts.source)
        offset=read(CAL)["offset_ms"]
        check(not out.exists(),"Do not replace a prior result")
        out.mkdir(parents=True)
        records=make_rows(opts.source,offset)
        rates,totals=summarize(records,offset)
        tabulate(out/"decisions.csv",records)
        tabulate(out/"rates.csv",rates)
        paired={axis:{other:compare(totals[axis,"learned"],totals[axis,other],2)
                      for other in COMPARISONS} for axis in ("choice","direction")}
        save(out/"paired.json",paired)
        save(out/"verified.json",dict(protocol=PROTOCOL,score_source=digest(Path(__file__)),
                                       t1_verified=digest(opts.source/"verified.json"),offset=offset,
                                       bootstrap=DRAW_SEED,draws=DRAWS,files={k.name:digest(k) for k in sorted(out.iterdir())}))
    validate(out)


if __name__=="__main__":
    main()
