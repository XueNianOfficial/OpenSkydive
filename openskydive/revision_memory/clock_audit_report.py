"""Re-count T1 whole-sentence and paired-clock scores using only the standard library."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from .score_language_fast import check, digest, read, unpack


ACTIVE=("learned","nearest","uniform","reply_time")
IDEAL="ideal_admission"
TYPES=("first","second","hold","cancel","time","unsure")
HEADS=ACTIVE+("seed_a","seed_b","seed_c","no_clock","offset")
DRAW_SEED=29122026
DRAWS=10000
COUNTS=("wrong","late","missing","held","stop_ups","stop_extras","post_up","post_esc","premature",
        "pending_move","missed","overdue","post_moves","cancelled","released","early")


def keyed(items,group):
    cells=defaultdict(dict)
    for row in items:
        key=tuple(int(row[x]) for x in group)
        clock=int(row["clock"])
        check(clock in (0,1) and clock not in cells[key],"Duplicate or invalid clock")
        cells[key][clock]=row
    check(all(len(value)==2 for value in cells.values()),"Unpaired record")
    return cells


def closed(items):
    valid=items[0]["truth"]!="unclear"
    paired=keyed(items,("rank","history","receipt","swap"))
    per_scene=Counter()
    for (rank,*_),cells in paired.items():
        check(all((r["truth"]!="unclear")==valid for r in cells.values()),"Mixed supervision")
        per_scene[rank]+=int(all(int(x["ok"])==1 for x in cells.values()))
    n=len(per_scene)
    count=len(paired)//n
    check(len(items)==2*n*count,"Ragged outcome grid")
    stats=dict(messages=n,trials=len(items),pairs=len(paired),
               hit=sum(int(x["ok"]) for x in items) if valid else -1,
               both=sum(per_scene.values()) if valid else -1,
               strict=sum(v==count for v in per_scene.values()) if valid else -1)
    for flag in COUNTS:
        stats[flag]=sum(int(r[flag]) for r in items)
        stats[flag+"_messages"]=len({int(r["rank"]) for r in items if int(r[flag])})
    return stats,dict(sorted(per_scene.items()))


def summarize(items):
    out=[]
    paired={}
    for role in (*ACTIVE,IDEAL):
        subset=[x for x in items if x["role"]==role]
        time=[x for x in subset if x["truth"]=="time"]
        groups={"time":time,"t2":[x for x in time if int(x["receipt"])==2],
                "t4":[x for x in time if int(x["receipt"])==4],
                "no_exchange":[x for x in time if not int(x["swap"])],
                "exchange":[x for x in time if int(x["swap"])]}
        if role!=IDEAL:
            groups["other"]=[x for x in subset if x["truth"] in TYPES[:4]]
            for key in (*TYPES[:4],"unclear"):
                groups[key]=[x for x in subset if x["truth"]==key]
        for label,selection in groups.items():
            stats,hits=closed(selection)
            out.append(dict(role=role,group=label,**stats))
            if label=="time":paired[role]=hits
    return out,paired


def decision(items):
    stats=[]
    paired={}
    single={}
    groups=keyed(items,("rank","history","receipt"))
    for name in HEADS:
        counts=Counter()
        hits=Counter()
        flips=0
        for (rank,h,t),pair in groups.items():
            a,b=pair[0],pair[1]
            check(int(a["target"])+int(b["target"])==1,"Clock switch did not flip the truth")
            successes=[int(int(x[name])==int(x["target"])) for x in (a,b)]
            counts[rank]+=int(all(successes))
            hits[rank]+=sum(successes)
            flips+=int(int(a[name])!=int(b[name]))
        paired[name]=dict(sorted(counts.items()))
        single[name]=dict(sorted(hits.items()))
        stats.append(dict(method=name,n=len(items),correct=sum(hits.values()),pairs=len(groups),
                          doubles=sum(counts.values()),flips=flips))
    return stats,paired,single


def pair_base(a,b,scale):
    check(a.keys()==b.keys() and len(a)==48,"Misaligned base scenes")
    d=[a[k]-b[k] for k in sorted(a)]
    total=len(a)*scale
    return dict(n=len(a),net=sum(d),total=total,delta=sum(d)/total,
                wins=sum(x>0 for x in d),ties=sum(x==0 for x in d),losses=sum(x<0 for x in d)),d


def compare(a,b,scale):
    import numpy as np
    base,d=pair_base(a,b,scale)
    indices=np.random.default_rng(DRAW_SEED).integers(0,len(d),(DRAWS,len(d)))
    points=np.asarray(d,dtype=np.int32)[indices].sum(1)/base["total"]
    return dict(**base,low=float(np.percentile(points,2.5)),high=float(np.percentile(points,97.5)))


def comparisons(physical,paired,single):
    return dict(physical={other:compare(physical["learned"],physical[other],8)
                          for other in ("nearest","uniform","reply_time",IDEAL)},
                choices={other:compare(paired["learned"],paired[other],4) for other in HEADS[1:]},
                individual={other:compare(single["learned"],single[other],8) for other in HEADS[1:]},
                offset_nearest={"paired":compare(paired["offset"],paired["nearest"],4),
                                "single":compare(single["offset"],single["nearest"],8)})


def verify_rows(rows,expected):
    check(len(rows)==len(expected),"Missing aggregate row")
    for a,b in zip(rows,expected):
        check(a=={k:str(x) for k,x in b.items()},"Aggregate count mismatch")


def validate(folder):
    record=read(folder/"verified.json")
    for name,sha in record["files"].items():
        check(Path(name).name==name and digest(folder/name)==sha,"Changed evidence")
    calls=unpack(folder/"calls.csv")
    ids={int(x["rank"]):x for x in calls}
    check(len(calls)==len(ids)==96 and set(ids)==set(range(96)),"Missing clock messages")
    check(Counter(x["truth"] for x in calls)==Counter(time=48,first=8,second=8,hold=8,cancel=8,unclear=16),
          "Message counts changed")
    branches=unpack(folder/"branches.csv.gz")
    check(len(branches)==4*1536+768,"Trajectory count")
    unique=set()
    for x in branches:
        rank=int(x["rank"])
        role=x["role"]
        check(role in ACTIVE or (role==IDEAL and x["truth"]=="time"),"Unregistered control arm")
        check(ids[rank]["truth"]==x["truth"],"Mismatched physical truth")
        key=(rank,role,int(x["history"]),int(x["swap"]),int(x["receipt"]),int(x["clock"]))
        check(key not in unique and key[2] in (1,2) and key[3] in (0,1) and key[4] in (2,4)
              and key[5] in (0,1),"Invalid branch key")
        unique.add(key)
        issued=x["issued"]
        available=int(x["available"])
        receipt=int(x["receipt"])
        stop=16 if available<0 else available
        check(len(issued)==16 and set(issued)<=set("01234"),"Bad command tape")
        check(receipt<=stop<=16 and set(issued[receipt:stop])<=set("0"),"Non-WAIT while pending")
        check((int(x["ok"])==-1)==(x["truth"]=="unclear"),"Ambiguity was scored")
    outcome,physical=summarize(branches)
    verify_rows(unpack(folder/"rates.csv"),outcome)
    check(sum(physical["uniform"].values())==0,"Uniform time completed an impossible pair")
    choices=unpack(folder/"choice.csv")
    check(len(choices)==384,"Choice test count")
    for row in choices:
        check(ids[int(row["rank"])]["truth"]=="time","Extra non-time choices")
        reference=int(row["receipt"])*50-1000
        def nearest(a,b,delta):
            return int(abs(int(a)-reference-delta)>abs(int(b)-reference-delta))
        a,b=row["ms0"],row["ms1"]
        check(nearest(row["onset0"],row["onset1"],0)==int(row["target"]),"Wrong label")
        check(nearest(a,b,0)==int(row["nearest"]),"Simple rule drift")
        check(nearest(a,b,record["offset_ms"])==int(row["offset"]),"Offset rule drift")
    measured,paired,single=decision(choices)
    verify_rows(unpack(folder/"heads.csv"),measured)
    verify=read(folder/"results.json")
    for key,table,scale in (("physical",physical,8),("choices",paired,4),("individual",single,8)):
        for ref,report in verify["contrasts"][key].items():
            expected,_=pair_base(table["learned"],table[ref],scale)
            check(all(report[k]==v for k,v in expected.items()),"Paired point or signs drift")
    for key,table,scale in (("paired",paired,4),("single",single,8)):
        expected,_=pair_base(table["offset"],table["nearest"],scale)
        check(all(verify["contrasts"]["offset_nearest"][key][k]==v for k,v in expected.items()),"Offset contrast")
    for name in ("uniform","no_clock"):
        check(sum(paired[name].values())==0 and sum(single[name].values())==192,"Clock-blind choice bound")
    print("Verified",len(calls),"messages,",len(branches),"trajectories,",len(choices),"time choices")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=Path("research/revision_evidence/clock"))
    validate(parser.parse_args().out)


if __name__=="__main__":
    main()
