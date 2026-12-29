"""Recheck the small L3 development table with the Python standard library."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import io
import json
import math
from pathlib import Path


OUT=Path(__file__).resolve().parents[2]/"research/revision_evidence/language_fast_dev"
ROLES=("wait","rule","learned","seed_a","seed_b","seed_c","oracle")


def report(folder=OUT):
    data=(folder/"development.csv.gz").read_bytes()
    audit=json.loads((folder/"design.json").read_text(encoding="utf8"))
    assert hashlib.sha256(data).hexdigest()==audit["sha256"]
    records=csv.DictReader(io.StringIO(gzip.decompress(data).decode("ascii")))
    totals=defaultdict(Counter)
    pairs=defaultdict(list)
    harmful=set()
    assignment={}
    seen=set()
    labels={"first":0,"second":1,"keep":0,"hold":2,"cancel":2,"unsure":2}
    for row in records:
        idx,role,label,r=int(row["sample"]),row["role"],row["label"],int(row["receipt"])
        side=int(row["side"])
        direction=labels[label]
        lag=math.ceil(float(row["delay_ms"])/50)
        assert 0<=idx<72 and role in ROLES and r in (2,4)
        assert (idx,role,r) not in seen
        seen.add((idx,role,r))
        assert assignment.setdefault(idx,(label,row["delay_ms"]))==(label,row["delay_ms"])
        assert int(row["activation"])==r+lag and int(row["oracle"])==direction
        assert side in (0,1,2) and int(row["terminals"])==0
        if role=="oracle":
            assert side==direction
        elif role=="wait":
            assert side==2
        n=int(row["success"])
        move=int(row["moves"])
        assert 0<=move<=4*lag and (side!=2 or move==0)
        c=totals[role]
        if r==2:
            if direction<2:
                c["right_direction"]+=int(side==direction)
                c["wrong_direction"]+=int(side<2 and side!=direction)
                c["missed_direction"]+=int(side==2)
            else:
                c[f"{label}_offered"]+=int(side!=2)
        if direction==2:
            c[f"{label}_moves"]+=move
            if move:
                harmful.add((role,label,idx))
        if label=="unsure":
            assert n==-1 and int(row["final_terminal"])==0
        else:
            assert 0<=n<=4
            pairs[idx,role].append(n)
            c["successful"]+=n
            c[f"tick_{r}"]+=n
            c["extra_actions"]+=int(row["extras"])
            c["wrong_drops"]+=int(row["wrong"])
            c["late"]+=int(row["late"])
            c["missing"]+=int(row["missing"])
    assert len(seen)==72*2*len(ROLES)
    assert Counter(x[0] for x in assignment.values())==Counter({label:12 for label in labels})
    for (_,role),pair in pairs.items():
        assert len(pair)==2
        totals[role]["eight_pass"]+=int(sum(pair)==8)
    for role,label,_ in harmful:
        totals[role][f"{label}_affected_messages"]+=1
    for role in ROLES:
        c=totals[role]
        assert c["extra_actions"]==c["hold_moves"]+c["cancel_moves"]
        print(role,json.dumps(c))
    return totals


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=OUT)
    report(parser.parse_args().out)


if __name__=="__main__":
    main()
