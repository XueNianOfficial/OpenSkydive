"""Offline fit of three T1 timestamp-only gates. Sealed examples are not accepted by this entry."""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import cross_entropy

from .clock_scene import make_clock_scene, time_target
from .language_run import CONTROL, sha
from .memory_robust import load_robust
from .time_gate import (
    ROOT, TRAINED, SEEDS, VERSION, VISUAL, GateNet, keep_streams, load_gate, relative_ms,
)


CANDIDATES=tuple((h,c) for h in (1,2) for c in (0,1))
SIZES={"train":240,"dev":32}
DESIGN="0cd1888e5d4d8dd8f42885a528776eef49d977a2153955e8262ee9153c669609"
SUPPLEMENT="188b2c4be3f0a55224599c7fc887d33c4165d14f62b5cda362b9c10c03d512fd"
SCENE="e4f50748591b1f4ef34e276fb7ffb7ce76f229b729f4d6f21e20290f0f602db2"


def training_contract():
    home=Path(__file__).resolve().parent
    assert sha(home/"clock_scene.py")==SCENE
    assert sha(ROOT/"research/REVISION_TIME_DESIGN.md")==DESIGN
    assert sha(ROOT/"research/REVISION_TIME_GATE_REGISTER.zh-CN.md")==SUPPLEMENT
    code=("time_gate.py","time_train.py","clock_scene.py","memory_episode.py","scenario.py",
          "memory_robust.py","memory_shared.py","memory.py")
    return dict(format=VERSION,model="full_aug",memory=sha(VISUAL),controller=sha(CONTROL),
                seeds=list(SEEDS),design=DESIGN,gate_design=SUPPLEMENT,
                updates=600,batch_size=128,learning_rate=.01,weight_decay=.01,
                source={k:sha(home/k) for k in code},sizes=SIZES)


def table(memory,split):
    if split not in SIZES:
        raise ValueError("Development or training only")
    records=[]
    for start in range(0,SIZES[split],8):
        scenes=[make_clock_scene(j,h,c,split) for j in range(start,start+8) for h,c in CANDIDATES]
        retained=keep_streams(memory,np.stack([s.frames for s in scenes]),np.stack([s.elapsed_ms for s in scenes]),
                              np.array([-int(s.times_ms[0]) for s in scenes]))
        for k in range(0,len(scenes),2):
            a,b=retained[k:k+2]
            assert np.array_equal(a.indices,b.indices) and np.array_equal(a.images,b.images)
            assert np.array_equal(a.uniform_ms(),b.uniform_ms())
            assert np.array_equal(scenes[k].frames,scenes[k+1].frames)
        for k,(scene,cache) in enumerate(zip(scenes,retained,strict=True)):
            assert np.array_equal(cache.stamps,scene.times_ms[cache.indices])
            complete=all(idx in event for idx,event in zip(cache.indices,scene.evidence,strict=True))
            first=int(scene.times_ms[scene.evidence[0][0]])
            second=int(scene.times_ms[scene.evidence[1][0]])
            for receipt in (2,4):
                records.append(dict(stamps=cache.stamps.tolist(),uniform=cache.uniform_ms().tolist(),
                                    receipt=receipt,truth=time_target(scene,receipt),complete=int(complete),
                                    begins=[first,second]))
    # Only the first two return values enter the fit.
    x=np.stack([relative_ms(row["stamps"],row["receipt"]) for row in records])
    y=np.array([row["truth"] for row in records],dtype=np.int64)
    assert x.shape==(SIZES[split]*8,2)
    assert np.all(y.reshape(-1,2,2).sum(1)==1)
    return x,y,records


def fit(x,y,out):
    train_x=torch.tensor(x/1000,dtype=torch.float32)
    train_y=torch.tensor(y,dtype=torch.long)
    reports={}
    for seed in SEEDS:
        torch.manual_seed(seed)
        model=GateNet()
        optimizer=torch.optim.AdamW(model.parameters(),lr=.01,weight_decay=.01)
        for _ in range(600):
            sample=torch.randint(len(x),(128,))
            loss=cross_entropy(model(train_x[sample]),train_y[sample])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            scores=model(train_x)
            stats=dict(parameters=sum(p.numel() for p in model.parameters()),
                       training_ce=cross_entropy(scores,train_y).item(),
                       training_hits=(scores.argmax(-1)==train_y).sum().item())
        dest=out/f"{seed}.pt"
        torch.save(dict(format=VERSION,seed=seed,weights=model.state_dict()),dest)
        stats["sha256"]=sha(dest)
        reports[seed]=stats
    return reports


def diagnostics(gate,x,y,records,folder):
    uniform=np.stack([relative_ms(row["uniform"],row["receipt"]) for row in records])
    votes=gate.votes(x)
    preds={"learned":votes.mean(1).argmax(-1),"nearest":np.abs(x).argmin(-1),
           "uniform":gate.votes(uniform).mean(1).argmax(-1),
           "no_clock":gate.votes(np.zeros_like(x)).mean(1).argmax(-1)}
    for j,s in enumerate(SEEDS):
        preds[f"seed_{s}"]=votes[:,j].argmax(-1)
    totals={}
    for method,decision in preds.items():
        assert decision.shape==y.shape
        hit=(decision==y).reshape(-1,2,2)
        totals[method]=dict(hits=int(hit.sum()),double=int(hit.all(1).sum()),
                            changed=int((decision.reshape(-1,2,2)[:,0]!=decision.reshape(-1,2,2)[:,1]).sum()))
    assert totals["uniform"]["changed"]==totals["no_clock"]["changed"]==0
    dst=io.StringIO()
    csvout=csv.writer(dst,lineterminator="\n")
    csvout.writerow(["scene","history","clock","receipt","stamp0","stamp1","start0","start1",
                     "complete","truth",*preds])
    for i,r in enumerate(records):
        h,c=CANDIDATES[(i//2)%4]
        csvout.writerow([i//8,h,c,r["receipt"],*r["stamps"],*r["begins"],r["complete"],r["truth"],
                         *(v[i] for v in preds.values())])
    summary=folder/"dev.csv.gz"
    summary.write_bytes(gzip.compress(dst.getvalue().encode("ascii"),mtime=0))
    return dict(total=len(records),both_events=sum(r["complete"] for r in records),
                pairs=len(records)//2,choices=totals,sha256=sha(summary))


def run(path):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    spec=training_contract()
    path.mkdir(parents=True,exist_ok=False)
    lock=path/"train-lock.json"
    lock.write_text(json.dumps(spec,indent=2)+"\n",encoding="utf8")
    memory=load_robust(VISUAL,"full_aug")
    x,y,rows=table(memory,"train")
    inputs=hashlib.sha256(x.tobytes()+y.tobytes()).hexdigest()
    trained=fit(x,y,path)
    gate=load_gate(path)
    dev=diagnostics(gate,*table(memory,"dev"),path)
    report=dict(lock=sha(lock),data=inputs,rows=len(rows),models=trained,dev=dev)
    (path/"training.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")
    print(json.dumps(report))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=TRAINED)
    run(p.parse_args().out)


if __name__=="__main__":
    main()
