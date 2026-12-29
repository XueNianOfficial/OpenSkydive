"""Fit four independent memory models on the training split only."""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import torch
from torch.nn import functional as F

from .memory import ARMS, FORMAT, FrameModel, SEEDS, SHAPE
from .scenario import T, counterfactual_matrix, make_prefix

TRAIN_SCENES, BATCH, STEPS = 240, 6, 400
PAIRS = np.triu_indices(T,1)
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/"artifacts"/"memory"
SOURCES = ("research/REVISION_MEMORY_TRAIN_PLAN.md", *(
    "openskydive/revision_memory/"+name for name in
    ("scenario.py","benchmark.py","memory.py","train_memory.py")))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path,data):
    with path.open("x",encoding="utf-8") as f:
        json.dump(data,f,sort_keys=True,indent=2,allow_nan=False)
        f.write("\n")


def teacher_targets(matrix):
    """Projection for an off-diagonal symmetric least-squares fit, then row normalization."""
    v=np.array(matrix,dtype=np.float64)
    n=len(v)
    assert v.shape==(n,n) and n>2 and np.allclose(v,v.T) and np.isfinite(v).all()
    np.fill_diagonal(v,0)
    row=v.sum(axis=1)/(n-1)
    mean=row.mean()
    u=mean/2+(row-mean)*(n-1)/(n-2)
    i,j=np.triu_indices(n,1)
    proxy=v[i,j]
    approximate=u[i]+u[j]
    residual=proxy-approximate
    ties=np.isclose(approximate,approximate.max(),atol=1e-10,rtol=0)
    optimal=proxy==proxy.max()
    def norm(x):
        span=np.ptp(x)
        return ((x-x.min())/span).astype(np.float32) if span>0 else np.zeros_like(x,np.float32)
    return norm(row),norm(proxy),dict(max_residual=float(np.abs(residual).max()),
        mse=float((residual**2).mean()),optimal_pairs=int(optimal.sum()),
        projected_ties=int(ties.sum()),first_tie_optimal=int(optimal[np.flatnonzero(ties)[0]]),
        ties_including_bad=int(np.any(ties&~optimal)),
        best=float(proxy.max()),worst=float(proxy.min()))


def bank(repeat):
    n=TRAIN_SCENES*4
    frames=np.empty((n,T,*SHAPE),np.uint8)
    current=np.empty((n,*SHAPE),np.uint8)
    side=np.full((n,T),-1,np.int64)
    potentials=np.empty((n,T),np.float32)
    values=np.empty((n,len(PAIRS[0])),np.float32)
    stats=[]
    for k in range(n):
        p=make_prefix(k//4,k%4,split="train",repeat=repeat)
        assert p.split=="train"
        frames[k],current[k]=p.frames,p.current
        for indices,label in zip(p.evidence,p.sides):
            side[k,list(indices)]=label
        potentials[k],values[k],record=teacher_targets(counterfactual_matrix(p))
        stats.append(record)
    expected=(side>=0)
    assert np.all(current.reshape(-1,4,*SHAPE)==current[::4,None])
    labels=dict(prefixes=n,anchors=TRAIN_SCENES,pairs_per_prefix=len(PAIRS[0]),
        row_label_exact=int(np.all(np.isclose(potentials,expected),axis=1).sum()),
        maximum_projection_error=max(r["max_residual"] for r in stats),
        rms_projection_error=float(np.sqrt(np.mean([r["mse"] for r in stats]))),
        primary_pairs=sum(r["optimal_pairs"] for r in stats),ties=sum(r["projected_ties"] for r in stats),
        ties_including_bad=sum(r["ties_including_bad"] for r in stats),
        first_tie_optimal=sum(r["first_tie_optimal"] for r in stats),
        best=float(np.mean([r["best"] for r in stats])),worst=float(np.mean([r["worst"] for r in stats])))
    return tuple(torch.from_numpy(a) for a in (frames,current,side,potentials,values)),labels


def balanced(logits,y):
    return 0.5*((F.softplus(-logits)*y).sum()/y.sum().clamp_min(1)
               +(F.softplus(logits)*(1-y)).sum()/(1-y).sum().clamp_min(1))


def pair_loss(logits,y,left,right):
    pos=(F.softplus(-logits)*y).sum()/y.sum().clamp_min(1)
    neg=F.softplus(logits)
    dup=(1-y)*left*right
    other=(1-y)-dup
    basic=(neg*other).sum()/other.sum().clamp_min(1)
    duplicate=(neg*dup).sum()/dup.sum().clamp_min(1)
    missing=torch.where(dup.sum()>0,(duplicate+basic)*0.5,basic)
    return (pos+missing)*0.5


def objective(net,method,batch,ij):
    frames,current,side,potential,values=batch
    z=net.encode(frames)
    if method=="direct":
        y=net.single(z).squeeze(-1)
        d=net.directions(z,net.encode(current))
        return balanced(y,(side>=0).float())+F.cross_entropy(d.flatten(0,1),side.flatten(),ignore_index=-1)
    loss=z.new_zeros(())
    if method in ("joint","additive"):
        loss=balanced(net.single(z).squeeze(-1),potential)
    if method in ("joint","pair"):
        i,j=ij
        prediction=net.pair_logits(z.index_select(1,i),z.index_select(1,j))
        loss=loss+pair_loss(prediction,values,potential.index_select(1,i),potential.index_select(1,j))
    return loss


def sample_gpu():
    args=["nvidia-smi","--id=0","--format=csv,noheader,nounits"]
    def ask(query):
        return subprocess.check_output(args+[query],text=True,timeout=12).strip()
    free,load=map(int,ask("--query-gpu=memory.free,utilization.gpu").split(","))
    users=ask("--query-compute-apps=pid").splitlines()
    return dict(free_mib=free,busy_pct=load,other_pids=sum(s.strip().isdigit()
                and int(s.strip())!=os.getpid() for s in users))


def monitor(event,device):
    if device!="cuda":return
    info=sample_gpu()
    if torch.cuda.is_initialized():
        info.update(reserved_mib=round(torch.cuda.max_memory_reserved()/2**20,2),
                    allocated_mib=round(torch.cuda.max_memory_allocated()/2**20,2))
    with (OUT/"load.jsonl").open("a",encoding="utf-8") as f:
        f.write(json.dumps(dict(event=event,**info))+"\n")
    if event.startswith("before"):
        if info["free_mib"]<16384 or info["busy_pct"]>30:
            raise RuntimeError("GPU busy before training")
    elif info["free_mib"]<10240 or info.get("reserved_mib",0)>6144:
        raise RuntimeError("GPU headroom insufficient")


def fit(data,seed,device,variant):
    torch.manual_seed(seed)
    start=FrameModel()
    nets={m:deepcopy(start).to(device) for m in ARMS}
    optim={m:torch.optim.AdamW(net.parameters(),lr=.0025,weight_decay=.001,foreach=False)
           for m,net in nets.items()}
    gen=torch.Generator().manual_seed(seed+501)
    order=torch.randint(TRAIN_SCENES,(STEPS,BATCH),generator=gen)
    rows=(4*order[:,:,None]+torch.arange(4)).reshape(STEPS,-1)
    order_hash=hashlib.sha256(rows.numpy().tobytes()).hexdigest()
    rows=rows.to(device)
    ij=tuple(torch.tensor(x,device=device) for x in PAIRS)
    log=[]
    for step in range(STEPS):
        batch=tuple(v.index_select(0,rows[step]) for v in data)
        stats=[]
        for method,net in nets.items():
            opt=optim[method]
            opt.zero_grad(set_to_none=True)
            loss=objective(net,method,batch,ij)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.0)
            opt.step()
            stats.append(loss.detach())
        log.append(torch.stack(stats))
        if (step+1)%100==0:
            block=torch.stack(log[-100:]).mean(0).cpu().tolist()
            assert all(np.isfinite(v) for v in block)
            print(variant,seed,step+1,[round(x,5) for x in block],flush=True)
            monitor(f"{variant}-{seed}-{step+1}",device)
    values=torch.stack(log).cpu().numpy()
    snapshots={m:{k:v.detach().cpu() for k,v in net.state_dict().items()} for m,net in nets.items()}
    assert all(torch.isfinite(x).all() for state in snapshots.values() for x in state.values())
    out=OUT/variant
    file=out/f"{seed}.pt"
    checkpoint=dict(format=FORMAT,seed=seed,variant=variant,steps=STEPS,nets=snapshots)
    with file.open("xb") as f:torch.save(checkpoint,f)
    metadata=dict(weights=sha(file),format=FORMAT,seed=seed,variant=variant,batch_order=order_hash,
                  parameters_each=sum(v.numel() for v in start.parameters()),
                  trained_parameters={m:sum(v.numel() for v in net.parameters() if v.grad is not None)
                                      for m,net in nets.items()},
                  method_order=ARMS,initial_20=values[:20].mean(0).tolist(),last_20=values[-20:].mean(0).tolist(),
                  loss_every_20=values.reshape(-1,20,len(ARMS)).mean(1).tolist())
    dump(file.with_suffix(".json"),metadata)
    return metadata["weights"]


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--device",choices=["cpu","cuda"],required=True)
    parser.add_argument("--resume",action="store_true",help="Continue completed seeds without touching their weights")
    args=parser.parse_args()
    assert __debug__
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
    torch.use_deterministic_algorithms(True)
    OUT.mkdir(parents=True,exist_ok=True)
    lock=dict(source={f:sha(ROOT/f) for f in SOURCES},seeds=list(SEEDS),arm_order=list(ARMS),steps=STEPS,
              training_scenes=TRAIN_SCENES,batch_scenes=BATCH,device=args.device,torch=str(torch.__version__))
    if args.resume:
        assert json.loads((OUT/"lock.json").read_text(encoding="utf-8"))==lock
    else:
        dump(OUT/"lock.json",lock)
    for k in range(3):monitor("before-"+str(k),args.device)
    if args.device=="cuda":
        assert "5090" in torch.cuda.get_device_name(0)
        torch.cuda.set_per_process_memory_fraction(6*2**30/torch.cuda.get_device_properties(0).total_memory,0)
    started=time.monotonic()
    manifest={}
    for variant in ("single","repeat"):
        out=OUT/variant
        out.mkdir(exist_ok=args.resume)
        data,report=bank(variant=="repeat")
        teacher=out/"supervision.json"
        if teacher.exists():assert json.loads(teacher.read_bytes())==report
        else:dump(teacher,report)
        print("proxy check",variant,report,flush=True)
        data=tuple(a.to(args.device) for a in data)
        for s in SEEDS:
            tag=f"{variant}/{s}.pt"
            check=out/f"{s}.json"
            if args.resume and check.exists():
                manifest[tag]=json.loads(check.read_bytes())["weights"]
                assert sha(OUT/tag)==manifest[tag]
                continue
            manifest[tag]=fit(data,s,args.device,variant)
            print("finished",tag,"elapsed seconds",round(time.monotonic()-started,1),flush=True)
        del data
        if args.device=="cuda":torch.cuda.empty_cache()
    monitor("done",args.device)
    assert all(sha(ROOT/k)==h for k,h in lock["source"].items())
    dump(OUT/"trained.json",dict(lock=sha(OUT/"lock.json"),weights=manifest))

if __name__=="__main__":
    main()
