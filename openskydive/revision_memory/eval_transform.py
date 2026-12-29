"""Paired appearance experiment. A transformed camera never changes editor state or effects."""
from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

from openskydive.revision_memory.benchmark import PixelController, visible_indices
from openskydive.revision_memory.control import load_controller
from openskydive.revision_memory.memory_episode import make_episode
from openskydive.revision_memory.memory_shared import load_shared
from openskydive.revision_memory.run_eval import (Block, JUDGE, NONE, Reading, alignment, check, dump,
                                                  entry, group_stats, replay, result_tuple, sha, write_rows)
from openskydive.revision_memory.scenario import (HORIZON, TICK_MS, Episode, make_prefix, read_cached,
                                                  visible_token)


ROOT=Path("openskydive/revision_memory")
LOG=Path("research/REVISION_EVAL_TRANSFORM.zh-CN.md")
BUNDLES=((49201,59301,731229),(49202,59302,731230),(49203,59303,731231))
READERS=("original","flat","flat_aug","relative","relative_aug")
MODES=("base","move","tone","both","horizontal","vertical")
ROUTES=("relative_aug_camera","flat_aug_camera","relative_aug_base","flat_aug_base","exact_camera")
COLS=np.array([87,90,88],dtype=np.int16).reshape(3,1,1)
BIAS=np.array([17,10,15],dtype=np.int16).reshape(3,1,1)
BATCH=96
BOOT=29122026
N=48
START=50000


def weights(bundle):
    m,r,c=bundle
    return (Path(f"artifacts/memory/mixed/{m}.pt"), Path(f"artifacts/memory/readers/{r}.pt"),
            Path(f"artifacts/control/locked_{c}/full.pt"))


def manifest():
    sources=("eval_transform.py","memory_shared.py","memory.py","memory_episode.py","memory_reader.py",
             "scenario.py","benchmark.py","control.py","control_double.py","run_eval.py")
    training=Path("artifacts/memory/readers")
    mixed=Path("artifacts/memory/mixed")
    dev=json.loads((training/"dev.json").read_text(encoding="utf-8"))
    for tag,base in (("m2",mixed),("m3",training)):
        check(sha(base/"trained.json")==dev[tag],"Mismatched development checkpoint")
        locked=json.loads((base/"trained.json").read_text(encoding="utf-8"))
        check(sha(base/"lock.json")==locked["lock"],"Training lock")
        for key,digest in locked["weights"].items():
            check(sha(base/key)==digest,"Memory or reader checkpoint changed")
    files=[ROOT/name for name in sources]+[LOG,training/"lock.json",training/"dev.json",training/"trained.json",
                                          mixed/"trained.json",mixed/"lock.json",
                                          ROOT/"memory_fit_reader.py",ROOT/"memory_dev_reader.py",
                                          Path("research/REVISION_MEMORY_TRAIN_READER_PLAN.md")]
    for bundle in BUNDLES:
        files.extend(weights(bundle))
    return dict(files={f.as_posix():sha(f) for f in files},
                settings=dict(bundles=list(map(list,BUNDLES)),readers=list(READERS),modes=list(MODES),
                              routes=list(ROUTES),bootstrap=BOOT,n=N,start=START,batch=BATCH),
                device="cpu",threads=torch.get_num_threads(),python=sys.version.split()[0],
                numpy=str(np.__version__),torch=str(torch.__version__))


def sign(p):
    return 1 if p.layout.x>40 or (p.layout.x==40 and p.seed%2==0) else -1


def render(images,directions,mode):
    """Shift only background pixels out of view. Keep dimensions and uint8 RGB unchanged."""
    check(mode in MODES,"Unknown camera")
    check(images.ndim==4 and images.shape[1:]==(3,48,80) and images.dtype==np.uint8,"Unexpected RGB shape")
    if mode=="base":return images
    result=images
    if mode in ("move","both","horizontal"):
        directions=np.asarray(directions)
        check(directions.shape==(len(images),) and (np.abs(directions)==1).all(),"Missing camera calibration")
        result=np.empty_like(images)
        for side in (-1,1):
            take=directions==side
            raw=images[take]
            if side>0:
                result[take,:,:,3:]=raw[...,:-3]
                result[take,:,:,:3]=raw[...,:1]
            else:
                result[take,:,:,:-3]=raw[...,3:]
                result[take,:,:,-3:]=raw[...,-1:]
    if mode in ("move","both","vertical"):
        moved=np.empty_like(result)
        moved[:,:,:-2,:]=result[:,:,2:,:]
        moved[:,:,-2:,:]=images[:,:,-1:,-1:]
        result=moved
    if mode in ("tone","both"):
        result=((result.astype(np.int16)*COLS+50)//100+BIAS).astype(np.uint8)
    return result


def no_clipping(images,direction):
    # Original two top rows are header background. Three removed columns contain
    # only the two flat backgrounds, no objects, cursors, indicators or annotations.
    side=slice(-3,None) if direction==1 else slice(None,3)
    check((images[:,:,:2,:]==images[:,:,:1,:1]).all(),"Clipped top payload")
    check((images[:,:,:,side]==images[:,:,:,:1]).all(),"Clipped lateral payload")


def common_worlds(split,first,n):
    raw=[make_episode(first+s,h,split) for s in range(n) for h in range(4)]
    # alignment() uses only the order index; the original seed remains private.
    alignment([replace(p,seed=i//4) for i,p in enumerate(raw)])
    for p in raw:
        no_clipping(p.frames,sign(p))
    for p in raw[::4]:
        for exchange in (False,True):
            for permission in (False,True):
                e=Episode(p,0,exchange)
                e.t=p.gate_tick if permission else p.swap_tick
                screens=[]
                for x in range(-5,6):
                    e.offset=x
                    screens.append(e.rgb())
                    e.held=False
                    for where in (None,0,1):
                        e.location=where
                        screens.append(e.rgb())
                    e.location=None
                    e.held=True
                rgbs=np.stack(screens)
                no_clipping(rgbs,sign(p))
                shown=render(rgbs,np.full(len(rgbs),sign(p)),"both")
                for before,after in zip(rgbs,shown):
                    left=PixelController._left(before)
                    check(left is not None and left==PixelController._left(after),"Unreadable identity chip")
                green=(shown[:,0,4,40]<90)&(shown[:,1,4,40]>200)
                check((green==permission).all(),"Unreadable gate")
    return raw


def worlds(raw,mode):
    ps=[]
    for p in raw:
        d=sign(p)
        frames=render(p.frames,np.full(len(p.frames),d),mode)
        current=render(p.current[None],np.asarray([d]),mode)[0]
        transformed=replace(p,frames=frames,current=current)
        observed=visible_indices(frames,p.elapsed_ms)
        check(tuple(observed)==p.cue_indices and read_cached(frames[observed])==p.sides,
              "Raster reference cannot read transformed evidence")
        for t,image in enumerate(frames):
            expected=next((p.sides[j] for j,ticks in enumerate(p.evidence) if t in ticks),None)
            v=visible_token(image)
            check((None if v is None else v[0])==expected,"Spurious/missing transformed cue")
        ps.append(transformed)
    for i,p in enumerate(ps):
        check(np.array_equal(p.current,ps[i-i%4].current),"Fork drift")
        for q in range(2):
            other=ps[i^(2>>q)]
            change=np.flatnonzero((p.frames!=other.frames).any((1,2,3)))
            check(tuple(change)==p.evidence[q],"History content outside designated events changed")
    return ps


def overlap(raw,dev):
    current={hashlib.sha256(p.frames).digest() for p in raw}
    check(len(current)==len(raw),"Repeated complete RGB streams")
    if dev:return {"current":len(current)}
    prior=set()
    for domain,n in (("train",240),("dev",32),("regular",48),("contact",48),("long",48),
                     ("rate",48),("style",48),("late",48)):
        for s in range(n):
            for h in range(4):
                prior.add(hashlib.sha256(make_episode(s,h,domain).frames).digest())
    for repeat in (False,True):
        for domain,n in (("train",240),("dev",32),("test",48),("shift_time",48),("shift_style",48),("shift",48)):
            for s in range(n):
                for h in range(4):
                    prior.add(hashlib.sha256(make_prefix(s,h,domain,repeat=repeat).frames).digest())
    for s in range(1000,1092):
        for h in (1,2):
            prior.add(hashlib.sha256(make_prefix(s,h,"dev").frames).digest())
    check(not current&prior,"Overlapping full RGB histories with previous stages")
    layouts={make_episode(i,0,"train").layout for i in range(240)}
    used={p.layout for p in raw}
    return dict(current=len(current),unique_prior=len(prior),overlap=0,layouts=len(used),
                layouts_in_training=len(layouts&used),
                rgb_sha=hashlib.sha256(b"".join(sorted(current))).hexdigest())


def shared_cache(memory,ps):
    writer=memory.new_writer("learned",len(ps))
    clock=np.stack([p.elapsed_ms for p in ps])
    for t in range(clock.shape[1]):
        writer.push(np.stack([p.frames[t] for p in ps]),clock[:,t].copy())
    frames,stamps,idx=writer.snapshot()
    check(np.array_equal(frames,np.stack([p.frames[k] for p,k in zip(ps,idx)])),"Changed selected RGB")
    check(np.array_equal(stamps,np.take_along_axis(clock,idx,axis=1)),"Changed cached times")
    check(writer.state_bytes()==23088*len(ps),"Persistent cache budget")
    index_changed=0
    for i in range(4):
        k=memory.select(ps[i].frames,clock[i],"learned")
        index_changed+=int(not np.array_equal(k,idx[i]))
    return idx,index_changed


def readout(reader,ps,idx):
    truth=np.array([p.sides for p in ps])
    cache=np.stack([p.frames[k] for p,k in zip(ps,idx)])
    clock=np.stack([p.times_ms[k] for p,k in zip(ps,idx)])
    fork=np.stack([p.current for p in ps])
    logits=reader.batch_read(cache,clock,fork)
    check(logits.shape==(len(ps),2,2) and np.isfinite(logits).all(),"Bad direction scores")
    for i in range(4):
        single=reader.read(cache[i],clock[i],fork[i])
        check(np.array_equal(single.argmax(-1),logits[i].argmax(-1)),"Single/batch discrete direction changed")
    covered=np.array([[any(x in k for x in event) for event in p.evidence] for p,k in zip(ps,idx)])
    return Reading(idx,logits,covered,logits.argmax(-1)==truth,23088)


def path_batch(controller,raw,mode,reading):
    """Independently rerun each action stream with an optional camera intervention."""
    count=len(raw)*8
    block=Block(np.zeros((count,HORIZON),np.uint8),np.zeros((count,HORIZON),np.uint8),
                np.empty((count,len(JUDGE)),np.int16),np.ones(count,bool),np.zeros(count,bool))
    for begin in range(0,count,BATCH):
        rows=range(begin,min(count,begin+BATCH))
        envs,logits,requests,dirs=[],[],[],[]
        for i in rows:
            s,x,h,q=entry(i)
            p=raw[4*s+h]
            envs.append(Episode(p,q,x))
            requests.append(q)
            logits.append(reading.logits[4*s+h])
            dirs.append(sign(p))
        agent=controller.batch_from_logits(np.asarray(logits),np.asarray(requests))
        previous=np.zeros(len(rows),np.int64)
        for t in range(HORIZON):
            raw_screens=np.stack([e.rgb() for e in envs])
            camera=render(raw_screens,dirs,mode)
            previous=agent(camera,np.full(len(rows),t*TICK_MS),previous)
            block.actions[rows,t]=previous
            block.proposals[rows,t]=agent.last_proposal
            for e,cmd in zip(envs,previous):
                e.advance(cmd)
        for i,e in zip(rows,envs):
            block.scores[i]=result_tuple(e.finish())
    for stream in (block.actions,block.proposals):
        steps=stream.reshape(-1,2,4,4,HORIZON)
        for i,p in enumerate(raw[::4]):
            n=p.swap_tick
            check(np.array_equal(steps[i,0,:,:,:n],steps[i,1,:,:,:n]),"Saw an unobserved swap")
    for i in (0,5,18,31):
        s,x,h,q=entry(i)
        p=raw[4*s+h]
        single=controller.from_logits(reading.logits[4*s+h],q)
        e=Episode(p,q,x)
        last=0
        for t in range(HORIZON):
            last=single(render(e.rgb()[None],[sign(p)],mode)[0],t*TICK_MS,last)
            e.advance(last)
            check(last==block.actions[i,t] and single.last_proposal==block.proposals[i,t],
                  "Scalar control diverged")
        check(np.array_equal(result_tuple(e.finish()),block.scores[i]),"Divergent scalar settlement")
        block.scalar+=1
    return block


def read_metrics(reading):
    match=reading.correct.all(1)
    cover=reading.covers.all(1)
    return dict(histories=len(match),covered=int(cover.sum()),both=int(match.sum()),
                without_evidence=int((match&~cover).sum()),all4=int(match.reshape(-1,4).all(1).sum()),
                scenes=len(match)//4,by_scene=match.reshape(-1,4).all(1).astype(int).tolist(),
                first=int(reading.correct[:,0].sum()),second=int(reading.correct[:,1].sum()))


def run_case(out,raw,ps,mode,bundle):
    from openskydive.revision_memory.memory_reader import load_reader
    folder=out/mode/str(bundle[1])
    folder.mkdir(parents=True)
    wt,reader_file,motor=weights(bundle)
    memory=load_shared(wt)
    idx,index_changed=shared_cache(memory,ps)
    truth_idx=np.asarray([p.cue_indices for p in ps])
    cached={}
    summary=dict(scalar_index_changes=index_changed,reads={},actions={})
    for model in READERS:
        network=memory if model=="original" else load_reader(reader_file,model,device="cpu")
        for track,indices in (("online",idx),("privileged",truth_idx)):
            reading=readout(network,ps,indices)
            label=track+"_"+model
            stats=read_metrics(reading)
            if track=="online":
                cached[model]=reading
            else:
                check(stats["covered"]==len(ps),"Missing privileged cues")
            file=folder/(label+".npz")
            np.savez_compressed(file,indices=reading.indices,logits=reading.logits,
                                covered=reading.covers,correct=reading.correct)
            summary["reads"][label]={**stats,"sha256":sha(file)}
    if mode in MODES[:4]:
        exact=np.eye(2,dtype=np.float32)[np.array([p.sides for p in raw])]
        diagnostic=Reading(truth_idx,exact,np.ones((len(ps),2),bool),np.ones((len(ps),2),bool),0)
        controller=load_controller(motor,device="cpu")
        block_cache={}
        for route in ROUTES:
            model,view=route.rsplit("_",1)
            reading=diagnostic if model=="exact" else cached[model]
            block=path_batch(controller,raw,mode if view=="camera" else "base",reading)
            if mode=="base" and view=="base":
                check(np.array_equal(block.actions,block_cache[model]),"A null intervention changed actions")
            block_cache[model]=block.actions
            summary_row=group_stats(block)
            strict=block.field("success").reshape(-1,2,4,4).all((2,3))
            heads=reading.correct.reshape(-1,4,2).all((1,2))
            check(np.array_equal(strict.sum(1),summary_row["per_scene"]),"Closure evidence mismatch")
            file=folder/(route+".npz")
            np.savez_compressed(file,actions=block.actions,proposals=block.proposals,
                                logits=reading.logits,ledger=block.scores)
            summary["actions"][route]=dict(**summary_row,sha256=sha(file),
                                             read_ok_action_fail=int((heads[:,None]&~strict).sum()),
                                             read_bad_action_ok=int((~heads[:,None]&strict).sum()))
    dump(folder/"result.json",summary)
    print(mode,bundle[1],"read",len(summary["reads"]),"controlled",len(summary["actions"]),flush=True)
    return summary


def difference(a,b,scale):
    delta=(np.asarray(a,np.int32)-np.asarray(b,np.int32)).sum(0)
    denom=scale*len(a)*len(delta)
    draws=np.random.default_rng(BOOT).integers(0,len(delta),(2000,len(delta)))
    lower,upper=np.percentile(delta[draws].sum(1)/denom,[2.5,97.5])
    return dict(net=int(delta.sum()),base=denom,delta=float(delta.sum()/denom),lower=lower,upper=upper,
                wins=int((delta>0).sum()),ties=int((delta==0).sum()),losses=int((delta<0).sum()))


def summarize(out):
    reads=[]
    commands=[]
    paired=[]
    for domain in MODES:
        results=[]
        for m,r,c in BUNDLES:
            data=json.loads((out/domain/str(r)/"result.json").read_text(encoding="utf-8"))
            results.append(data)
            for method,info in data["reads"].items():
                reads.append(dict(domain=domain,writer=m,reader=r,method=method,
                                  scalar_index_changes=data["scalar_index_changes"],
                                  **{k:v for k,v in info.items() if type(v) is int}))
            for method,info in data["actions"].items():
                commands.append(dict(domain=domain,writer=m,reader=r,motor=c,method=method,
                                     **{k:v for k,v in info.items() if type(v) is int}))
        for track in ("online","privileged"):
            for lhs,rhs in (("relative_aug","flat_aug"),("relative","flat"),("flat_aug","flat"),
                            ("relative_aug","relative"),("relative_aug","original"),("relative","original")):
                a,b=([d["reads"][track+"_"+key]["by_scene"] for d in results] for key in (lhs,rhs))
                paired.append(dict(domain=domain,track=track,left=lhs,right=rhs,**difference(a,b,1)))
        if domain in MODES[:4]:
            for i,j in ((0,1),(2,3),(0,2),(1,3),(4,0),(4,1)):
                left,right=ROUTES[i],ROUTES[j]
                a,b=([d["actions"][key]["per_scene"] for d in results] for key in (left,right))
                paired.append(dict(domain=domain,track="action",left=left,right=right,**difference(a,b,2)))
    write_rows(out/"read.csv",reads)
    write_rows(out/"control.csv",commands)
    write_rows(out/"paired.csv",paired)
    return sum(v["histories"] for v in reads),sum(v["episodes"] for v in commands)


def verify(out):
    record=json.loads((out/"run.json").read_text(encoding="utf-8"))
    check(record["manifest"]["files"]==manifest()["files"],"Changed source or weights")
    raw=common_worlds(record["split"],record["first"],record["n"])
    labels=np.asarray([p.sides for p in raw])
    streams=trials=0
    for mode in MODES:
        for _,seed,_ in BUNDLES:
            folder=out/mode/str(seed)
            result=json.loads((folder/"result.json").read_text(encoding="utf-8"))
            check(len(result["reads"])==10 and len(result["actions"])==(5 if mode in MODES[:4] else 0),
                  "Missing arm")
            indices={}
            scores={}
            for name,values in result["reads"].items():
                f=folder/(name+".npz")
                check(sha(f)==values["sha256"],"Readout checksum")
                with np.load(f,allow_pickle=False) as file:
                    k=file["indices"]
                    logits=file["logits"]
                    track,model=name.split("_",1)
                    indices.setdefault(track,k)
                    check(np.array_equal(k,indices[track]),"Readers received different cached frames")
                    if track=="online":
                        scores[model]=logits
                    else:
                        check(np.array_equal(k,np.asarray([p.cue_indices for p in raw])),"Wrong oracle indices")
                    cov=np.asarray([[any(i in x for i in event) for event in p.evidence] for p,x in zip(raw,k)])
                    observed=Reading(k,logits,cov,logits.argmax(-1)==labels,23088)
                    recomputed=read_metrics(observed)
                    check(all(recomputed[key]==values[key] for key in recomputed),"Read accuracy mismatch")
                    streams+=len(raw)
            scores["exact"]=np.eye(2,dtype=np.float32)[labels]
            for name,values in result["actions"].items():
                f=folder/(name+".npz")
                check(sha(f)==values["sha256"],"Action checksum")
                with np.load(f,allow_pickle=False) as file:
                    method=name.rsplit("_",1)[0]
                    check(np.array_equal(file["logits"],scores[method]),"Readout substitution")
                    ledger=file["ledger"]
                    a=file["actions"]
                    check(len(a)==len(raw)*8,"Lost branch")
                    for i,commands in enumerate(a):
                        s,x,h,q=entry(i)
                        check(np.array_equal(replay(raw[4*s+h],q,x,commands),ledger[i]),"Ledger drift")
                        trials+=1
                    ok=ledger[:,JUDGE.index("success")].reshape(-1,2,4,4)
                    check(int(ok.sum())==values["passed"] and int(ok.all((2,3)).sum())==values["sixteen"],
                          "Incorrect physical result")
    check(streams==record["streams"] and trials==record["branches"],"Denominator changed")
    print("Verified",streams,"reading cases and",trials,"executed branches")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("dev","lock","heldout","check"))
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--lock",type=Path)
    args=parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(BOOT)
    out=args.out
    if args.mode=="check":
        verify(out)
        return
    if out.exists():parser.error("Preserve prior evidence and use a fresh path")
    base=manifest()
    if args.mode=="lock":
        out.parent.mkdir(parents=True,exist_ok=True)
        dump(out,base)
        print("lock",sha(out))
        return
    dev=args.mode=="dev"
    if not dev:
        check(args.lock is not None and json.loads(args.lock.read_text(encoding="utf-8"))==base,"Missing or invalid lock")
    split,first,n=("dev",0,4) if dev else ("regular",START,N)
    out.mkdir(parents=True)
    state=dict(manifest=base,n=n,split=split,first=first,ledger_fields=JUDGE,missing=NONE)
    dump(out/"start.json",state)
    try:
        raw=common_worlds(split,first,n)
        state["input"]=overlap(raw,dev)
        dump(out/"inputs.json",state)
        for mode in MODES:
            ps=worlds(raw,mode)
            for bundle in BUNDLES:
                run_case(out,raw,ps,mode,bundle)
        state["streams"],state["branches"]=summarize(out)
        check(state["streams"]==6*3*10*n*4 and state["branches"]==4*3*5*n*32,"Wrong archived counts")
        check(base==manifest(),"Files changed during evaluation")
        dump(out/"run.json",state)
        print("Completed",state["streams"],"readouts",state["branches"],"branches")
    except Exception as exc:
        dump(out/"failure.json",dict(type=type(exc).__name__,message=str(exc)))
        raise


if __name__=="__main__":
    main()
