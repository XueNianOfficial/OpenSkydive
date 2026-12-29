"""Independent M5 two-raster, unmodified online policies under paired synthetic camera shifts."""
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
from openskydive.revision_memory.eval_transform import difference, overlap, readout, shared_cache
from openskydive.revision_memory.memory_episode import make_episode
from openskydive.revision_memory.memory_robust import load_robust
from openskydive.revision_memory.memory_shared import load_shared
from openskydive.revision_memory.run_eval import (Block,JUDGE,NONE,Reading,alignment,check,dump,entry,
                                                  replay,result_tuple,sha,write_rows)
from openskydive.revision_memory.scenario import (HORIZON,TICK_MS,Episode,read_cached,visible_token)


SEEDS=((79501,49201,59301,731229),(79502,49202,59302,731230),(79503,49203,59303,731231))
MODES=("base","time","camera","both")
PATHS=("clean","full_aug","clean_fixed","full_fixed","writer_fixed","m2","pixel","clean_gold","full_gold")
PRIORITY=(("full_aug","clean"),("full_fixed","clean_fixed"),("writer_fixed","clean_fixed"),
          ("full_fixed","writer_fixed"),("full_aug","full_fixed"),("full_aug","m2"),
          ("full_aug","pixel"),("full_gold","clean_gold"),("full_gold","full_aug"))
COUNT=48
FIRST=110000
BATCH=96
BOOT=29122026
ROOT=Path("openskydive/revision_memory")
TRIAL=Path("artifacts/memory/robust")
PLAN=Path("research/REVISION_EVAL_ROBUST.zh-CN.md")
FLAG=("success","wrong","early","late","stop_ups","stop_extras","overdue_commands")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def paths(bundle):
    k,m,r,c=bundle
    return (TRIAL/f"{k}.pt",Path(f"artifacts/memory/mixed/{m}.pt"),Path(f"artifacts/memory/readers/{r}.pt"),
            Path(f"artifacts/control/locked_{c}/full.pt"))


def manifest():
    files=[ROOT/name for name in ("scenario.py","benchmark.py","control.py","control_double.py","memory.py",
                                   "memory_reader.py","memory_shared.py","memory_robust.py","memory_episode.py",
                                   "eval_robust.py","eval_transform.py","run_eval.py","memory_fit_robust.py",
                                   "memory_dev_robust.py")]
    files.extend((PLAN,Path("research/REVISION_MEMORY_TRAIN_ROBUST_PLAN.md"),TRIAL/"dev.json"))
    for place in (TRIAL,Path("artifacts/memory/mixed"),Path("artifacts/memory/readers")):
        trained=read_json(place/"trained.json")
        check(sha(place/"lock.json")==trained["lock"],"Training lock mismatch")
        for file,digest in trained["weights"].items():
            check(sha(place/file)==digest,"Trained checkpoint changed")
        files.extend((place/"trained.json",place/"lock.json"))
    for bundle in SEEDS:files.extend(paths(bundle))
    return dict(files={f.as_posix():sha(f) for f in files},seeds=list(map(list,SEEDS)),modes=list(MODES),
                methods=list(PATHS),contrasts=list(map(list,PRIORITY)),count=COUNT,first=FIRST,batch=BATCH,
                ci_seed=BOOT,draws=2000,device="cpu",threads=torch.get_num_threads(),
                python=sys.version.split()[0],numpy=np.__version__,torch=str(torch.__version__))


def new_clock(seed):
    rng=np.random.default_rng(np.random.SeedSequence([79581,int(seed)]))
    phase=int(rng.integers(4))
    gaps=np.array([int(rng.integers(180,231) if (k+phase)%4==0 else rng.integers(6,11))
                   for k in range(24)],np.int32)
    return -np.cumsum(gaps[::-1],dtype=np.int32)[::-1].copy()


def palette():
    values=np.arange(256,dtype=np.int32)
    amount=(18*values*(255-values)+8128)//16256
    curve=np.stack([values+amount,values-amount])
    check(curve.min()==0 and curve.max()==255 and (np.diff(curve,axis=1)>=0).all(),"Invalid camera curve")
    return curve.astype(np.uint8)


CURVE=palette()


def camera(images,seeds,mode):
    """new_clock is entirely separate from image processing and the motion schedule."""
    check(images.ndim==4 and images.dtype==np.uint8 and images.shape[1:]==(3,48,80),"Wrong image dtype")
    check(mode in MODES,"Unknown view")
    if mode in ("base","time"):return images
    ids=np.asarray(seeds,dtype=np.int64)
    check(ids.shape==(len(images),),"Missing camera condition")
    dest=np.empty_like(images)
    for turn in (0,1):
        take=(ids%2)==turn
        raw=images[take]
        if turn==0:
            dest[take,:,:-1,3:]=raw[:,:,1:,:-3]
            dest[take,:,:-1,:3]=raw[:,:,1:,:1]
        else:
            dest[take,:,:-1,:-3]=raw[:,:,1:,3:]
            dest[take,:,:-1,-3:]=raw[:,:,1:,-1:]
        dest[take,:,-1:,:]=raw[:,:,-1:,-1:]
    for flip in (0,1):
        take=(ids//2)%2==flip
        for ch,kind in enumerate((flip,1-flip,flip)):
            dest[take,ch]=CURVE[kind,dest[take,ch]]
    return dest


def unchanged_payload(images,seed):
    # Only pixels equal to an entire flat background band may be removed.
    lost=slice(-3,None) if seed%2==0 else slice(0,3)
    check((images[:,:,:1,:]==images[:,:,:1,:1]).all(),"Image payload clipped in the header")
    check((images[:,:,:,lost]==images[:,:,:,:1]).all(),"A card, pointer or annotation was cropped")


def raw_inputs(split,first,n):
    ps=[make_episode(first+i,h,split) for i in range(n) for h in range(4)]
    alignment([replace(p,seed=k//4) for k,p in enumerate(ps)])
    for p in ps: unchanged_payload(p.frames,p.seed)
    for p in ps[::4]:
        for exchange in (False,True):
            for permitted in (False,True):
                e=Episode(p,0,exchange)
                e.t=p.gate_tick if permitted else p.swap_tick
                hidden=[]
                for pos in range(-5,6):
                    e.offset=pos
                    for held,place in ((True,None),(False,None),(False,0),(False,1)):
                        e.held,e.location=held,place
                        hidden.append(e.rgb())
                raw=np.stack(hidden)
                unchanged_payload(raw,p.seed)
                shifted=camera(raw,np.full(len(raw),p.seed),"both")
                for before,after in zip(raw,shifted):
                    chip=PixelController._left(before)
                    check(chip is not None and chip==PixelController._left(after),"Identity marker lost")
                lamp=(shifted[:,0,4,40]<90)&(shifted[:,1,4,40]>200)
                check((lamp==permitted).all(),"Permission lamp lost")
    return ps


def pixel_read(ps):
    idx=np.stack([visible_indices(p.frames,p.elapsed_ms) for p in ps])
    answers=[read_cached(p.frames[a]) for a,p in zip(idx,ps)]
    correct=np.asarray(answers)==np.asarray([p.sides for p in ps])
    check(correct.all(),"Synthetic visible-marker baseline lost identity")
    return Reading(idx,np.eye(2,dtype=np.float32)[np.asarray(answers)],np.ones_like(correct),correct,23088)


def read_all(bundle,ps,observed):
    stored,old,flat,motor=paths(bundle)
    models={"clean":load_robust(stored,"clean"),"full_aug":load_robust(stored,"full_aug"),
            "writer_fixed":load_robust(stored,"writer_aug",fixed_reader=flat),"m2":load_shared(old)}
    selections={}
    for name,mem in models.items():
        idx,changed=shared_cache(mem,ps)
        check(changed==0,"Streaming and batched selection changed")
        selections[name]=idx
    for label in ("clean","full_aug"):
        tag="clean_fixed" if label=="clean" else "full_fixed"
        models[tag]=load_robust(stored,label,fixed_reader=flat)
        selections[tag]=selections[label]
        gold="clean_gold" if label=="clean" else "full_gold"
        models[gold]=models[label]
        selections[gold]=np.asarray([p.cue_indices for p in ps])
    check(len(selections)==8 and len(models)==8,"No arm may change registration")
    for name in PATHS:
        if name=="pixel":yield name,observed
        else:yield name,readout(models[name],ps,selections[name])


def motion(factory,raw,mode,reading):
    n=len(raw)*8
    block=Block(np.empty((n,HORIZON),np.uint8),np.empty((n,HORIZON),np.uint8),
                np.empty((n,len(JUDGE)),np.int16),np.ones(n,bool),np.zeros(n,bool))
    for start in range(0,n,BATCH):
        rows=range(start,min(n,start+BATCH))
        envs=[]
        logits=[]
        requests=[]
        ids=[]
        for k in rows:
            i,x,h,q=entry(k)
            p=raw[4*i+h]
            envs.append(Episode(p,q,x))
            logits.append(reading.logits[4*i+h])
            requests.append(q)
            ids.append(p.seed)
        actor=factory.batch_from_logits(np.asarray(logits),np.asarray(requests))
        prev=np.zeros(len(rows),np.int64)
        ids=np.asarray(ids)
        for t in range(HORIZON):
            images=camera(np.stack([e.rgb() for e in envs]),ids,mode)
            prev=actor(images,np.full(len(rows),t*TICK_MS),prev)
            block.actions[rows,t]=prev
            block.proposals[rows,t]=actor.last_proposal
            for env,cmd in zip(envs,prev):
                env.advance(cmd)
        for k,e in zip(rows,envs):
            block.scores[k]=result_tuple(e.finish())
    for path in (block.actions,block.proposals):
        fork=path.reshape(-1,2,4,4,HORIZON)
        for i,p in enumerate(raw[::4]):
            t=p.swap_tick
            check(np.array_equal(fork[i,0,:,:,:t],fork[i,1,:,:,:t]),"Used the exchange before observing it")
    for k in (0,5,18,31):
        i,x,h,q=entry(k)
        p=raw[i*4+h]
        actor=factory.from_logits(reading.logits[i*4+h],q)
        env=Episode(p,q,x)
        prev=0
        for t in range(HORIZON):
            img=camera(env.rgb()[None],[p.seed],mode)[0]
            prev=actor(img,t*TICK_MS,prev)
            env.advance(prev)
            check(actor.last_proposal==block.proposals[k,t] and prev==block.actions[k,t],"Single motion changed")
        check(np.array_equal(result_tuple(env.finish()),block.scores[k]),"Single motion verdict changed")
        block.scalar+=1
    return block


def render_rule(raw,ps,mode,reading):
    n=len(ps)*8
    ledger=np.empty((n,len(JUDGE)),np.int16)
    commands=np.empty((n,HORIZON),np.uint8)
    # Only one rule pass per camera and timeline, independent of training seed.
    for k in range(n):
        i,x,h,q=entry(k)
        j=4*i+h
        p=ps[j]
        idx=reading.indices[j]
        actor=PixelController(p.frames[idx],p.times_ms[idx],q)
        env=Episode(raw[j],q,x)
        prev=0
        for t in range(HORIZON):
            prev=actor(camera(env.rgb()[None],[p.seed],mode)[0],t*TICK_MS,prev)
            env.advance(prev)
            commands[k,t]=prev
        ledger[k]=result_tuple(env.finish())
    return commands,ledger


def summary(reading,ledger):
    n=len(reading.correct)//4
    cover=reading.covers.all(1)
    match=reading.correct.all(1)
    heads=match.reshape(n,4).all(1)
    status=ledger[:,JUDGE.index("success")].reshape(n,2,4,4).astype(bool)
    passed=status.all((2,3))
    details=dict(covered=cover.reshape(n,4).sum(1).tolist(),all4=heads.astype(int).tolist(),
                 sixteen=passed.sum(1).tolist(),branches=status.sum((1,2,3)).tolist())
    rates=dict(scenes=n,histories=len(match),covered=int(cover.sum()),both=int(match.sum()),
               matched_when_covered=int((cover&match).sum()),matched_without_cover=int((~cover&match).sum()),
               first=int(reading.correct[:,0].sum()),second=int(reading.correct[:,1].sum()),all4=int(heads.sum()),
               n=len(ledger),branches=int(status.sum()),four=int(status.all(3).sum()),four_total=8*n,
               sixteen=int(passed.sum()),sixteen_total=2*n,stable=int(passed[:,0].sum()),swapped=int(passed[:,1].sum()),
               good_read_bad_control=int((heads[:,None]&~passed).sum()),
               bad_read_good_control=int((~heads[:,None]&passed).sum()))
    for label in FLAG[1:]:
        rates[label]=int(ledger[:,JUDGE.index(label)].sum())
    return rates,details


def record(folder,mode,bundle,ps,raw,observed,previous):
    factory=load_controller(paths(bundle)[-1],device="cpu",mode="neural")
    result={}
    for name,reading in read_all(bundle,ps,observed):
        block=motion(factory,raw,mode,reading)
        file=folder/(name+".npz")
        payload=dict(indices=reading.indices,logits=reading.logits,covered=reading.covers,correct=reading.correct,
                     actions=block.actions,proposals=block.proposals,ledger=block.scores)
        np.savez_compressed(file,**payload)
        same={}
        if previous is not None:
            with np.load(previous/file.name,allow_pickle=False) as z:
                same={k:int(np.count_nonzero(z[k]!=payload[k])) for k in payload}
        counts,details=summary(reading,block.scores)
        result[name]=dict(digest=sha(file),summary=counts,details=details,scalar=block.scalar,clock_changes=same)
        print(mode,bundle[0],name,"done",flush=True)
    dump(folder/"result.json",result)
    return result


AXES={"covered":4,"all4":1,"sixteen":2,"branches":32}


def collect(out):
    table=[]
    paired=[]
    clock=[]
    rule=[]
    for mode in MODES:
        base=out/mode
        stats={name:[] for name in PATHS}
        rule.append(dict(mode=mode,**read_json(base/"rule.json")["summary"]))
        for seed,old,reader,ctrl in SEEDS:
            data=read_json(base/str(seed)/"result.json")
            for name,r in data.items():
                table.append(dict(mode=mode,seed=seed,model=name,**r["summary"]))
                stats[name].append(r["details"])
                if r["clock_changes"]:
                    clock.append(dict(mode=mode,seed=seed,model=name,**r["clock_changes"]))
        for a,b in PRIORITY:
            for axis,denom in AXES.items():
                paired.append(dict(mode=mode,axis=axis,left=a,right=b,
                                   **difference([s[axis] for s in stats[a]],[s[axis] for s in stats[b]],denom)))
    source={}
    for label,rows in (("rates",table),("paired",paired),("rule",rule),("clock",clock)):
        file=out/(label+".csv")
        write_rows(file,rows)
        source[file.name]=sha(file)
    return source


def sampling_audit(raw,dev):
    base=overlap(raw,dev)
    if not dev:
        current={hashlib.sha256(p.frames).digest() for p in raw}
        extra=set()
        for phase,start,n in (("regular",50000,48),("train",81000,240),("dev",82000,32),("regular",90000,48)):
            for i in range(start,start+n):
                for h in range(4):extra.add(hashlib.sha256(make_episode(i,h,phase).frames).digest())
        check(not current&extra,"Repeated M3/M4 base stream")
        base.update(extra_prior=len(extra),extra_overlap=0)
    return base


def episodes(raw,mode):
    ps=[]
    for i,p in enumerate(raw):
        seed=p.seed
        frames=camera(p.frames,np.full(24,seed),mode)
        current=camera(p.current[None],[seed],mode)[0]
        times=new_clock(seed) if mode in ("time","both") else p.times_ms
        item=replace(p,frames=frames,current=current,times_ms=times)
        check(item.elapsed_ms[0]==0 and (np.diff(times)>0).all() and times[-1]<0,"Invalid observed clock")
        if i%4:
            prev=ps[i-i%4]
            check(np.array_equal(item.current,prev.current) and np.array_equal(times,prev.times_ms),
                  "History affected current RGB or event times")
        for j,im in enumerate(frames):
            wanted=next((p.sides[q] for q,event in enumerate(p.evidence) if j in event),None)
            mark=visible_token(im)
            check((mark[0] if mark is not None else None)==wanted,"Unreadable event")
        pos=visible_indices(frames,item.elapsed_ms)
        check(tuple(pos)==p.cue_indices and read_cached(frames[pos])==p.sides,"Event identity lost")
        ps.append(item)
    for i,p in enumerate(ps):
        for q in range(2):
            changed=np.flatnonzero((p.frames!=ps[i^(2>>q)].frames).any((1,2,3)))
            check(tuple(changed)==p.evidence[q],"New clue outside of actual signals")
    return ps


def verify(out):
    record=read_json(out/"run.json")
    check(tuple(record["fields"])==JUDGE and record["none"]==NONE,"Ledger schema mismatch")
    raw=raw_inputs(record["split"],record["first"],record["n"])
    loops=0
    rule=0
    reads=0
    for mode in MODES:
        folder=out/mode
        ps=episodes(raw,mode)
        for seed in (0,*[b[0] for b in SEEDS]):
            path=(folder/str(seed) if seed else folder)
            info=path/("result.json" if seed else "rule.json")
            check(sha(info)==record["hashes"][info.relative_to(out).as_posix()],"Result digest mismatch")
            entries=read_json(info) if seed else {"rule":read_json(info)}
            check(set(entries)==(set(PATHS) if seed else {"rule"}),"Incomplete policies")
            shared={}
            for name,expected in entries.items():
                file=path/(name+".npz")
                check(sha(file)==expected["digest"],"Trajectory digest mismatch")
                with np.load(file,allow_pickle=False) as values:
                    actions=values["actions"]
                    ledger=values["ledger"]
                    if seed:
                        idx=values["indices"]
                        logits=values["logits"]
                        check(idx.shape==(len(ps),2) and (idx[:,1]>idx[:,0]).all()
                              and idx.min()>=0 and idx.max()<24,"Selected frames")
                        covered=np.asarray([[any(t in pair for t in event) for event in p.evidence]
                                            for pair,p in zip(idx,ps)])
                        correct=logits.argmax(-1)==np.array([p.sides for p in ps])
                        check(np.array_equal(correct,values["correct"]) and np.array_equal(covered,values["covered"]),
                              "Coverage and direction assignment")
                        if name.endswith("gold"):
                            check(np.array_equal(idx,np.asarray([p.cue_indices for p in ps])),"Gold-frame identity")
                        shared[name]=idx
                        reading=Reading(idx,logits,covered,correct,23088)
                        reads+=len(ps)
                        loops+=len(ledger)
                    else:
                        reading=pixel_read(ps)
                        rule+=len(ledger)
                    check(ledger.shape==(len(raw)*8,len(JUDGE)) and actions.shape==(len(raw)*8,HORIZON),
                          "Trajectory count")
                    for j,seq in enumerate(actions):
                        s,x,h,q=entry(j)
                        check(np.array_equal(replay(raw[s*4+h],q,x,seq),ledger[j]),"Independent physical ledger mismatch")
                    counts,details=summary(reading,ledger)
                    check(counts==expected["summary"] and details==expected["details"],"Incorrect scene grouping")
            if seed:
                for k,v in (("clean","clean_fixed"),("full_aug","full_fixed")):
                    check(np.array_equal(shared[k],shared[v]),"Changed the fixed writer")
    check(loops==record["control"] and rule==record["rule"] and reads==record["read"],"Aggregate count")
    for key,value in record["tables"].items():
        check(sha(out/key)==value,"Summary checksum mismatch")
    print("Verified reads",reads,"control",loops,"independent rule",rule)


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
    if out.exists():parser.error("Preserve previous evidence")
    base=manifest()
    if args.mode=="lock":
        out.parent.mkdir(parents=True,exist_ok=True)
        dump(out,base)
        print("Robust study lock",sha(out))
        return
    dev=args.mode=="dev"
    if not dev:check(args.lock is not None and read_json(args.lock)==base,"Missing or changed registration")
    split,first,n=("dev",0,4) if dev else ("regular",FIRST,COUNT)
    out.mkdir(parents=True)
    state=dict(manifest=base,n=n,split=split,first=first,fields=JUDGE,none=NONE,hashes={},control=0,
               rule=0,read=0,scalar=0)
    dump(out/"start.json",state)
    try:
        raw=raw_inputs(split,first,n)
        state["audit"]=sampling_audit(raw,dev)
        dump(out/"audit.json",state["audit"])
        for mode in MODES:
            stage=out/mode
            stage.mkdir()
            ps=episodes(raw,mode)
            seen=pixel_read(ps)
            actions,ledger=render_rule(raw,ps,mode,seen)
            np.savez_compressed(stage/"rule.npz",actions=actions,ledger=ledger)
            counts,details=summary(seen,ledger)
            dump(stage/"rule.json",dict(summary=counts,details=details,digest=sha(stage/"rule.npz")))
            state["hashes"][f"{mode}/rule.json"]=sha(stage/"rule.json")
            state["rule"]+=len(ledger)
            for bundle in SEEDS:
                prefix=stage/str(bundle[0])
                prefix.mkdir()
                pair={"time":"base","both":"camera"}.get(mode)
                previous=out/pair/str(bundle[0]) if pair else None
                evidence=record(prefix,mode,bundle,ps,raw,seen,previous)
                state["hashes"][f"{mode}/{bundle[0]}/result.json"]=sha(prefix/"result.json")
                for row in evidence.values():
                    state["control"]+=row["summary"]["n"]
                    state["read"]+=row["summary"]["histories"]
                    state["scalar"]+=row["scalar"]
        state["tables"]=collect(out)
        check(base==manifest(),"Source changed during formal execution")
        expected=4*len(SEEDS)*len(PATHS)
        check(state["control"]==expected*n*32 and state["read"]==expected*n*4
              and state["scalar"]==4*expected and state["rule"]==4*n*32,"Trial accounting error")
        dump(out/"run.json",state)
        print("Measured",state["control"],"loops and",state["rule"],"rule-only paths")
    except Exception as exc:
        dump(out/"failure.json",dict(error=type(exc).__name__,detail=str(exc)))
        raise


if __name__=="__main__":
    main()
