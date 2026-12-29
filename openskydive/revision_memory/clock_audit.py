"""Independent T1 judge. A frozen runner never receives the hidden outcome labels."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .clock_audit_report import (ACTIVE,IDEAL,TYPES,HEADS,DRAW_SEED,DRAWS,comparisons,
                                 summarize,decision,validate)
from .clock_scene import _assignments,make_clock_scene,time_target
from .control import load_controller
from .memory_robust import load_robust
from .scenario import Episode,HORIZON,TICK_MS
from .score_language_fast import check,digest,read,save,tabulate,timing
from .time_gate import load_gate,TRAINED,VISUAL
from .time_run import CONTROL,DEV,registration,replay_time


BUNDLE="f16e56f280c625eef2097c71ea92bd066a1dc9daf7bfeaa0b6961b1217976133"
INPUT="9ee0b9275d0c0179f7cb028b05f39fb5873f44d2d09752143c495947bddd3097"
TRAIN="cccbc87abcd986110f5e68e629d47528f2af7a8abca853e56f802d75c65f6420"
OFFSET="5576bc7a92f8312aa3d0b959a6c16ff668c03e2dcb0b8e7fdb8cf0f1e7920844"
LOG="173a70f342f4a8d61eeddd41a2d6864ea5b9f9916313af3607c17b17254ffa4d"
ARMSET=((1,0),(1,1),(2,0),(2,1))
UNIT=50_000_000
ROOT=Path("openskydive/revision_memory")
CAL=Path("artifacts/time/offset01.json")


def registration_lock(protocol):
    files=(ROOT/"clock_audit.py",ROOT/"clock_audit_report.py",ROOT/"score_language_fast.py",
           ROOT/"time_offset.py",Path("research/REVISION_EVAL_CLOCK.zh-CN.md"),
           Path("research/REVISION_TIME_OFFSET.md"),CAL,Path("artifacts/time/train01/training.json"),
           Path("research/REVISION_EVAL_CLOCK_NUMERIC.zh-CN.md"))
    check(digest(CAL)==OFFSET and digest(TRAINED/"training.json")==TRAIN,"Unregistered fit")
    check(digest(files[4])==LOG,"Judge protocol drift")
    check(read(protocol)==registration(),"Timed protocol drift")
    return dict(registered={p.as_posix():digest(p) for p in files},protocol=digest(protocol),
                bundle=BUNDLE,inputs=INPUT,draws=DRAWS,bootstrap=DRAW_SEED,
                scheduled=6144,ideal_admission=768,choices=384,paired_float_atol=2e-5,
                exact_discrete=True,exact_measured_replay=True,exact_uniform_commands=True)


def targets(bundle):
    check(digest(bundle/"manifest.json")==BUNDLE and digest(bundle/"inputs.json")==INPUT,"Unsealed questions")
    manifest=read(bundle/"manifest.json")
    for file,value in manifest["files"].items():
        check(digest(bundle/file)==value,"Changed T1 labels or order")
    ids=[x["id"] for x in read(bundle/"inputs.json")["items"]]
    truth={x["id"]:x["label"] for x in read(bundle/"labels.json")}
    styles={x["id"]:x["style"] for x in read(bundle/"audit.json")}
    check(len(truth)==80 and len(set(ids))==len(ids)==96 and set(truth)<=set(ids)==set(styles),"T1 IDs")
    cells=_assignments("formal")
    items=[(key,truth.get(key,"unclear"),styles[key]) for key in ids]
    for same in (0,1):
        for flip in (0,1):
            selected=[item for j,item in enumerate(items) if cells[j]==(same,flip)]
            check(Counter(q for _,q,_ in selected)==manifest["per_stratum"],"Unbalanced T1 stratum")
            forms=Counter(form for _,q,form in selected if q=="time")
            check(len(forms)==6 and set(forms.values())=={2},"Uneven time phrases")
    return items


def materials(rank,split,memory):
    """Independent capture, selection and direction check. Neither endpoint's timestamps
    nor its prediction are passed to its twin."""
    scenes={key:make_clock_scene(rank,*key,split) for key in ARMSET}
    for h in (1,2):
        a,b=(scenes[h,k] for k in (0,1))
        check(np.array_equal(a.frames,b.frames) and np.array_equal(a.current,b.current),"RGB pair")
        check((a.prepared,a.commands,a.lag,a.layout,a.gate_tick,a.swap_tick)==
              (b.prepared,b.commands,b.lag,b.layout,b.gate_tick,b.swap_tick),"Unmatched physical pair")
        check(np.array_equal(a.times_ms[[0,-1]],b.times_ms[[0,-1]]),"Different endpoint duration")
        same,flip=_assignments(split)[rank]
        check(all(np.array_equal(a.times_ms[list(event)],b.times_ms[list(event)])==(i==same)
                  for i,event in enumerate(a.evidence)),"Event identity not matched")
        for c,p in enumerate((a,b)):
            check(p.elapsed_ms[0]==0 and np.diff(p.elapsed_ms).min()>=4 and p.times_ms[-1]<0,"Invalid time order")
            check(time_target(p,2)==time_target(p,4)==(c^flip),"Clock assignment mismatch")
            check(np.array_equal(p.times_ms,scenes[3-h,c].times_ms),"History-dependent timestamps")
            mid=float(p.times_ms[list(p.cue_indices)].mean())
            check((mid<-900 or mid>-800) and (mid<-900)==bool(c^flip),"Incorrect ground-truth boundary")
            check(np.array_equal(p.current,scenes[3-h,c].current),"Current clue")
    samples=list(scenes.values())
    indices=memory.batch_select(np.stack([p.frames for p in samples]),np.stack([p.elapsed_ms for p in samples]))
    cache=np.stack([p.frames[idx] for p,idx in zip(samples,indices)])
    stamped=np.stack([p.times_ms[idx] for p,idx in zip(samples,indices)])
    readouts=memory.batch_read(cache,stamped,np.stack([p.current for p in samples]))
    for a,b in ((0,1),(2,3)):
        check(np.array_equal(indices[a],indices[b]) and np.array_equal(cache[a],cache[b]),
              "The time intervention changed the retained pixels or the selected frame")
        # Identical rows can round differently at different SIMD positions within one
        # convolution batch. The deployed motor uses only the two discrete argmaxes.
        check(np.array_equal(readouts[a].argmax(-1),readouts[b].argmax(-1)) and
              np.max(np.abs(readouts[a]-readouts[b]))<=2e-5,"Paired visual readout changed")
    return scenes,indices,stamped,readouts


def goal_for(label,selected):
    if label in ("unclear","unsure"):return None
    if label=="time":return selected
    return TYPES.index(label)


def physical(rank,truth,p,pred,ep):
    h,c,x,r=ep["history"],ep["clock"],int(ep["swap"]),ep["receipt_tick"]
    q=goal_for(truth,time_target(p,r))
    env=Episode(p,0,bool(x))
    stop=ep["available_tick"]
    adopted=HORIZON if stop is None else stop
    acts=ep["actions"]
    for tick,a in enumerate(acts):
        if tick==r and q is not None:env.revise(q)
        env.advance(int(a))
    z=env.finish()
    valid=q is not None
    check(set(acts[r:adopted])<=set([0]),"Unadmitted target moved")
    check(pred!="unsure" or not any(acts[r:]),"An unsure response effected a command")
    return dict(rank=rank,role=ep["role"],history=h,swap=x,receipt=r,clock=c,
                available=adopted if stop is not None else -1,issued="".join(map(str,acts)),
                truth=truth,pred=pred,target=-1 if q is None else q,
                selected=ep["selection"],goal=ep["goal"] if ep["goal"] is not None else -1,
                ok=int(z.success) if valid else -1,wrong=int(z.wrong) if valid else 0,
                late=int(z.late),missing=int(q in (0,1) and z.held),held=int(z.held),
                stop_ups=int(z.stop_ups) if q in (2,3) else 0,
                stop_extras=int(z.stop_extras) if q in (2,3) else 0,
                post_up=acts[adopted:].count(3),post_esc=acts[adopted:].count(4),
                premature=sum(a in (3,4) for a in acts[r:adopted]),
                pending_move=sum(a in (1,2) for a in acts[r:adopted]),
                missed=int(stop is None),overdue=int(z.overdue_commands),post_moves=int(z.post_commit_moves),
                cancelled=int(z.cancelled),released=int(z.delivered is not None),early=int(z.early),
                received_after_send=int(z.committed_before_revision) if valid else 0,
                received_after_effect=int(z.terminal_before_revision) if valid else 0,
                signed=-1 if z.signed_tick is None else z.signed_tick,effect=-1 if z.effect_tick is None else z.effect_tick)


def ideal(reference,factory,p,truth):
    """Only the ordinal assignment is corrected. Timing, RGB readout and queues stay fixed."""
    tick=reference["available_tick"]
    r=reference["receipt_tick"]
    swap=reference["swap"]
    actor=factory.from_logits(np.array(reference["initial_read"],np.float32),0)
    env=Episode(p,0,swap)
    prev=0
    target=time_target(p,r)
    for t in range(HORIZON):
        if tick==t:actor.revise(target)
        cmd=actor(env.rgb(),TICK_MS*t,prev)
        prev=0 if t>=r and (tick is None or t<tick) else cmd
        env.advance(prev)
    check(env.actions[:r]==reference["actions"][:r],"Unchanged ideal prefix deviated")
    return dict(reference,role=IDEAL,actions=env.actions,goal=target if tick is not None else None,
                selection=target)


def check_step(row,ep):
    r,chosen=ep["receipt_tick"],ep["available_tick"]
    end=HORIZON if chosen is None else chosen
    check(r<=end<=HORIZON,"Invalid adoption tick")
    for key in ("start_ns","sent_ns","advanced_ns","pending","actions","proposals","guarded","gate_ns"):
        check(len(ep[key])==HORIZON,"Truncated record")
    for t,cmd in enumerate(ep["actions"]):
        edge=row["decision_ns"][t+4-r]
        check(edge<=ep["start_ns"][t]<=ep["sent_ns"][t]<=ep["advanced_ns"][t],"Disordered dispatch")
        if t:
            check(ep["advanced_ns"][t-1]<=ep["start_ns"][t],"Command overlap")
        check(ep["pending"][t]==(r<=t<end),"Invalid pending interval")
        if t>=end:check(edge>=row["host_ready_ns"],"Semantic answer entered the past")
        if ep["gate_ns"][t]:
            check(t==end and row["prediction"]=="time","Runtime used a clock before admission")
        expected=0 if r<=t<end or (t>=end and row["prediction"]=="unsure") else ep["guarded"][t]
        check(cmd==expected,"Unexpected controller substitution")


def selector(rank,h,c,r,p,eps,discrete,stamps,reader,delay,b):
    ids=discrete
    actual=np.asarray(stamps,dtype=np.float64)
    fake=float(p.times_ms[0])+ids.astype(float)*(int(p.times_ms[-1])-int(p.times_ms[0]))/(len(p.frames)-1)
    relative=actual-r*TICK_MS+1000
    targets=(relative,relative,fake-r*TICK_MS+1000,relative-delay/1e6)
    choices={}
    for role,values in zip(ACTIVE,targets):
        trial=eps[role,h,c,False]
        check(trial["cache_indices"]==ids.tolist() and trial["cache_ms"]==stamps.tolist(),"Retention drift")
        check(np.array_equal(np.asarray(trial["initial_read"],np.float32),reader),"Readout changed")
        check(np.allclose(trial["uniform_ms"],fake,rtol=0,atol=1e-10),"Clock interpolation")
        check(np.allclose(trial["delta_ms"],values,rtol=0,atol=1e-10),"Wrong reference time")
        check(trial["no_clock"]==0,"Equal blank clocks must choose first")
        votes=np.asarray(trial["votes"],dtype=np.float32)
        check(votes.shape==(3,2) and np.isfinite(votes).all(),"Invalid gate outputs")
        expected=int(abs(relative).argmin()) if role=="nearest" else int(votes.mean(0).argmax())
        check(expected==trial["selection"],"Timing decision mismatch")
        choices[role]=expected
        if role=="learned":
            for name,v in zip(("seed_a","seed_b","seed_c"),votes):
                choices[name]=int(v.argmax())
        for key in ("cache_indices","cache_ms","uniform_ms","initial_read","votes","delta_ms","selection","goal"):
            check(trial[key]==eps[role,h,c,True][key],"Predicted the unobserved exchange")
    choices["no_clock"]=0
    choices["offset"]=int(abs(relative-b).argmin())
    a,z=p.cue_indices
    target=time_target(p,r)
    seen=reader.argmax(-1)
    return dict(rank=rank,history=h,clock=c,receipt=r,idx0=int(ids[0]),idx1=int(ids[1]),
                ms0=int(stamps[0]),ms1=int(stamps[1]),onset0=int(p.times_ms[a]),onset1=int(p.times_ms[z]),
                start0=a,start1=z,end0=p.evidence[0][-1],end1=p.evidence[1][-1],first_ms=int(p.times_ms[0]),
                last_ms=int(p.times_ms[-1]),max_step_ms=int(np.diff(p.times_ms).max()),
                complete=int(all(int(ids[u]) in ticks for u,ticks in enumerate(p.evidence))),
                read0=int(seen[0]),read1=int(seen[1]),both_read=int(np.array_equal(seen,p.sides)),
                target=target,**choices)


def trial(row,item,models,rank,split,b):
    memory,factory,gate=models
    uid,truth,style=item
    check(row["id"]==uid and row["seed"]==row["rank"]==rank,"Unaligned message ID, scene or rank")
    check(len(row["episodes"])==64 and len(row["decision_ns"])==18,"Lost actor branch")
    check(row["decision_ns"][4]==0 and min(np.diff(row["decision_ns"]))>=0,"Broken common clock")
    delay=row["host_ready_ns"]
    check(0<=row["worker_start_ns"]<=row["worker_done_ns"]<=delay and
          abs(row["latency_ms"]-delay/1e6)<1e-6,"Bad worker receipt")
    pred=row["prediction"]
    logits=np.asarray(row["logits"])
    check(logits.shape==(6,) and np.isfinite(logits).all(),"Malformed Qwen response")
    if split=="formal":check(TYPES[int(logits.argmax())]==pred,"Semantic classification drift")
    scenes,indices,stamps,readouts=materials(rank,split,memory)
    extra,maximum=timing(row)
    msg=dict(rank=rank,truth=truth,style=style,pred=pred,latency_ms=delay/1e6,
             write_ms=row["write_ns"]/1e6,overrun=extra,worst_ms=maximum,
             twin_logit_max=float(np.abs(readouts[::2]-readouts[1::2]).max()),
             raw_valid=int(row["raw_token"] in tuple("ABCDEF")))
    outcomes=[]
    heads=[]
    for r in (2,4):
        eps={(e["role"],e["history"],e["clock"],bool(e["swap"])):e
             for e in row["episodes"] if e["receipt_tick"]==r}
        check(len(eps)==32,"Clock branch lost")
        ready={e["available_tick"] for e in eps.values()}
        check(len(ready)==1,"Different adoption across policies")
        tick=next(iter(ready))
        msg[f"ready{r}"]=tick if tick is not None else -1
        tick_count=max(0,HORIZON-r if tick is None else tick-r)
        msg[f"pending{r}"]=tick_count
        first=eps["learned",1,0,False]
        msg[f"gate{r}_ms"]=sum(first["gate_ns"])/1e6
        other_rows=replay_time(memory,factory,gate,rank,split,r,tick,pred,delay)
        for replayed in other_rows:
            role,h,c,x=[replayed[k] for k in ("role","history","clock","swap")]
            e=eps[role,h,c,x]
            for k,v in replayed.items():
                check(e[k]==v,"Frozen rerun disagreement at "+k)
            check_step(row,e)
            expect=None if tick is None else goal_for(pred,e["selection"])
            check(expect==e["goal"],"Gate target incorrectly routed")
            earlier=eps["learned",h,0,x]
            check(e["actions"][:r]==earlier["actions"][:r],"Future timing influenced command prefix")
            if role=="uniform" or pred!="time":
                twin=eps[role,h,1-c,x]
                for key in ("actions","proposals","guarded","goal"):
                    check(e[key]==twin[key],"A clock-blind arm responded to its clock ID")
            p=scenes[h,c]
            outcomes.append(physical(rank,truth,p,pred,e))
            if role=="learned" and truth=="time":
                ideal_branch=ideal(e,factory,p,truth)
                outcomes.append(physical(rank,truth,p,"time",ideal_branch))
        for j,(h,c) in enumerate(ARMSET):
            score=selector(rank,h,c,r,scenes[h,c],eps,indices[j],stamps[j],readouts[j],delay,b)
            if truth=="time":heads.append(score)
    hashes={hashlib.sha256(scenes[h,0].frames).hexdigest() for h in (1,2)}
    check(len(hashes)==2,"Different histories became identical")
    return msg,outcomes,heads,hashes


def visual_summary(heads):
    unique=[x for x in heads if x["receipt"]==2]
    covered=[x for x in unique if x["complete"]]
    delta=[x[f"ms{q}"]-x[f"onset{q}"] for x in covered for q in (0,1)]
    check(not delta or min(delta)>=0,"Selected before a true onset")
    return dict(streams=len(unique),covered=len(covered),both_read=sum(x["both_read"] for x in unique),
                unique_image_histories=len(unique)//2,late_retention=sum(x>0 for x in delta),
                retained_onsets=len(delta),error_ms=np.percentile(delta,[0,50,95,100]).tolist() if delta else None,
                largest_history_step_ms=max(x["max_step_ms"] for x in unique))


def run(opts):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    out=opts.out
    check(not out.exists(),"Choose a new output")
    lock=registration_lock(opts.protocol)
    if opts.mode=="lock":
        items=targets(opts.bundle)
        check(len(items)==96,"Missing anonymous messages")
        print("Verified the input digest and all four strata before timing")
        out.parent.mkdir(exist_ok=True,parents=True)
        save(out,lock)
        print("T1 score lock",digest(out))
        return
    mock=opts.mode=="mock"
    source=opts.source
    root=read(source/"summary.json")
    check(read(source/"protocol.json")==registration(),"Protocol changed during timer")
    check(digest(source/"traces.jsonl")==root["trace_sha256"],"Edited trajectory source")
    check(root["mode"]==("mock" if mock else "formal"),"Wrong log type")
    if mock:
        split="dev"
        items=[(f"demo{i}",label,"mock") for i,label in enumerate(("time","first","second","hold","cancel","unclear"))]
    else:
        check(opts.lock and read(opts.lock)==lock,"Judge not sealed")
        split="formal"
        items=targets(opts.bundle)
    check(len(items)==root["messages"],"Incomplete calls")
    b=read(CAL)["offset_ms"]
    models=load_robust(VISUAL,"full_aug"),load_controller(CONTROL),load_gate()
    out.mkdir(exist_ok=False,parents=True)
    calls=[]
    outcomes=[]
    heads=[]
    hashes=set()
    with (source/"traces.jsonl").open(encoding="utf-8") as fp:
        for rank,(item,line) in enumerate(zip(items,fp,strict=True)):
            record,branches,times,images=trial(json.loads(line),item,models,rank,split,b)
            check(not images&hashes,"Repeated evaluation history")
            hashes.update(images)
            calls.append(record)
            outcomes.extend(branches)
            heads.extend(times)
            if (rank+1)%12==0:print("Independently replayed",rank+1,"messages",flush=True)
    check(sum(x["overrun"] for x in calls)==root["slot_overruns"] and
          abs(max(x["worst_ms"] for x in calls)-root["slot_work_max_ms"])<1e-6,"Clock report discrepancy")
    if mock:
        check(len(calls)==6 and len(outcomes)==400 and len(heads)==8,"Incomplete simulated run")
        save(out/"mock.json",dict(replayed=384,additional=16))
        print("Six simulated calls, 384 measured branches and 16 ideal ordinal references")
        return
    check(len(calls)==96 and len(outcomes)==6912 and len(heads)==384,"Wrong physical or time count")
    prior={hashlib.sha256(make_clock_scene(i,h,0,part).frames).hexdigest()
           for part,n in (("train",240),("dev",32)) for i in range(n) for h in (1,2)}
    check(len(prior)==544 and not prior&hashes,"Clock scenes overlap training or development")
    rates,physical_hits=summarize(outcomes)
    stats,gate_pairs,single=decision(heads)
    check(sum(physical_hits["uniform"].values())==0,"A blind arm passed opposite clock targets")
    contrasts=comparisons(physical_hits,gate_pairs,single)
    result=dict(visual=visual_summary(heads),contrasts=contrasts,ready_ms=root["language_ms_p50_p95_max"],
                capture_write_ms=root["history_write_ms_p50_p95_max"],overruns=root["slot_overruns"],
                max_work_ms=root["slot_work_max_ms"],max_twin_logit_delta=max(c["twin_logit_max"] for c in calls),
                correct_time=sum(x["truth"]==x["pred"]=="time" for x in calls),
                correct_other=sum(x["truth"] in TYPES[:4] and x["truth"]==x["pred"] for x in calls),
                ambiguous=Counter(x["pred"] for x in calls if x["truth"]=="unclear"),
                prior_count=len(prior),unique_histories=len(hashes),overlap=0,
                image_digest=hashlib.sha256("".join(sorted(hashes)).encode()).hexdigest())
    tabulate(out/"calls.csv",calls)
    tabulate(out/"choice.csv",heads)
    tabulate(out/"heads.csv",stats)
    tabulate(out/"rates.csv",rates)
    tabulate(out/"branches.csv.gz",outcomes)
    save(out/"results.json",result)
    check(lock==registration_lock(opts.protocol),"Input changed during scoring")
    save(out/"verified.json",dict(**lock,trace_sha=root["trace_sha256"],offset_ms=b,judge=digest(opts.lock),
                                   files={f.name:digest(f) for f in sorted(out.iterdir())}))
    validate(out)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("mock","lock","score"))
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--protocol",type=Path,default=Path("artifacts/time/lock01/protocol.json"))
    p.add_argument("--source",type=Path)
    p.add_argument("--lock",type=Path)
    p.add_argument("--bundle",type=Path,default=Path("research/revision_evidence/clock_inputs"))
    options=p.parse_args()
    if options.mode!="lock" and options.source is None:p.error("Supply timed trace directory")
    run(options)


if __name__=="__main__":
    main()
