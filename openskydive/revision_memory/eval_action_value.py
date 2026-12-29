"""M4 independently measured candidate value and fixed-reader closed-loop comparison."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

from openskydive.revision_memory.control import load_controller
from openskydive.revision_memory.memory import OnlineWriter
from openskydive.revision_memory.memory_action import load_action_writer, make_action_episode
from openskydive.revision_memory.memory_action_pilot import Stretched, CONDITIONS, PAIR
from openskydive.revision_memory.memory_shared import load_shared
from openskydive.revision_memory.run_eval import JUDGE, NONE, check, dump, result_tuple, sha, write_rows
from openskydive.revision_memory.scenario import Episode, HORIZON, TICK_MS, WAIT


POLICIES=("action_pair","coverage_pair","action_ordered","coverage_ordered")
SEEDS=(69401,69402,69403)
FIXED=("raw","pixel","stretch","stretch_clear","stretch_pixel")
ORACLES=("history_oracle","common_index_oracle")
DOMAINS=("clear","faded","overlay")
SCENES=48
FIRST=90000
BOOT=29122026
B=96
READ_BATCH=192
TIMELINES=tuple([(q,-1,-1,s) for q in range(4) for s in (False,True)] +
                [(q,1-q,t,s) for q in (0,1) for t in (2,6,8) for s in (False,True)])
PAIRS=np.array([(i,j) for i in range(24) for j in range(i+1,24)],np.int64)
LOOKUP=np.full((24,24),-1,np.int64)
LOOKUP[PAIRS[:,0],PAIRS[:,1]]=np.arange(len(PAIRS))
HERE=Path("openskydive/revision_memory")
ROOT=Path("artifacts/memory/action")
MEMORY=Path("artifacts/memory/mixed/49201.pt")
MOTOR=Path("artifacts/control/locked_731229/full.pt")
DOC=Path("research/REVISION_EVAL_ACTION.zh-CN.md")
ORDERS=("static","first_to_second_2","first_to_second_6","first_to_second_8",
        "second_to_first_2","second_to_first_6","second_to_first_8")
NAMES=POLICIES+FIXED+ORACLES


class StretchedMarker(OnlineWriter):
    """One strong editor-specific comparator. Only normalize a temporary scoring view."""
    def __init__(self,batch):
        super().__init__("pixel",{},batch,"cpu")

    def _rank(self,image,ticks):
        lo=image.amin((2,3,4),keepdim=True)
        span=image.amax((2,3,4),keepdim=True)-lo
        normalized=((image-lo).float()*255/span.clamp_min(1)).round().to(torch.uint8)
        return super()._rank(normalized,ticks)


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def manifest():
    check(TIMELINES==CONDITIONS and np.array_equal(PAIR,PAIRS),"Candidate/branch convention drift")
    files=[HERE/n for n in ("eval_action_value.py","scenario.py","benchmark.py","control.py","control_double.py",
                            "memory.py","memory_shared.py","memory_episode.py","memory_action.py",
                            "memory_action_pilot.py","memory_action_teacher.py","memory_fit_action.py","run_eval.py")]
    files.extend((DOC,Path("research/REVISION_MEMORY_TRAIN_ACTION_PLAN.md"),MEMORY,MOTOR,ROOT/"trained.json"))
    files.extend(ROOT/f"{s}.pt" for s in SEEDS)
    return dict(files={f.as_posix():sha(f) for f in files},
                first=FIRST,n=SCENES,policies=list(NAMES),seeds=list(SEEDS),domains=list(DOMAINS),
                cases=list(map(list,TIMELINES)),batch=B,read_batch=READ_BATCH,bootstrap=BOOT,draws=2000,
                python=sys.version.split()[0],torch=str(torch.__version__),numpy=str(np.__version__),
                threads=torch.get_num_threads())


def world_list(split,start,n,key):
    return [make_action_episode(start+s,h,split=split,condition=key) for s in range(n) for h in range(4)]


def geometry(p):
    return p.commands,p.lag,p.swap_tick,p.gate_tick,p.layout,p.evidence,p.prepared


def inputs(ps,base):
    same_pairs=0
    distinct=set()
    for i,p in enumerate(ps):
        source=base[i]
        a=base[i-i%4]
        check(p.prepared and p.history==i%4 and len(p.frames)==24 and p.frames.dtype==np.uint8,
              "Different physical preconditions")
        check(geometry(a)==geometry(p) and p.sides==source.sides,"Changed physical schedule")
        check(np.array_equal(a.current,p.current) and np.array_equal(a.times_ms,p.times_ms),"New fork clue")
        check(np.array_equal(p.current,Episode(p,0,False).rgb()),"History entered the fork")
        check(p.elapsed_ms[0]==0 and (np.diff(p.elapsed_ms)>0).all(),"Clock leakage")
        distinct.add(hashlib.sha256(p.frames).digest())
        for q in (0,1):
            bit=2>>q
            if i&bit:continue
            other=ps[i|bit]
            changed=np.flatnonzero((p.frames!=other.frames).any((1,2,3)))
            check(set(changed)<=set(p.evidence[q]),"Future label affected an unrelated raster")
            same_pairs+=int(not len(changed))
    return dict(identical_bit_pairs=same_pairs,unique_histories=len(distinct),
                rgb_sha=hashlib.sha256(b"".join(sorted(distinct))).hexdigest())


def combos(ps,reader):
    """Use the complete two-image API on *all* pairs. No per-frame approximation."""
    answers=np.empty((len(ps),len(PAIRS)),np.uint8)
    for row,p in enumerate(ps):
        for start in range(0,len(PAIRS),READ_BATCH):
            take=PAIRS[start:start+READ_BATCH]
            z=reader.batch_read(p.frames[take],p.times_ms[take],
                                np.repeat(p.current[None],len(take),axis=0))
            check(z.shape==(len(take),2,2) and np.isfinite(z).all(),"Invalid directional logits")
            pred=z.argmax(-1)
            answers[row,start:start+len(take)]=2*pred[:,0]+pred[:,1]
    return answers


def run_motion(factory,ps,person,directions):
    """One complete timeline per (history, logits, branch). Only receive present-day requests."""
    check(len(person)==len(directions) and len(person)>0,"Bad workload")
    # Job order is row then condition. No dependence on the pending request when warming a recurrent state.
    size=len(person)*len(TIMELINES)
    actions=np.empty((size,HORIZON),np.uint8)
    proposals=np.empty_like(actions)
    ledger=np.empty((size,len(JUDGE)),np.int16)
    for start in range(0,size,B):
        inds=np.arange(start,min(size,start+B))
        streams=inds//20
        requests=np.asarray([TIMELINES[i%20][0] for i in inds],np.int64)
        envs=[Episode(ps[person[i//20]],TIMELINES[i%20][0],TIMELINES[i%20][3]) for i in inds]
        live=factory.batch_from_logits(directions[streams],requests)
        prev=np.full(len(inds),WAIT,np.int64)
        for t in range(HORIZON):
            if t in (2,6,8):
                changed=False
                for j,i in enumerate(inds):
                    source,target,delivery,swap=TIMELINES[i%20]
                    if t==delivery:
                        requests[j]=target
                        envs[j].revise(target)
                        changed=True
                if changed:live.revise(requests)
            rgb=np.stack([e.rgb() for e in envs])
            prev=live(rgb,np.full(len(inds),t*TICK_MS),prev)
            actions[inds,t]=prev
            proposals[inds,t]=live.last_proposal
            for e,cmd in zip(envs,prev):e.advance(cmd)
        for i,e in zip(inds,envs):
            ledger[i]=result_tuple(e.finish())
    data=[]
    for tape in (actions,proposals):
        view=tape.reshape(-1,20,HORIZON)
        for branch,(source,target,delivery,swap) in enumerate(TIMELINES):
            if delivery>=0:
                same=source*2+int(swap)
                check(np.array_equal(view[:,branch,:delivery],view[:,same,:delivery]),"Edit leaked into earlier action")
        data.append(view)
    return (*data,ledger.reshape(-1,20,len(JUDGE)))


def control_map(factory,ps):
    """All four answer pairs are actual control executions on every target history."""
    rows=np.repeat(np.arange(len(ps)),4)
    heads=np.tile(np.arange(4),len(ps))
    scores=np.eye(2,dtype=np.float32)[np.stack((heads//2,heads%2),1)]
    values=run_motion(factory,ps,rows,scores)
    a,b,v=(z.reshape(len(ps),4,20,-1) for z in values)
    for tape in (a,b):
        by_scene=tape.reshape(-1,4,4,20,HORIZON)
        check((by_scene==by_scene[:,:1]).all(),"Fixed predictions produced history-dependent actions")
    return a,b,v


def reconstruct(p,c,actions):
    q,update,at,x=TIMELINES[c]
    env=Episode(p,q,x)
    for t,action in enumerate(actions):
        if t==at:env.revise(update)
        env.advance(int(action))
    return result_tuple(env.finish())


def writer_for(bundle,reader,name,size):
    if name in POLICIES:return bundle.new_writer(name,size)
    if name in ("raw","pixel"):return reader.new_writer("learned" if name=="raw" else name,size)
    if name in ("stretch","stretch_clear"):
        return Stretched(reader.nets["direct"],size,name=="stretch_clear")
    if name=="stretch_pixel":return StretchedMarker(size)
    raise ValueError(name)


def choose(bundle,reader,name,ps):
    writer=writer_for(bundle,reader,name,len(ps))
    elapsed=np.stack([p.elapsed_ms for p in ps])
    for t in range(24):
        writer.push(np.stack([p.frames[t] for p in ps]),elapsed[:,t].copy())
    rgb,stamp,idx=writer.snapshot()
    check(writer.state_bytes()==len(ps)*23088,"Persistent tensor budget")
    check(idx.shape==(len(ps),2) and (np.diff(idx,axis=1)>0).all(),"Retention order")
    check(np.array_equal(rgb,np.stack([p.frames[k] for p,k in zip(ps,idx)])),"Stored altered images")
    check(np.array_equal(stamp,np.take_along_axis(elapsed,idx,axis=1)),"Altered event timestamp")
    return idx


def oracle_choices(answers,ledger):
    sizes=ledger[:,:, :,JUDGE.index("success")].sum(-1,dtype=np.int32)
    reward=np.take_along_axis(sizes,answers,axis=1)
    independent=reward.argmax(1)
    shared=np.repeat(reward.reshape(-1,4,len(PAIRS)).sum(1).argmax(1),4)
    check((reward[np.arange(len(reward)),independent]>=reward[np.arange(len(reward)),shared]).all(),
          "The per-history offline optimum must dominate the fixed-index optimum")
    return {"history_oracle":PAIRS[independent],"common_index_oracle":PAIRS[shared]},reward


def event_coverage(ps,indices):
    return np.asarray([[any(i in selected for i in ticks) for ticks in p.evidence]
                        for p,selected in zip(ps,indices)],bool)


def audit_indices(n,method,domain,k):
    if method in POLICIES[:2]:return np.arange(n*4)
    offset=NAMES.index(method)+7*DOMAINS.index(domain)+3*k
    scenes=np.flatnonzero(np.arange(n)%16==offset%16)
    if not len(scenes):scenes=np.array([offset%n])
    return (4*scenes[:,None]+np.arange(4)[None]).ravel()


def actual_read(reader,ps,indices):
    return reader.batch_read(np.stack([p.frames[k] for p,k in zip(ps,indices)]),
                             np.stack([p.times_ms[k] for p,k in zip(ps,indices)]),
                             np.stack([p.current for p in ps]))


def policy_measure(factory,reader,ps,method,domain,seed_id,indices,answers,atlas):
    n=len(ps)
    check(indices.shape==(n,2) and (indices>=0).all() and (indices<24).all()
          and (indices[:,1]>indices[:,0]).all(),"Illegal selected pair")
    pair_id=LOOKUP[indices[:,0],indices[:,1]]
    received=actual_read(reader,ps,indices)
    answer=received.argmax(-1)
    code=answer[:,0]*2+answer[:,1]
    rows=np.arange(n)
    check(np.array_equal(code,answers[rows,pair_id]),"Exhaustive and selected RGB reads differ")
    chosen=[h[rows,code] for h in atlas]
    tested=audit_indices(n//4,method,domain,seed_id)
    measured=run_motion(factory,ps,tested,received[tested])
    for expected,observed in zip(chosen,measured):
        check(np.array_equal(expected[tested],observed),"Physical path or ledger mismatch")
    # On a fixed pair of complete histories rerun the public scalar control API. In
    # particular, a true same-tick adoption must not be modelled by resetting a policy.
    j=int(tested[0])
    at=(NAMES.index(method)+7*DOMAINS.index(domain)+seed_id)%20
    primary,target,revision,ex=TIMELINES[at]
    p=ps[j]
    env=Episode(p,primary,ex)
    actor=factory(p.frames[indices[j]],p.times_ms[indices[j]],primary)
    prev=WAIT
    for k in range(HORIZON):
        if revision==k:
            env.revise(target)
            actor.revise(target)
        prev=actor(env.rgb(),k*TICK_MS,prev)
        env.advance(prev)
        check(actor.last_proposal==chosen[1][j,at,k] and prev==chosen[0][j,at,k],
              "Single-pair controller disagrees with the stored path")
    check(np.array_equal(result_tuple(env.finish()),chosen[2][j,at]),"Single-pair outcome mismatch")
    coverage=event_coverage(ps,indices).all(1)
    correct=code==rows%4
    return pair_id.astype(np.int16),code.astype(np.uint8),coverage,correct,chosen[2],tested


def scores(ledgers,cover,correct):
    ok=ledgers[:,:,JUDGE.index("success")]
    physical=ok.reshape(-1,4,20)
    static=physical[:,:,:8].reshape(-1,4,4,2)
    latest=physical[:,:,8:].reshape(-1,4,2,3,2)
    by_scene=physical.sum((1,2),dtype=np.int32)
    summary=dict(histories=len(cover),n=ok.size,passed=int(ok.sum()),covered=int(cover.sum()),
                 both=int(correct.sum()),both_without_cover=int((~cover&correct).sum()),
                 static=int(static.sum()),static_total=static.size,
                 static_strict=int(static.all((1,2)).sum()),static_groups=len(static)*2,
                 revised=int(latest.sum()),revised_total=latest.size,
                 first_to_second=int(latest[:,:,0].sum()),second_to_first=int(latest[:,:,1].sum()),
                 pre2=int(latest[:,:,:,0].sum()),pre6=int(latest[:,:,:,1].sum()),
                 pre8=int(latest[:,:,:,2].sum()),all20=int(ok.all(1).sum()),
                 by_scene=by_scene.tolist())
    for label in ("wrong","early","late","old_ups","stop_ups","stop_extras","committed_before_revision",
                  "terminal_before_revision","post_commit_moves","overdue_commands"):
        summary[label]=int(ledgers[:,:,JUDGE.index(label)].sum())
    return summary


def diagnostics(ps,reward,evidence):
    n=len(ps)//4
    # Effects of choosing the same temporal pair in all histories, as in training.
    vi=reward.reshape(n,4,len(PAIRS)).sum(1)
    membership=np.zeros((n,24,2),bool)
    for s,p in enumerate(ps[::4]):
        for k,t in enumerate(p.evidence):membership[s,list(t),k]=True
    full=membership[:,PAIRS].any(2).all(-1)
    check(full.any(-1).all(),"No complete event pair")
    lower=np.where(full,vi,1000).min(-1)
    upper=np.where(full,vi,-1).max(-1)
    best=vi.max(-1)
    complete_multiple=full.sum(-1)>1
    # The response tensor is indexed by (history, first-side, second-side, timeline).
    table=evidence[:,:,:,JUDGE.index("success")].reshape(len(ps),2,2,20).astype(np.int32)
    interaction=table[:,0,0]+table[:,1,1]-table[:,0,1]-table[:,1,0]
    return dict(scenes=n,full_range_total=int((upper-lower).sum()),
                full_different=int((upper>lower).sum()),full_multiple=int(complete_multiple.sum()),
                maximum_beats_full=int((best>upper).sum()),pair_widths=(upper-lower).tolist(),
                nonadditive=[int((interaction[:,x]!=0).sum()) for x in range(20)])


def runners():
    for k,seed in enumerate(SEEDS):
        bundle=load_action_writer(ROOT/f"{seed}.pt")
        for method in POLICIES:
            yield method,seed,k,bundle
    for method in FIXED+ORACLES:
        yield method,0,0,None


def fit_domain(out,ps,key,reader,factory,atlas):
    folder=out/key
    folder.mkdir()
    answers=combos(ps,reader)
    selected,gain=oracle_choices(answers,atlas[2])
    dist=diagnostics(ps,gain,atlas[2])
    file=folder/"all_pairs.npz"
    np.savez_compressed(file,answers=answers,success=gain)
    summary=dict(candidate_reads=answers.size,possible_outcomes=answers.size*20,
                 sha256=sha(file),effects=dist,arms={})
    for method,seed,k,bundle in runners():
        idx=(selected[method] if method in ORACLES else choose(bundle,reader,method,ps))
        result=policy_measure(factory,reader,ps,method,key,k,idx,answers,atlas)
        pair_id,code,coverage,correct,ledgers,tested=result
        metrics=scores(ledgers,coverage,correct)
        tag=f"{method}_{seed}"
        file=folder/(tag+".npz")
        np.savez_compressed(file,indices=idx.astype(np.int16),pair=pair_id,answer=code,
                            coverage=coverage,correct=correct,ledger=ledgers,audit=tested.astype(np.int16))
        summary["arms"][tag]=dict(method=method,seed=seed,sha256=sha(file),**metrics,
                                  actor_trials=len(tested)*20,single_check=1)
        print(key,tag,"audited",len(tested)*20,flush=True)
    check(len(summary["arms"])==len(POLICIES)*3+len(FIXED+ORACLES),"Incomplete policy set")
    dump(folder/"result.json",summary)
    return summary


def contrast(a,b,mix):
    # A fixed baseline is broadcast across paired initializations only in this calculation.
    arr_a=np.asarray(a,dtype=np.int32)
    arr_b=np.asarray(b,dtype=np.int32)
    delta=(arr_a-arr_b).sum(0)
    n=delta.shape[0]
    den=n*80*len(arr_a)*mix
    idx=np.random.default_rng(BOOT).integers(n,size=(2000,n))
    ci=np.percentile(delta[idx].sum(1)/den,[2.5,97.5])
    return dict(net=int(delta.sum()),base=den,delta=float(delta.sum()/den),
                low=float(ci[0]),high=float(ci[1]),win=int((delta>0).sum()),
                tie=int((delta==0).sum()),loss=int((delta<0).sum()))


def aggregate(folder):
    records={}
    rates=[]
    pairs=[]
    per_scene=[]
    for d in DOMAINS:
        data=load_json(folder/d/"result.json")
        records[d]=dict()
        for tag,summary in data["arms"].items():
            rates.append(dict(domain=d,**{k:z for k,z in summary.items() if k!="by_scene" and k!="sha256"}))
            for i,passed in enumerate(summary["by_scene"]):
                per_scene.append(dict(domain=d,method=summary["method"],seed=summary["seed"],scene=i,ok=passed))
            records[d].setdefault(summary["method"],[]).append(summary["by_scene"])
    for target in ("mixed",)+DOMAINS:
        domains=DOMAINS if target=="mixed" else (target,)
        for lhs,rhs in (("action_pair","coverage_pair"),("action_ordered","coverage_ordered"),
                        ("action_pair","action_ordered"),("coverage_pair","coverage_ordered"),
                        *(("action_pair",base) for base in FIXED+ORACLES)):
            a=np.sum([np.asarray(records[d][lhs],np.int32) for d in domains],axis=0)
            b=np.sum([np.asarray(records[d][rhs],np.int32) for d in domains],axis=0)
            pairs.append(dict(domain=target,left=lhs,right=rhs,**contrast(a,b,len(domains))))
    write_rows(folder/"rates.csv",rates)
    write_rows(folder/"paired.csv",pairs)
    write_rows(folder/"scenes.csv",per_scene)
    return {key:sum(x[key] for x in rates) for key in ("n","actor_trials","single_check")}


def validate_atlas(ps,atlas):
    commands,proposals,ledger=atlas
    n=len(ps)
    check(commands.shape==proposals.shape==(n,4,20,HORIZON),"Missing motion commands")
    check(ledger.shape==(n,4,20,len(JUDGE)),"Missing motion outcomes")
    check(0<=commands.min()<=commands.max()<=4 and 0<=proposals.min()<=proposals.max()<=4,"Bad command")
    for row,p in enumerate(ps):
        for head in range(4):
            for branch in range(20):
                expected=reconstruct(p,branch,commands[row,head,branch])
                check(np.array_equal(ledger[row,head,branch],expected),"Command-to-effect replay failed")
    return n*4*20


def evaluation_plan():
    for k,seed in enumerate(SEEDS):
        for name in POLICIES:yield name,seed,k
    for name in FIXED+ORACLES:yield name,0,0


def verify(out):
    state=load_json(out/"run.json")
    n=state["n_scenes"]
    split=state["split"]
    first=state["first"]
    check(tuple(state["ledger_fields"])==JUDGE and state["missing"]==NONE,"Different ledger")
    check(sha(out/"atlas.npz")==state["atlas_sha"],"Command cache checksum")
    raw=world_list(split,first,n,"clear")
    with np.load(out/"atlas.npz",allow_pickle=False) as data:
        atlas=tuple(data[k] for k in ("commands","proposals","ledger"))
    physical=validate_atlas(raw,atlas)
    check(physical==state["physical"],"Physical count")
    counts=Counter()
    rows=np.arange(4*n)
    for domain in DOMAINS:
        folder=out/domain
        ps=world_list(split,first,n,domain)
        check(inputs(ps,raw)==state["inputs"][domain],"Changed screen manifest")
        summary=load_json(folder/"result.json")
        check(sha(folder/"result.json")==state["domain_sha"][domain],"Domain checksum")
        check(sha(folder/"all_pairs.npz")==summary["sha256"],"Candidate checksum")
        with np.load(folder/"all_pairs.npz",allow_pickle=False) as pairs:
            answers=pairs["answers"]
            oracle,gains=oracle_choices(answers,atlas[2])
            check(np.array_equal(gains,pairs["success"]),"Wrong exhaustive results")
            check(gains.shape==(n*4,276),"Candidate count drift")
            check(diagnostics(ps,gains,atlas[2])==summary["effects"],"Diagnostic drift")
            counts["reads"]+=gains.size
        for method,seed,k in evaluation_plan():
            tag=f"{method}_{seed}"
            scores_on_disk=summary["arms"][tag]
            file=folder/(tag+".npz")
            check(sha(file)==scores_on_disk["sha256"],"Policy checksum")
            with np.load(file,allow_pickle=False) as data:
                idx=data["indices"]
                check(np.array_equal(PAIRS[data["pair"]],idx),"Pair disagreement")
                if method in ORACLES:check(np.array_equal(oracle[method],idx),"Oracle selection drift")
                pred=answers[rows,data["pair"]]
                coverage=event_coverage(ps,idx).all(1)
                correct=(rows%4==pred)
                expected=atlas[2][rows,pred]
                check(np.array_equal(data["answer"],pred) and np.array_equal(data["ledger"],expected),
                      "Selected prediction or true physical outcome drift")
                check(np.array_equal(data["coverage"],coverage) and np.array_equal(data["correct"],correct),
                      "Coverage is different")
                sampled=audit_indices(n,method,domain,k)
                check(np.array_equal(data["audit"],sampled),"Sampling changed")
                metrics=scores(expected,coverage,correct)
                check(all(value==scores_on_disk[field] for field,value in metrics.items()),"Bad metric")
                check(scores_on_disk["actor_trials"]==20*len(sampled),"Physical audit count")
                counts["n"]+=len(ps)*20
                counts["actor_trials"]+=20*len(sampled)
                counts["single_check"]+=1
    check(all(value==state[field] for field,value in counts.items()),"Summary count drift")
    for name,digest in state["summary_sha"].items():
        check(sha(out/name)==digest,"Summary table drift")
    print("Verified",physical,"base trajectories",dict(counts))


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
    if out.exists():parser.error("Keep existing trials. Choose a fresh output path")
    base=manifest()
    check(load_json(ROOT/"trained.json")["weights"]=={f"{s}.pt":sha(ROOT/f"{s}.pt") for s in SEEDS},
          "Unregistered weight file")
    if args.mode=="lock":
        out.parent.mkdir(parents=True,exist_ok=True)
        dump(out,base)
        print("Evaluation lock",sha(out))
        return
    dev=args.mode=="dev"
    if not dev:
        check(args.lock is not None and load_json(args.lock)==base,"Missing or different lock")
    split,first,n=("dev",82000,4) if dev else ("regular",FIRST,SCENES)
    out.mkdir(parents=True)
    state=dict(manifest=base,n_scenes=n,split=split,first=first,ledger_fields=JUDGE,missing=NONE,
               inputs={},domain_sha={})
    dump(out/"start.json",state)
    try:
        reader=load_shared(MEMORY)
        factory=load_controller(MOTOR,memory=reader,mode="neural",device="cpu")
        raw=world_list(split,first,n,"clear")
        state["inputs"]["clear"]=inputs(raw,raw)
        atlas=control_map(factory,raw)
        np.savez_compressed(out/"atlas.npz",commands=atlas[0],proposals=atlas[1],ledger=atlas[2])
        state["atlas_sha"]=sha(out/"atlas.npz")
        state["physical"]=n*4*4*20
        state["reads"]=0
        for domain in DOMAINS:
            ps=raw if domain=="clear" else world_list(split,first,n,domain)
            state["inputs"][domain]=inputs(ps,raw)
            summary=fit_domain(out,ps,domain,reader,factory,atlas)
            state["domain_sha"][domain]=sha(out/domain/"result.json")
            state["reads"]+=summary["candidate_reads"]
        state.update(aggregate(out))
        state["summary_sha"]={name:sha(out/name) for name in ("rates.csv","paired.csv","scenes.csv")}
        check(state["reads"]==3*n*4*276,"Candidate count")
        check(state["n"]==3*(len(POLICIES)*len(SEEDS)+len(FIXED)+len(ORACLES))*n*4*20,
              "Scored branch count")
        check(base==manifest(),"Registration drift during run")
        dump(out/"run.json",state)
        print("Candidate inputs",state["reads"],"selected logical trials",state["n"],
              "executed",state["physical"],"+",state["actor_trials"],"+",state["single_check"])
    except Exception as exc:
        dump(out/"failure.json",dict(error=type(exc).__name__,message=str(exc)))
        raise


if __name__=="__main__":
    main()
