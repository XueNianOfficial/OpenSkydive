"""Independent paired evaluation of M2. No activation of reserved worlds in dev/lock modes."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

from .control import load_controller
from .memory_episode import make_episode
from .memory_shared import load_shared
from .run_eval import (JUDGE, NONE, Reading, alignment, check, dump, entry, evaluate_arm, group_stats,
                       replay, sha, store_block, write_rows)
from .scenario import read_cached
from .benchmark import visible_indices


ARCH = Path("openskydive/revision_memory")
WEIGHTS = Path("artifacts/memory/mixed")
PAIRS = ((49201,731229),(49202,731230),(49203,731231))
DOMAINS = ("regular","contact","long","rate","style","late")
METHODS = ("learned","additive","gap","time","diff","tag","no_pair","change","pixel","recent","full","privileged")
GRID = 48
SOURCES = ("eval_mixed.py","run_eval.py","scenario.py","benchmark.py","memory.py","memory_episode.py",
           "memory_shared.py","memory_fit_shared.py","control.py","control_double.py")
TRUTH = Path("research/REVISION_EVAL_MIXED.zh-CN.md")
SEEDS = 29122026


def motor_path(k):
    return Path(f"artifacts/control/locked_{k}/full.pt")


def manifest():
    meta = json.loads((WEIGHTS/"trained.json").read_text(encoding="utf-8"))
    check(sha(WEIGHTS/"lock.json")==meta["lock"],"Training metadata mismatch")
    for name,digest in meta["weights"].items():
        check(sha(WEIGHTS/name)==digest,"Memory mismatch")
    files = [ARCH/file for file in SOURCES]
    files += [WEIGHTS/"trained.json",WEIGHTS/"dev.json",WEIGHTS/"lock.json",
              Path("research/REVISION_MEMORY_TRAIN_MIXED_PLAN.md"),TRUTH]
    for mem,ctrl in PAIRS:
        files.extend((WEIGHTS/f"{mem}.pt",motor_path(ctrl)))
    return dict(files={p.as_posix():sha(p) for p in files},
                params=dict(domains=list(DOMAINS),pairs=[list(p) for p in PAIRS],methods=list(METHODS),
                            scenes=GRID,boot=SEEDS,draws=2000,threads=torch.get_num_threads()),
                python=sys.version.split()[0],torch=str(torch.__version__),numpy=str(np.__version__))


def check_input(parts):
    result = {}
    previous = set()
    layouts = set()
    for split, n in [("train",240),("dev",32)] + [(domain,GRID) for domain in parts]:
        here, identifiers = set(),set()
        for scene in range(n):
            for h in range(4):
                p=make_episode(scene,h,split)
                here.add(p.layout)
                identifiers.add(hashlib.sha256(p.frames).digest())
        check(len(identifiers)==4*n and not (previous&identifiers), "Cross-split RGB history collision")
        if split=="train":
            layouts=here
        result[split]=dict(n=len(identifiers),overlap=0,layouts=len(here),layout_overlap=len(here&layouts),
                           rgb_set_sha=hashlib.sha256(b"".join(sorted(identifiers))).hexdigest())
        previous.update(identifiers)
    return result


def scenes(split,n):
    ps=[make_episode(s,h,split) for s in range(n) for h in range(4)]
    alignment(ps)
    for p in ps:
        ids=visible_indices(p.frames,p.elapsed_ms)
        check(tuple(ids)==p.cue_indices and read_cached(p.frames[ids])==p.sides,"Missing visible witness")
        check(len(p.frames)==len(p.times_ms) and p.times_ms[-1]<0,"Broken sample clock")
    return ps


def write_and_read(memory,ps,method):
    """One causal batch per stream length. No future timestamp or length enters a writer call."""
    n=len(ps)
    length=len(ps[0].frames)
    elapsed=np.stack([p.elapsed_ms for p in ps])
    if method=="privileged":
        idx=np.asarray([p.cue_indices for p in ps])
    elif method=="full":
        idx=np.tile(np.arange(length),(n,1))
    else:
        writer=memory.new_writer(method,n)
        for t in range(length):
            writer.push(np.stack([p.frames[t] for p in ps]),elapsed[:,t].copy())
        payload,clock,idx=writer.snapshot()
        check(writer.state_bytes()==23088*n,"Unequal persistent tensor budget")
        check(np.array_equal(payload,np.stack([p.frames[k] for p,k in zip(ps,idx)])),"Invalid cache bytes")
        check(np.array_equal(clock,np.take_along_axis(elapsed,idx,axis=1)),"Invalid cache timestamps")
    check((idx>=0).all() and (idx<length).all() and (np.diff(idx,axis=1)>0).all(),"Invalid retention order")
    rgb=np.stack([p.frames[k] for p,k in zip(ps,idx)])
    stamps=np.stack([p.times_ms[k] for p,k in zip(ps,idx)])
    logits=memory.batch_read(rgb,stamps,np.stack([p.current for p in ps]))
    return idx,logits


def evaluate_stream(ps,memory,method):
    batches=defaultdict(list)
    for i,p in enumerate(ps):
        batches[len(p.frames)].append(i)
    keep,score=[None]*len(ps),np.empty((len(ps),2,2),np.float32)
    for destinations in batches.values():
        idx,logits=write_and_read(memory,[ps[i] for i in destinations],method)
        for i,k,z in zip(destinations,idx,logits):
            keep[i],score[i]=k,z
    # Entire first scene, fixed before accessing each domain. Record tiny differences
    # in ranking as well as those that affect decisions. Never choose between batches.
    diagnostics=dict(inspected=4,index_changed=0,head_changed=0,coverage_changed=0)
    for i in range(4):
        single,z=write_and_read(memory,[ps[i]],method)
        diagnostics["index_changed"]+=int(not np.array_equal(single[0],keep[i]))
        diagnostics["head_changed"]+=int(not np.array_equal(z[0].argmax(-1),score[i].argmax(-1)))
        diagnostics["coverage_changed"]+=int(not np.array_equal(covers(ps[i],single[0]),covers(ps[i],keep[i])))
    check(diagnostics["head_changed"]==0, "Scalar and batched readout disagree")
    return keep,score,diagnostics


def covers(p,k):
    return [any(t in k for t in pulse) for pulse in p.evidence]


def assemble(ps,keep,logits):
    # Distinguish both correct by coincidence from retaining genuinely distinct pulses.
    count=len(ps)
    coverage=np.asarray([covers(p,k) for p,k in zip(ps,keep)])
    duplicated=np.asarray([len(k)==2 and any(all(t in group for t in k) for group in p.evidence)
                           for p,k in zip(ps,keep)])
    same=np.asarray([p.sides[0]==p.sides[1] for p in ps])
    contact=np.asarray([p.evidence[0][-1]+1==p.evidence[1][0] for p in ps])
    answer=logits.argmax(-1)
    target=np.asarray([p.sides for p in ps])
    hit=target==answer
    both=hit.all(-1)
    cover=coverage.all(-1)
    strict=both.reshape(-1,4).all(1)
    strict_cover=cover.reshape(-1,4).all(1)
    check(not (cover&duplicated).any(),"Contradictory retention labels")
    stats=dict(histories=count,covered=int(cover.sum()),duplicated=int(duplicated.sum()),
               both=int(both.sum()),both_given_cover=int((both&cover).sum()),
               both_without_cover=int((both&~cover).sum()),each=hit.sum(0).tolist(),
               same_both=int((both&same).sum()),other_both=int((both&~same).sum()),
               same_covered=int((cover&same).sum()),other_covered=int((cover&~same).sum()),
               same_correct_without_cover=int((same&both&~cover).sum()),
               other_correct_without_cover=int((~same&both&~cover).sum()),
               same_contact=int((same&contact).sum()),same_contact_covered=int((same&contact&cover).sum()),
               same_contact_correct=int((same&contact&both).sum()),all_history=int(strict.sum()),
               all_covered=int(strict_cover.sum()),same_duplicate=int((duplicated&same).sum()),
               opposite_duplicate=int((duplicated&~same).sum()))
    for name in ("relevant","irrelevant"):
        changed=passed=changed_wrong=0
        for q in range(2):
            bit=(2>>q) if name=="relevant" else (1<<q)
            for i in range(count):
                if i&bit:continue
                a,b=i,i|bit
                moved=answer[a,q]!=answer[b,q]
                ok=hit[a,q] and hit[b,q]
                changed+=int(moved)
                passed+=int(ok)
                changed_wrong+=int(moved and not ok)
        stats[name]=dict(pairs=count,changed=changed,both=passed,changed_not_both=changed_wrong)
    return stats,coverage,hit,duplicated,strict,strict_cover


def assay_future(memory, p):
    for method in METHODS:
        if method in ("privileged","full","no_pair"):continue
        end=12
        # Before any receipt, clients with a different finale are byte-identical.
        clock=p.elapsed_ms
        other=p.frames.copy()
        other[end:]=p.frames[end:][::-1]
        shifted=clock.copy()
        shifted[end:]+=97
        writer=memory.new_writer(method,2)
        for t in range(len(clock)):
            writer.push(np.stack((p.frames[t],other[t])),np.array([clock[t],shifted[t]]))
            if 1<=t<end:
                for item in writer.snapshot():
                    check(np.array_equal(item[0],item[1]),"Unavailable clock/suffix leaked into prefix")


def run_pair(ps,domain,seed_pair,out,dev):
    seed,ctrl_seed=seed_pair
    wt=WEIGHTS/f"{seed}.pt"
    joint=load_shared(wt)
    ablation=load_shared(wt,ablation=True)
    assay_future(joint,ps[0])
    summary={}
    dev_key=json.loads((WEIGHTS/"dev.json").read_text(encoding="utf-8"))["results"][str(seed)] if dev else None
    for name in METHODS:
        memory=ablation if name=="no_pair" else joint
        method="additive" if name=="no_pair" else name
        keep,logits,numeric=evaluate_stream(ps,memory,method)
        stats,covered,correct,duplicate,read_all,cover_all=assemble(ps,keep,logits)
        if method in ("privileged","full","pixel"):
            check(covered.all(),"Analytic/large cache lacked both visual clues")
        if dev:
            for key,value in dev_key[name].items():
                check(stats.get(key)==value,f"Different independent dev counts {seed}/{name}/{key}")
        summary[name]=dict(**stats,checks=numeric,by_scene_read=read_all.astype(int).tolist(),
                           by_scene_cover=cover_all.astype(int).tolist())
        max_len=max(map(len,keep))
        padded=np.full((len(keep),max_len),-1,dtype=np.int16)
        for i,idx in enumerate(keep):
            padded[i,:len(idx)]=idx
        filename=out/(name+".npz")
        np.savez_compressed(filename,indices=padded,logits=logits,covers=covered,correct=correct,duplicate=duplicate)
        summary[name]["sha256"]=sha(filename)
        if name=="learned":
            reading=Reading(padded,logits,covered,correct,23088)
            factory=load_controller(motor_path(ctrl_seed),joint,device="cpu")
            block=evaluate_arm(factory,ps,reading,verify_scalar=True,scalar_memory=joint)
            check(block.direct.all() and not block.audit.any(),"All main control branches must be executed")
            closure=store_block(out/"control.npz",block,reading)
            physical=block.field("success").reshape(-1,2,4,4).all((2,3))
            closure["read_correct_action_failed"]=int((read_all[:,None]&~physical).sum())
            closure["action_passed_read_wrong"]=int((~read_all[:,None]&physical).sum())
            closure["no_coverage_read_correct"]=int((~cover_all&read_all).sum())
            dump(out/"control.json",closure)
    dump(out/"report.json",summary)
    return summary,closure


def paired(reference,other):
    ref=np.asarray(reference,dtype=np.int32)
    cmp=np.asarray(other,dtype=np.int32)
    check(ref.shape==cmp.shape and ref.shape[0]==3,"Unpaired scene arrays")
    d=(ref-cmp).sum(0)
    rng=np.random.default_rng(SEEDS)
    idx=rng.integers(0,len(d),size=(2000,len(d)))
    ci=np.percentile(d[idx].sum(1)/ref.size,[2.5,97.5])
    return dict(wins=int((d>0).sum()),losses=int((d<0).sum()),ties=int((d==0).sum()),
                numerator=int(d.sum()),denominator=ref.size,delta=float(d.sum()/ref.size),
                low=float(ci[0]),high=float(ci[1]))


def collect(root,domains):
    rows=[]
    control=[]
    comparisons=[]
    for split in domains:
        reports=[]
        for seed,motor in PAIRS:
            out=root/split/str(seed)
            report=json.loads((out/"report.json").read_text(encoding="utf-8"))
            reports.append(report)
            for arm, values in report.items():
                row=dict(domain=split,seed=seed,method=arm)
                for key,v in values.items():
                    if type(v) is int:row[key]=v
                    if isinstance(v,dict):
                        for term,count in v.items():
                            row[key+"_"+term]=count
                rows.append(row)
            summary=json.loads((out/"control.json").read_text(encoding="utf-8"))
            control.append(dict(domain=split,memory=seed,controller=motor,**{k:v for k,v in summary.items()
                                                                          if type(v) in (int,float)}))
        for arm in METHODS[1:]:
            for metric in ("by_scene_cover","by_scene_read"):
                a=[d["learned"][metric] for d in reports]
                b=[d[arm][metric] for d in reports]
                comparisons.append(dict(domain=split,other=arm,metric=metric,**paired(a,b)))
    write_rows(root/"summary.csv",rows)
    write_rows(root/"closed.csv",control)
    write_rows(root/"paired.csv",comparisons)


def verify(root):
    record=json.loads((root/"run.json").read_text(encoding="utf-8"))
    check(record["manifest"]["files"]==manifest()["files"],"Locked evaluation files differ")
    branches=streams=0
    for split in record["domains"]:
        ps=scenes(split,record["n"])
        for seed,_ in PAIRS:
            folder=root/split/str(seed)
            report=json.loads((folder/"report.json").read_text(encoding="utf-8"))
            for name in METHODS:
                path=folder/(name+".npz")
                check(sha(path)==report[name]["sha256"],"Changed readout trace")
                with np.load(path,allow_pickle=False) as stored:
                    keep=[idx[idx>=0] for idx in stored["indices"]]
                    logits=stored["logits"]
                    summary,cover,hit,dup,strict,strict_cover=assemble(ps,keep,logits)
                    check(all(report[name][k]==v for k,v in summary.items()),"Readout table mismatch")
                    check(np.array_equal(strict,report[name]["by_scene_read"]) and
                          np.array_equal(strict_cover,report[name]["by_scene_cover"]),"Changed scenario scores")
                    check(np.array_equal(stored["covers"],cover) and np.array_equal(stored["correct"],hit)
                          and np.array_equal(stored["duplicate"],dup),"Changed coverage or correctness")
                    if name=="learned":actual=logits
                    streams+=len(ps)
            path=folder/"control.npz"
            claimed=json.loads((folder/"control.json").read_text(encoding="utf-8"))
            check(sha(path)==claimed["sha256"],"Changed command record")
            with np.load(path,allow_pickle=False) as stored:
                check(np.array_equal(stored["logits"],actual),"Control did not consume actual readout")
                check(stored["direct"].all() and len(stored["actions"])==32*record["n"],"Missing physical execution")
                outcomes=stored["ledger"]
                for i,tape in enumerate(stored["actions"]):
                    s,swap,h,q=entry(i)
                    check(np.array_equal(replay(ps[4*s+h],q,swap,tape),outcomes[i]),"Queue mismatch")
                    branches+=1
                passed=outcomes[:,JUDGE.index("success")].reshape(-1,2,4,4)
                check(int(passed.sum())==claimed["passed"] and int(passed.all((2,3)).sum())==claimed["sixteen"],
                      "Control summary mismatch")
    check(streams==record["streams"] and branches==record["branches"],"Wrong final counts")
    print("Checked",streams,"readouts and",branches,"closed-loop branches")


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode",choices=("dev","lock","heldout","check"))
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--lock",type=Path)
    args=ap.parse_args()
    out=args.out
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(SEEDS)
    if args.mode=="check":
        verify(out)
        return
    if out.exists():
        ap.error("Use a new output path")
    base=manifest()
    if args.mode=="lock":
        out.parent.mkdir(parents=True,exist_ok=True)
        dump(out,base)
        print("lock",sha(out))
        return
    dev=args.mode=="dev"
    if not dev:
        check(args.lock is not None,"Held-out activation requires --lock")
        check(base==json.loads(args.lock.read_text(encoding="utf-8")),"Locked program/model drift")
    domains,n=(("dev",),32) if dev else (DOMAINS,GRID)
    out.mkdir(parents=True)
    reg=dict(manifest=base,domains=domains,n=n,streams=0,branches=0,columns=JUDGE,missing=NONE)
    dump(out/"start.json",reg)
    try:
        reg["overlap"]=check_input(() if dev else domains)
        dump(out/"inputs.json",reg)
        for domain in domains:
            ps=scenes(domain,n)
            for pair in PAIRS:
                dest=out/domain/str(pair[0])
                dest.mkdir(parents=True)
                report,control=run_pair(ps,domain,pair,dest,dev)
                reg["streams"]+=sum(r["histories"] for r in report.values())
                reg["branches"]+=control["episodes"]
                print(domain,pair[0],"independently executed",control["episodes"],flush=True)
        collect(out,domains)
        check(base==manifest(),"Files changed during evaluation")
        dump(out/"run.json",reg)
        print("Completed",reg["streams"],"readouts and",reg["branches"],"closed-loop branches")
    except Exception as exc:
        dump(out/"failure.json",dict(type=type(exc).__name__,message=str(exc)))
        raise


if __name__=="__main__":
    main()
