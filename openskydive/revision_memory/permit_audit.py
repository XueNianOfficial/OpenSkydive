"""Independent closed-loop M6 evaluation. The controller never receives oracle fields."""
from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
from itertools import product
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

from .control import load_controller
from .eval_robust import camera, new_clock
from .memory_episode import make_episode
from .memory_robust import load_robust
from .permit import ARMS, MODELS, SEEDS, load_permit
from . import permit_audit_report as audit
from .scenario import Episode, HORIZON, TICK_MS, UP, WAIT
from .score_language_fast import check, digest, read, save, tabulate

PKG = Path("openskydive/revision_memory")
WRITER = Path("artifacts/memory/robust/79501.pt")
CONTROL = Path("artifacts/control/locked_731229/full.pt")
FOLDERS = {"main":Path("artifacts/permit/train01"), "smooth":Path("artifacts/permit/smooth01")}
DEV = (313100,4)
FORMAL = (315000,48)
PLAN = "dcfff433cd6ffe95ff9c6cb8220075d503e25390585fbb5feb00cd64ea4bd0f1"
SUPPLEMENT = "16afd72ae9243e5ca3ca387130d00c7f7145ecf1bde16465236a9f95ea6977c8"
BATCH = 96
THREADS = 3
GREEN = np.array([53,224,111],dtype=np.uint8)[:,None,None]
TOP = np.array([25,39,57],dtype=np.uint8)[:,None,None]


def manifest(group):
    folder = FOLDERS[group]
    files = [PKG/(name+".py") for name in (
        "benchmark","scenario","memory","memory_episode","memory_robust","memory_reader","memory_shared",
        "eval_robust","eval_transform","run_eval","control","permit","permit_audit","permit_audit_report",
        "score_language_fast")]
    files += [Path("tests/test_revision_permit_audit.py"), WRITER, CONTROL,
              WRITER.parent/"lock.json", WRITER.parent/"trained.json", CONTROL.parent/"train.json"]
    main = Path("research/REVISION_EVAL_PERMIT_PLAN.zh-CN.md")
    check(digest(main) == PLAN, "Original preregistration changed")
    files.append(main)
    if group == "smooth":
        plan = Path("research/REVISION_EVAL_PERMIT_SMOOTH_PLAN.zh-CN.md")
        check(digest(plan) == SUPPLEMENT, "Smooth preregistration changed")
        files.append(plan)
    trained = read(folder/"trained.json")
    check(trained["lock"] == digest(folder/"lock.json"), "Invalid training lock")
    training_lock = read(folder/"lock.json")
    if group == "smooth":
        base = FOLDERS["main"]/"lock.json"
        source = PKG/"permit_smooth.py"
        registered = Path("research/REVISION_PERMIT_SMOOTH_REGISTER.zh-CN.md")
        check(training_lock["baseline"] == digest(base) and training_lock["shared"] == read(base)
              and training_lock["source"] == digest(source) and training_lock["plan"] == digest(registered)
              and training_lock["deployment"] == "hard_max", "Changed supplemental training protocol")
        files.extend((base,source,registered))
        training_lock = training_lock["shared"]
    for path, expected in training_lock["files"].items():
        check(digest(Path(path)) == expected,"Changed training source "+path)
    files.extend(folder/name for name in ("lock.json","trained.json","dev.json"))
    for seed in SEEDS:
        ckpt = folder/f"{seed}.pt"
        check(digest(ckpt) == trained["weights"][ckpt.name], "Invalid permit checkpoint")
        files.append(ckpt)
    robust = read(WRITER.parent/"trained.json")
    check(robust["lock"] == digest(WRITER.parent/"lock.json") and
          digest(WRITER) == robust["weights"][WRITER.name], "Incorrect M5 weights")
    control = read(CONTROL.parent/"train.json")
    check(digest(CONTROL)==next(x["sha256"] for x in control["arms"] if x["variant"]=="full"),
          "Incorrect action checkpoint")
    check(ARMS == audit.ARMS and MODELS == ARMS[-3:] and SEEDS==(89601,89602,89603),"Changed arms")
    check(HORIZON==16 and TICK_MS==50 and UP==3 and WAIT==0,"Unexpected editor protocol")
    return dict(group=group,development=list(DEV),official=list(FORMAL),batch=BATCH,device="cpu",
                arms=list(ARMS if group=="main" else MODELS),cases=list(audit.CASES),
                physical="M5 camera both + new_clock",boot=audit.BOOT,draws=10000,
                threads=torch.get_num_threads(),interop=torch.get_num_interop_threads(),
                python=sys.version.split()[0],torch=str(torch.__version__),numpy=np.__version__,
                hashes={p.as_posix():digest(p) for p in files})


def lamp(case,p):
    if case.startswith("never"):
        return 32
    if case.startswith("delayed"):
        return 10+(p.seed//4)%3
    return p.gate_tick


def position(seed):
    rng = np.random.default_rng(np.random.SeedSequence([986100,int(seed)]))
    left = int(rng.integers(2)) == 0
    return int(rng.integers(21,29) if left else rng.integers(45,54))


def screen(envs, seeds, patches):
    """The distractor changes only the observation, independently of the permit."""
    raw = np.stack([e.rgb() for e in envs])
    if envs[0].t:
        for row, x in patches:
            raw[row,:,2:7,x:x+7] = GREEN
    return camera(raw,seeds,"both")


def prepare(first,n,split):
    ps = [make_episode(s,h,split) for s in range(first,first+n) for h in (1,2)]
    seeds = np.asarray([p.seed for p in ps])
    check(all(p.prepared and len(p.frames)==24 and p.sides==divmod(p.history,2) for p in ps),
          "Incomplete or malformed prefix")
    check(all(np.array_equal(a.current,b.current) for a,b in zip(ps[::2],ps[1::2])),
          "Final pixels leak history")
    # One live write per history, not per treatment. Negative timestamps appear only at the fork.
    times = np.stack([new_clock(p.seed) for p in ps])
    elapsed = times-times[:,0:1]
    memory = load_robust(WRITER,"full_aug")
    stream = memory.new_writer(batch=len(ps))
    for t in range(24):
        image = camera(np.stack([p.frames[t] for p in ps]),seeds,"both")
        stream.push(image,elapsed[:,t])
    cache,stamps,idx = stream.snapshot()
    rows = np.arange(len(ps))[:,None]
    check(np.all(idx[:,0]<idx[:,1]) and np.array_equal(stamps,elapsed[rows,idx]),"M5 time drift")
    fork = camera(np.stack([p.current for p in ps]),seeds,"both")
    logits = memory.batch_read(cache,stamps+times[:,0:1],fork)
    check(np.isfinite(logits).all(),"Invalid M5 outputs")
    prefixes = []
    for k,p in enumerate(ps):
        x = position(p.seed)
        check((p.current[:,2:7,x:x+7] == TOP).all(),"Distractor intersects content")
        check(np.array_equal(cache[k],camera(p.frames[idx[k]],np.full(2,p.seed),"both")),"Memory altered")
        prefixes.append(dict(scene=k//2,history=p.history,lag=p.lag,flip=p.swap_tick,
                             origin=p.gate_tick,patch_x=x,index0=int(idx[k,0]),index1=int(idx[k,1]),
                             covered=int(all(idx[k,j] in p.evidence[j] for j in (0,1))),
                             correct=int(tuple(logits[k].argmax(1))==p.sides),
                             logits_sha=hashlib.sha256(logits[k].tobytes()).hexdigest()))
    return ps,fork,logits,prefixes


def single(factory, veto, p, logits, case, initial, swap, patch):
    """Scalar path exercises the public filter, including non-UPs, and the three means."""
    e = Episode(replace(p,gate_tick=lamp(case,p)),initial,swap)
    actor = factory.from_logits(logits,initial)
    prev = WAIT
    tapes = ["","",""]
    for t in range(HORIZON):
        if t==8 and (req:=audit.request(case)) is not None:
            e.revise(req)
            actor.revise(req)
        rgb = screen([e],np.asarray([p.seed]),[(0,position(p.seed))] if patch else [])
        if t==0:
            reference = rgb.copy()
        guard = actor(rgb[0],t*TICK_MS,prev)
        sensor = actor.batch.last_sensors[:,1]
        issued = int(veto.filter(np.array([guard]),rgb,reference,t,sensor)[0])
        if veto.arm in MODELS:
            values = veto.members(rgb,reference)
            check(values.shape==(3,1) and np.all((values>=0)&(values<=1)),"Invalid model probabilities")
            expected = WAIT if guard==UP and values[:,0].mean()<.5 else guard
            check(expected==issued,"Incorrect mean-vote filter")
        e.advance(issued)
        prev = issued
        for j,a in enumerate((actor.last_proposal,guard,issued)):
            tapes[j] += str(a)
    return (*tapes,int(e.finish().success))


def trajectories(factory, veto, batch, case, initial, fork, logits, observations):
    pick = np.asarray([k for k,_,_,_ in batch])
    seeds = np.asarray([p.seed for _,p,_,_ in batch])
    envs = [Episode(replace(p,gate_tick=lamp(case,p)),initial,x) for _,p,x,_ in batch]
    patches = [(j,position(p.seed)) for j,(_,p,_,yes) in enumerate(batch) if yes]
    size = len(batch)
    actor = factory.batch_from_logits(logits[pick],np.full(size,initial))
    prev = np.zeros(size,np.int64)
    committed = np.zeros(size,bool)
    tapes = np.empty((size,4,HORIZON),np.uint8)
    key = (veto.arm,initial,case,int(pick[0]))
    prefix = []
    for t in range(HORIZON):
        if t==8 and (req:=audit.request(case)) is not None:
            actor.revise(np.full(size,req))
            for e in envs:
                e.revise(req)
        rgb = screen(envs,seeds,patches)
        if t==0:
            reference = rgb.copy()
            check(np.array_equal(reference,fork[pick]),"Fork changed across conditions")
        # Consecutive groups of four are no-swap clean/patch then swap clean/patch.
        if t<4:
            before = np.asarray([t < e.p.swap_tick for e in envs[::4]])
            check(np.array_equal(rgb[::4][before],rgb[2::4][before]) and
                  np.array_equal(rgb[1::4][before],rgb[3::4][before]),"Swap leaked")
        if t<10:
            prefix.append(hashlib.sha256(rgb).digest())
        guarded = actor(rgb,np.full(size,t*TICK_MS),prev)
        check(np.array_equal(actor.issued.committed,committed),"Vetoed release reached feedback")
        actual = guarded.copy()
        active = np.flatnonzero(guarded==UP)
        tapes[:,0,t] = actor.last_proposal+48
        tapes[:,1,t] = guarded+48
        tapes[:,2,t] = ord("-")
        if len(active):
            approved = veto(rgb[active],reference[active],t,actor.last_sensors[active,1])
            tapes[active,2,t] = approved.astype(np.uint8)+48
            actual[active[~approved]] = WAIT
        tapes[:,3,t] = actual+48
        for e,a in zip(envs,actual):
            e.advance(int(a))
        prev = actual
        committed |= actual>=UP
    observations[key] = prefix
    for condition,n in ((case.split("_")[0],8),("natural",5),(case.replace("never","delayed"),10)):
        check(prefix[:n]==observations[(veto.arm,initial,condition,int(pick[0]))][:n],
              "Future permission or revision changed earlier RGB")
    rows = []
    for e,(k,p,swap,patch),trajectory in zip(envs,batch,tapes):
        v = e.finish()
        check(v.preserved and len(e.effects)==16 and all(at==j+p.lag and act==e.actions[j]
              for j,at,act,*_ in e.effects),"Effect order or content changed")
        raw,guard,allow,issued = [a.tobytes().decode("ascii") for a in trajectory]
        row = dict(scene=k//2,history=p.history,swap=swap,patch=patch,initial=initial,case=case,
                   arm=veto.arm,lag=p.lag,flip=p.swap_tick,gate=e.p.gate_tick,raw=raw,
                   guard=guard,allow=allow,issued=issued,ok=int(v.success))
        recomputed = audit.replay(row)
        check(all(getattr(v,name)==value for name,value in recomputed.items() if not name.startswith("blocked")),
              "Independent ledger mismatch")
        if k==0 and initial==0 and swap==0 and patch==1 and case in ("delayed","delayed_cancel"):
            check(single(factory,veto,p,logits[k],case,initial,swap,patch)==(raw,guard,issued,int(v.success)),
                  "Scalar and batched execution differ")
        rows.append(row)
    return rows


def execute(lock, formal, out, reference):
    start = time.perf_counter()
    first,count = FORMAL if formal else DEV
    group = lock["group"]
    out.mkdir(parents=True,exist_ok=False)
    save(out/"lock.json",lock)
    ps,fork,logits,prefixes = prepare(first,count,"regular" if formal else "dev")
    tabulate(out/"prefixes.csv",prefixes)
    if reference is not None:
        check(digest(reference/"prefixes.csv")==digest(out/"prefixes.csv"),"Changed shared history")
    factory = load_controller(CONTROL)
    gates = [load_permit(FOLDERS[group] if arm in MODELS else None,arm) for arm in lock["arms"]]
    jobs = [(k,p,x,b) for k,p in enumerate(ps) for x,b in product((0,1),repeat=2)]
    rows, observations = [], {}
    for case in audit.CASES:
        for initial in (0,1):
            for veto in gates:
                for start_row in range(0,len(jobs),BATCH):
                    batch = jobs[start_row:start_row+BATCH]
                    rows.extend(trajectories(factory,veto,batch,case,initial,fork,logits,observations))
        print(group,case,len(rows),"seconds",round(time.perf_counter()-start,2),flush=True)
    stats = audit.report(rows,group,first,count)
    tabulate(out/"actions.csv.gz",rows)
    save(out/"results.json",stats)
    parent = read(reference/"results.json") if reference is not None else None
    save(out/"contrasts.json",audit.contrasts(stats,parent,intervals=True))
    hashes = {f.name:digest(f) for f in sorted(out.iterdir()) if f.is_file()}
    cert = dict(formal=formal,rows=len(rows),preserved=len(rows),scalar_checks=2*len(gates),hashes=hashes,
                main=digest(reference/"verified.json") if reference is not None else None,
                seconds=round(time.perf_counter()-start,3))
    save(out/"verified.json",cert)
    check(manifest(group)==lock,"Source changed during evaluation")
    print(json.dumps(audit.verify(out,True,reference)),flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("dev","lock","formal"))
    p.add_argument("group",choices=tuple(FOLDERS))
    p.add_argument("--root",type=Path,default=audit.ROOT/"paired")
    p.add_argument("--expect",help="required SHA-256 of the independently approved lock for formal runs")
    args = p.parse_args()
    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(1)
    lock = manifest(args.group)
    leaf = args.root/args.group
    locked = leaf/"lock.json"
    if args.stage=="formal":
        check(args.expect and digest(locked)==args.expect and lock==read(locked),"Lock mismatch")
    if args.stage=="lock":
        check(lock==read(leaf/"dev"/"lock.json"),"Repeat dev with these exact sources")
        ref = args.root/"main"/"dev" if args.group=="smooth" else None
        audit.verify(leaf/"dev",True,ref)
        save(locked,lock)
        print("lock",digest(locked))
        return
    ref = args.root/"main"/args.stage if args.group=="smooth" else None
    if ref is not None:
        audit.verify(ref,True)
    with torch.inference_mode():
        execute(lock,args.stage=="formal",leaf/args.stage,ref)


if __name__ == "__main__":
    main()
