"""Second, independent protocol. Three full replacement messages, one non-preemptive worker."""
from __future__ import annotations

import argparse
import itertools
import json
import os
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch

from .control import load_controller
from .language import BRANCHES, INTENTS, PERIOD_NS, freeze
from .language_queue import POLICIES, SingleServer
from .language_run import CONTROL, MEMORY, ROOT, CONTEXT, WARMUP, protocol, sha, wait_until
from .language_worker import SemanticProcess
from .memory import load_memory
from .scenario import Episode, FIRST, HORIZON, TICK_MS


ORDERS = dict(first="请把正在拖动的副本放到第一次亮过的卡片上。",
              second="请把正在拖动的副本放到第二次亮过的卡片上。",
              hold="暂停这次拖动，保持鼠标按下，不要松手，等下一条要求。",
              cancel="取消这次拖动，撤回副本，不要留下拷贝。")
SCHEDULES = {"burst":(2,3,4),"spaced":(1,6,11)}
SEED = 731282


def designs(mock=False):
    rng=np.random.default_rng(SEED)
    triples=list(itertools.permutations(ORDERS,3))
    order=rng.permutation(len(triples))
    for rank,index in enumerate(order):
        if mock and rank>0:
            break
        for timing in rng.permutation(list(SCHEDULES)).tolist():
            for mode in rng.permutation(POLICIES).tolist():
                yield rank,triples[index],timing,mode


def registration():
    home=Path(__file__).resolve().parent
    return dict(base=protocol(), versions={n:sha(home/n) for n in
                ("language_queue.py","language_burst.py","language_burst_score.py")},
                study=sha(ROOT/"research/REVISION_LANGUAGE_BURST_REGISTER.zh-CN.md"),
                seed=SEED, policies=list(POLICIES), requests=ORDERS,
                schedule={k:list(v) for k,v in SCHEDULES.items()})


def _relative(rows, start):
    for row in rows:
        for content in (row,row["result"]):
            if content is None:
                continue
            for k,v in content.items():
                if k.endswith("_ns") and v is not None:
                    content[k]=v-start
    return rows


def act(memory,factory,buffers,worker,ticks,mode,texts):
    envs=[Episode(buffers[h][0],FIRST,s) for h,s in BRANCHES]
    images=np.stack([buffers[h][1] for h,_ in BRANCHES])
    times=np.stack([buffers[h][2] for h,_ in BRANCHES])
    previous=np.zeros(len(envs),dtype=np.int64)
    events=dict(zip(ticks,texts,strict=True))
    server=SingleServer(worker,CONTEXT,mode)
    active="first"
    log=[]
    start=perf_counter_ns()
    try:
        for t in range(HORIZON):
            wait_until(start+t*PERIOD_NS)
            arriving=[events[t]] if t in events else []
            cutoff,new,waiting,version,adopted=server.tick(t,arriving)
            rgb=np.stack([e.rgb() for e in envs])
            if t==0:
                logits=memory.batch_read(images,times,rgb)
                motor=factory.batch_from_logits(logits,[FIRST]*len(envs))
            if new is not None:
                active=new
                request=INTENTS[active]
                if request is not None:
                    motor.revise([request]*len(envs))
            guarded=motor(rgb,np.full(len(envs),t*TICK_MS),previous)
            actual=np.zeros_like(guarded) if waiting or active=="unsure" else guarded
            sent=perf_counter_ns()
            for e,command in zip(envs,actual):
                e.advance(int(command))
            previous=actual.copy()
            log.append(dict(tick=t,cutoff_ns=cutoff-start,sent_ns=sent-start,
                            newest=version,used=adopted,waiting=waiting,active=active,
                            proposed=motor.last_proposal.tolist(),guarded=guarded.tolist(),
                            dispatched=actual.tolist(),scores=motor.last_scores.tolist()))
        wait_until(start+HORIZON*PERIOD_NS)
        end=perf_counter_ns()
    finally:
        jobs=server.drain()
    drained=perf_counter_ns()
    return dict(log=log, jobs=_relative(jobs,start), initial_read=logits.tolist(), cache_ms=times.tolist(),
                control_deadline_ns=HORIZON*PERIOD_NS, horizon_observed_ns=end-start,
                queue_drained_ns=drained-start, rejected_replies=server.queue.rejected)


def run(args):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    recipe=registration()
    if args.mode=="real" and (not args.lock or json.loads(args.lock.read_text(encoding="utf8"))!=recipe):
        raise RuntimeError("Weights or code changed after L2 registration")
    args.out.mkdir(exist_ok=False,parents=True)
    (args.out/"protocol.json").write_text(json.dumps(recipe,indent=2,ensure_ascii=False)+"\n",encoding="utf8")
    if args.mode=="lock":
        return
    mock=args.mode=="mock"
    factory=load_controller(CONTROL)
    memory=load_memory(MEMORY)
    previous_rank=None
    filename=args.out/"runs.jsonl"
    with SemanticProcess(None if mock else args.model,mock_ms=145 if mock else None) as worker:
        for example in WARMUP:
            worker.request(CONTEXT,example).result(timeout=60)
        with filename.open("x",encoding="utf8") as output:
            for i,(rank,script,timing,method) in enumerate(designs(mock)):
                if rank!=previous_rank:
                    seed=50000+rank
                    buffers=freeze(memory,seed)
                    previous_rank=rank
                    if rank%4==0:
                        worker.guard()
                        print("L2 scripts complete",rank,flush=True)
                observations=act(memory,factory,buffers,worker,SCHEDULES[timing],method,
                                 tuple(ORDERS[s] for s in script))
                record=dict(rank=rank,seed=seed,script=list(script),timing=timing,method=method,**observations)
                output.write(json.dumps(record,allow_nan=False,separators=(",",":"))+"\n")
                output.flush()
        worker.guard()
    info=dict(mode=args.mode,count=i+1,worker=worker.info,trace_sha256=sha(filename))
    (args.out/"summary.json").write_text(json.dumps(info,indent=2)+"\n",encoding="utf8")
    print("L2 completed",i+1,flush=True)


def main():
    os.environ.update(OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",
                      TOKENIZERS_PARALLELISM="false",HF_HUB_OFFLINE="1",USE_HUB_KERNELS="0")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode",choices=("lock","mock","real"),required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--lock",type=Path)
    parser.add_argument("--model",type=Path,default=ROOT/"models/Qwen3.5-4B")
    run(parser.parse_args())


if __name__=="__main__":
    main()
