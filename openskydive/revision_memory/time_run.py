"""T1 timed two-clock intervention. One language result and one sampling edge per utterance."""
from __future__ import annotations

import argparse
from functools import lru_cache
import json
import os
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch

from .clock_scene import make_clock_scene
from .control import load_controller
from .language import PERIOD_NS, RECEIPTS
from .language_run import CONTEXT, CONTROL, WARMUP, sha, wait_until
from .memory_robust import load_robust
from .scenario import Episode, FIRST, HORIZON, TICK_MS, WAIT
from .time_gate import METHODS, ROOT, SEEDS, TRAINED, VISUAL, keep_streams, load_gate
from .time_train import training_contract
from .time_worker import LABELS, PROMPT_SHA, TemporalProcess


STREAMS=tuple((h,c) for h in (1,2) for c in (0,1))
BRANCHES=tuple((h,c,s) for h,c in STREAMS for s in (False,True))
BATCH=len(BRANCHES)*len(METHODS)
DEV=("问话前约一秒开始亮的那张，请把副本放过去。","目的地是头一个亮的卡片。",
     "选第二次发亮的。","先不动，别松鼠标。","撤回拖动，不要留副本。","是哪个更合适？")


def registration(weights=TRAINED):
    base=training_contract()
    lock=weights/"train-lock.json"
    if json.loads(lock.read_text(encoding="utf8"))!=base:
        raise RuntimeError("Mismatch in T1 training sources or registration")
    report=json.loads((weights/"training.json").read_text(encoding="utf8"))
    if sha(lock)!=report["lock"]:
        raise RuntimeError("Training lock changed")
    checkpoints={str(s):sha(weights/f"{s}.pt") for s in SEEDS}
    if any(report["models"][name]["sha256"]!=digest for name,digest in checkpoints.items()):
        raise RuntimeError("Training result changed")
    home=Path(__file__).resolve().parent
    runtime=("time_run.py","time_worker.py","language_worker.py","language.py","language_run.py","control.py",
             "benchmark.py","memory_reader.py")
    return dict(engine="t1-dual-clock",train=base,train_sha256=sha(lock),gate=checkpoints,
                runtime={p:sha(home/p) for p in runtime},prompt_sha256=PROMPT_SHA,labels=list(LABELS),
                methods=list(METHODS),receipts=list(RECEIPTS),period_ns=PERIOD_NS,batch=BATCH,
                formal_items=96,scene_order="bundle-rank",worker="Qwen3.5-4B",precision="bf16")


def bank(memory,seed,split):
    """Keep scene objects inside the harness. Only the public RGB/time tensors enter the writer."""
    scenes=[make_clock_scene(seed,h,c,split) for h,c in STREAMS]
    begin=perf_counter_ns()
    cache=keep_streams(memory,np.stack([s.frames for s in scenes]),np.stack([s.elapsed_ms for s in scenes]),
                       np.asarray([-int(s.times_ms[0]) for s in scenes],dtype=np.int64))
    write_ns=perf_counter_ns()-begin
    for a,b in ((0,1),(2,3)):
        left,right=cache[a],cache[b]
        if not (np.array_equal(left.indices,right.indices) and np.array_equal(left.images,right.images)
                and np.array_equal(left.uniform_ms(),right.uniform_ms())):
            raise RuntimeError("A clock pair changed the retained pixels or their indices")
    return scenes,cache,write_ns


class ClockBatch:
    """Four methods by eight physical branches. The only request at construction is FIRST."""
    def __init__(self,memory,factory,frozen,receipt):
        if receipt not in RECEIPTS:
            raise ValueError("Unregistered receipt")
        scenes,self.cache,_=frozen
        self.receipt=receipt
        self.memory=memory
        self.factory=factory
        self.envs=[Episode(scenes[i//2],FIRST,swap)
                   for _ in METHODS for i,(_,_,swap) in enumerate(BRANCHES)]
        self.previous=np.full(BATCH,WAIT,dtype=np.int64)
        self.ready=self.answer=self.decisions=self.goals=None
        self.log=[]

    def step(self,gate,answer=None,delay_ns=None):
        t=len(self.log)
        if (t>=HORIZON or (answer is not None and
                (t<self.receipt or self.ready is not None or answer not in LABELS or delay_ns is None))):
            raise ValueError("Unreachable decision or admission")
        start=perf_counter_ns()
        rgb=np.stack([env.rgb() for env in self.envs])
        if t==0:
            images=np.stack([v.images for v in self.cache])
            stamps=np.stack([v.stamps for v in self.cache])
            self.readout=self.memory.batch_read(images,stamps,rgb[:len(BRANCHES):2])
            tiled=np.tile(np.repeat(self.readout,2,axis=0),(len(METHODS),1,1))
            self.motor=self.factory.batch_from_logits(tiled,[FIRST]*BATCH)
        gate_ns=0
        if answer is not None:
            self.ready,self.answer=t,answer
            if answer=="time":
                before=perf_counter_ns()
                self.decisions=gate.evaluate(self.cache,self.receipt,delay_ns)
                self.goals=self.decisions[0]
                gate_ns=perf_counter_ns()-before
            elif answer!="unsure":
                self.goals=np.full((len(METHODS),len(STREAMS)),LABELS.index(answer),dtype=np.int64)
            if self.goals is not None:
                self.motor.revise(np.repeat(self.goals.reshape(-1),2))
        pending=t>=self.receipt and self.ready is None
        guarded=self.motor(rgb,np.full(BATCH,t*TICK_MS),self.previous)
        actual=np.zeros_like(guarded) if pending or self.answer=="unsure" else guarded.copy()
        sent=perf_counter_ns()
        for env,command in zip(self.envs,actual,strict=True):
            env.advance(int(command))
        end=perf_counter_ns()
        self.log.append((self.motor.last_proposal.copy(),guarded,actual,self.motor.last_scores.copy(),
                         start,sent,end,pending,gate_ns))
        self.previous=actual.copy()

    def episodes(self,gate,delay_ns,arrival=0,*,details=False):
        if len(self.log)!=HORIZON:
            raise ValueError("Incomplete run")
        # This fallback is an offline diagnostic after the physical episode closes. In particular,
        # a non-temporal or late answer cannot cause an in-episode clock selection.
        decisions=self.decisions if self.decisions is not None else gate.evaluate(self.cache,self.receipt,delay_ns)
        choices,offsets,votes=decisions
        zero=gate.votes(np.zeros((1,2))).mean(1).argmax(-1).item()
        rows=[]
        for i in range(BATCH):
            method,j=divmod(i,len(BRANCHES))
            h,c,swap=BRANCHES[j]
            stream=j//2
            k=self.cache[stream]
            goal=None if self.goals is None else int(self.goals[method,stream])
            row=dict(role=METHODS[method],history=h,clock=c,swap=swap,receipt_tick=self.receipt,
                     available_tick=self.ready,pending=[v[7] for v in self.log],
                     goal=goal,selection=int(choices[method,stream]),no_clock=int(zero),
                     delta_ms=offsets[method,stream].tolist(),votes=votes[method,stream].tolist(),
                     initial_read=self.readout[stream].tolist(),cache_ms=k.stamps.tolist(),
                     cache_indices=k.indices.tolist(),uniform_ms=k.uniform_ms().tolist())
            for a,name in enumerate(("proposals","guarded","actions")):
                row[name]=[int(r[a][i]) for r in self.log]
            if details:
                row.update(scores=[r[3][i].tolist() for r in self.log],start_ns=[r[4]-arrival for r in self.log],
                           sent_ns=[r[5]-arrival for r in self.log],advanced_ns=[r[6]-arrival for r in self.log],
                           gate_ns=[r[8] for r in self.log])
            rows.append(row)
        return rows


@lru_cache(maxsize=2)
def _cache(memory,seed,split):
    return bank(memory,seed,split)


def replay_time(memory,factory,gate,seed,split,receipt_tick,available_tick,prediction,host_ready_ns):
    """Independent resimulation with fixed semantic activation. Returns 4 x 8 ordered rows."""
    if prediction not in LABELS or (available_tick is not None and not receipt_tick<=available_tick<HORIZON):
        raise ValueError("Invalid semantic observation")
    batch=ClockBatch(memory,factory,_cache(memory,seed,split),receipt_tick)
    for t in range(HORIZON):
        batch.step(gate,prediction if t==available_tick else None,
                   host_ready_ns if t==available_tick else None)
    return batch.episodes(gate,host_ready_ns)


def timed(worker,item,rank,memory,factory,gate,frozen):
    identifier,context,text=item
    groups=[ClockBatch(memory,factory,frozen,r) for r in RECEIPTS]
    shared=max(RECEIPTS)
    slots=HORIZON+shared-min(RECEIPTS)
    future=answer=None
    boundaries=[]
    base=perf_counter_ns()
    for step in range(slots):
        wait_until(base+step*PERIOD_NS)
        edge=perf_counter_ns()
        boundaries.append(edge)
        if step==shared:
            arrival=edge
            future=worker.request(context,text)
        if future is not None and answer is None and future.done():
            fresh=future.result()
            if fresh["host_ready_ns"]<=edge:
                answer=fresh
        for group in groups:
            t=step-shared+group.receipt
            if not 0<=t<HORIZON:
                continue
            assert t==len(group.log)
            if answer is not None and group.ready is None:
                group.step(gate,answer["prediction"],answer["host_ready_ns"]-arrival)
            else:
                group.step(gate)
    wait_until(base+slots*PERIOD_NS)
    end=perf_counter_ns()
    result=dict(future.result(timeout=60))
    for key in ("worker_start_ns","worker_done_ns","host_ready_ns"):
        result[key]-=arrival
    assert 0<=result["worker_start_ns"]<=result["worker_done_ns"]<=result["host_ready_ns"]
    records=[e for group in groups for e in group.episodes(gate,result["host_ready_ns"],arrival,details=True)]
    return dict(id=identifier,rank=rank,seed=rank,mode="clock",episodes=records,**result,
                latency_ms=result["host_ready_ns"]/1e6,scheduled_arrival_error_ns=arrival-base-shared*PERIOD_NS,
                decision_ns=[t-arrival for t in boundaries],elapsed_ns=end-base,write_ns=frozen[2])


def timing(row):
    delay=row["scheduled_arrival_error_ns"]
    misses=0
    largest=0
    for step,edge in enumerate(row["decision_ns"]):
        ends=[]
        for item in row["episodes"]:
            local=step-max(RECEIPTS)+item["receipt_tick"]
            if 0<=local<HORIZON:
                ends.append(item["advanced_ns"][local])
        misses+=int(max(ends)+delay>(step+1-max(RECEIPTS))*PERIOD_NS)
        largest=max(largest,max(ends)-edge)
    return misses,largest/1e6


def read_items(path):
    data=json.loads(path.read_text(encoding="utf8"))
    if (set(data)!={"context","items"} or data["context"]!=CONTEXT or not isinstance(data["items"],list)
            or len(data["items"])!=96):
        raise ValueError("Expected one common background and 96 unlabeled requests")
    rows=[]
    for item in data["items"]:
        if set(item)!={"id","text"} or not all(isinstance(s,str) and 0<len(s)<=1024 for s in item.values()):
            raise ValueError("Only anonymous identifiers and messages are permitted")
        rows.append((item["id"],data["context"],item["text"]))
    if len(set(r[0] for r in rows))!=len(rows):
        raise ValueError("Repeated identifier")
    return rows


def validate(row,memory,factory,gate):
    assert len(row["episodes"])==2*BATCH
    for r in RECEIPTS:
        episodes=[e for e in row["episodes"] if e["receipt_tick"]==r]
        available=episodes[0]["available_tick"]
        fixed=replay_time(memory,factory,gate,row["seed"],"dev",r,available,row["prediction"],row["host_ready_ns"])
        for live,repeat in zip(episodes,fixed,strict=True):
            for key,value in repeat.items():
                if live[key]!=value:
                    raise RuntimeError(f"Fixed-activation replay diverged at {key}")
            if available is not None:
                assert live["start_ns"][available]>=row["host_ready_ns"]
            assert not any(live["actions"][r:available])
            if row["prediction"]=="unsure":
                assert not any(live["actions"][r:])
        # Equal-frame control must never distinguish paired clocks in this RGB-only environment.
        for h in (1,2):
            for swap in (False,True):
                pair=[e for e in episodes if e["role"]=="uniform" and e["history"]==h and e["swap"]==swap]
                for key in ("actions","guarded","proposals","selection","cache_indices"):
                    assert pair[0][key]==pair[1][key],key


def run(args):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    recipe=registration(args.weights)
    if args.mode=="formal":
        if not args.inputs or not args.lock:
            raise ValueError("Need the anonymized file and locked recipe")
        if json.loads(args.lock.read_text(encoding="utf8"))!=recipe:
            raise RuntimeError("T1 runtime or checkpoint changed")
    elif args.inputs or args.lock:
        raise ValueError("External messages are restricted to formal mode")
    args.out.mkdir(exist_ok=False,parents=True)
    (args.out/"protocol.json").write_text(json.dumps(recipe,indent=2)+"\n",encoding="utf8")
    if args.mode=="lock":
        return
    fake=args.mode=="mock"
    split="formal" if args.mode=="formal" else "dev"
    items=read_items(args.inputs) if args.mode=="formal" else [
        (f"demo{i}",CONTEXT,text) for i,text in enumerate(DEV)]
    memory=load_robust(VISUAL,"full_aug")
    factory=load_controller(CONTROL)
    gate=load_gate(args.weights)
    warm=ClockBatch(memory,factory,bank(memory,31,"dev"),4)
    for t in range(HORIZON):
        warm.step(gate,"time" if t==7 else None,145000000 if t==7 else None)
    path=args.out/"traces.jsonl"
    start=perf_counter_ns()
    overruns=0
    maxima=[]
    delays=[]
    writers=[]
    with TemporalProcess(None if fake else args.model,mock_ms=145 if fake else None) as worker:
        for text in WARMUP:
            worker.request(CONTEXT,text).result(timeout=60)
        with path.open("x",encoding="utf8") as trace:
            for rank,item in enumerate(items):
                if rank%8==0:
                    worker.guard()
                    print("T1 completed",rank,flush=True)
                frozen=bank(memory,rank,split)
                row=timed(worker,item,rank,memory,factory,gate,frozen)
                trace.write(json.dumps(row,allow_nan=False,ensure_ascii=False,separators=(",",":"))+"\n")
                trace.flush()
                if args.mode!="formal":
                    validate(row,memory,factory,gate)
                count,maximum=timing(row)
                overruns+=count
                maxima.append(maximum)
                writers.append(row["write_ns"]/1e6)
                delays.append(row["latency_ms"])
        worker.guard()
    result=dict(mode=args.mode,worker=worker.info,messages=len(items),trace_sha256=sha(path),
                slot_overruns=overruns,slot_work_max_ms=max(maxima),
                language_ms_p50_p95_max=np.percentile(delays,[50,95,100]).tolist(),
                history_write_ms_p50_p95_max=np.percentile(writers,[50,95,100]).tolist(),
                elapsed_seconds=(perf_counter_ns()-start)/1e9)
    (args.out/"summary.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    print(json.dumps(result),flush=True)


def main():
    os.environ.update(OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",
                      TOKENIZERS_PARALLELISM="false",HF_HUB_OFFLINE="1",USE_HUB_KERNELS="0")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode",choices=("mock","dev","formal","lock"),required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--model",type=Path,default=ROOT/"models/Qwen3.5-4B")
    parser.add_argument("--weights",type=Path,default=TRAINED)
    parser.add_argument("--inputs",type=Path)
    parser.add_argument("--lock",type=Path)
    run(parser.parse_args())


if __name__=="__main__":
    main()
