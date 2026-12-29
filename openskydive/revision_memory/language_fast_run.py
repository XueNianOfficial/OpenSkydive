"""L3 simultaneous policies with one background semantic reply and a common admission edge."""
from __future__ import annotations

import argparse
from functools import lru_cache
import json
import os
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch

from .control import load_controller
from .language import BRANCHES, INTENTS, PERIOD_NS, RECEIPTS, freeze
from .language_fast import DEFER, DIRECTION_MIN, ROLES, SEEDS, TRAINED, UNSAFE_MAX, Previews
from .language_fast_train import development
from .language_run import CONTROL, CONTEXT, MEMORY, ROOT, WARMUP, protocol, sha, wait_until
from .language_worker import SemanticProcess
from .memory import load_memory
from .scenario import Episode, FIRST, HORIZON, LEFT, RIGHT, TICK_MS, WAIT


ORDER = 731306
BASE_SCENE = 60000
CATEGORIES = (80,16)


def registration(weights=TRAINED):
    home = Path(__file__).resolve().parent
    return dict(engine="direction-preview-v1", base=protocol(), order=ORDER, base_scene=BASE_SCENE,
                package_sizes=list(CATEGORIES), roles=list(ROLES), direction=DIRECTION_MIN, unsafe=UNSAFE_MAX,
                method=sha(ROOT/"research/REVISION_LANGUAGE_FAST_REGISTER.zh-CN.md"),
                weights={str(s):sha(weights/f"{s}.pt") for s in SEEDS},
                scripts={n:sha(home/n) for n in ("language_fast.py","language_fast_train.py",
                                                 "language_fast_run.py","language_fast_dev.py")})


def limit_pending(guarded, sides):
    """Movement is the only preview privilege. A proposal cannot authorize release or cancel."""
    selected = ((guarded==LEFT) | (guarded==RIGHT)) & ((sides==0) | (sides==1))
    return np.where(selected, guarded, WAIT).astype(np.int64)


class FastBatch:
    """The same four physical scenes per role. No request text or fast logits until receipt."""
    def __init__(self, memory, factory, frozen, receipt_tick, roles=ROLES):
        if receipt_tick not in RECEIPTS or not roles:
            raise ValueError("Unsupported timing")
        self.memory, self.factory = memory, factory
        self.roles = tuple(roles)
        self.receipt = receipt_tick
        self.envs = [Episode(frozen[h][0], FIRST, swap) for _ in roles for h,swap in BRANCHES]
        # Branch copies across roles share precisely the same observations until the first message.
        self.images = np.stack([frozen[h][1] for h,_ in BRANCHES])
        self.stamps = np.stack([frozen[h][2] for h,_ in BRANCHES])
        self.n = len(self.envs)
        self.previous = np.zeros(self.n, np.int64)
        self.fast, self.ready, self.prediction = None, None, None
        self.log = []

    def step(self, sides=None, answer=None):
        t = len(self.log)
        if t>=HORIZON or (sides is not None)!=(t==self.receipt):
            raise ValueError("Fast predictions must enter exactly at receipt")
        if answer is not None and (self.ready is not None or t<self.receipt or answer not in INTENTS):
            raise ValueError("Invalid semantic admission")
        start = perf_counter_ns()
        rgb = np.stack([e.rgb() for e in self.envs])
        if t==0:
            self.readout = self.memory.batch_read(self.images,self.stamps,rgb[:len(BRANCHES)])
            self.motor = self.factory.batch_from_logits(np.tile(self.readout,(len(self.roles),1,1)),[FIRST]*self.n)
        if sides is not None:
            if set(sides)!=set(self.roles) or any(s not in (0,1,DEFER) for s in sides.values()):
                raise ValueError("Expected one direction per arm")
            self.fast = np.repeat([sides[key] for key in self.roles],len(BRANCHES))
            self.motor.revise(np.where(self.fast==DEFER,FIRST,self.fast))
        if answer is not None:
            self.ready, self.prediction = t, answer
            request = INTENTS[answer]
            if request is not None:
                self.motor.revise([request]*self.n)
        pending = self.fast is not None and self.ready is None
        guarded = self.motor(rgb,np.full(self.n,t*TICK_MS),self.previous)
        if pending:
            actual = limit_pending(guarded,self.fast)
        elif self.prediction=="unsure":
            actual = np.zeros_like(guarded)
        else:
            actual = guarded.copy()
        sent = perf_counter_ns()
        for env,action in zip(self.envs,actual,strict=True):
            env.advance(int(action))
        done = perf_counter_ns()
        self.log.append((self.motor.last_proposal.copy(),guarded,actual,self.motor.last_scores.copy(),
                         start,sent,done,pending))
        self.previous = actual.copy()

    def episodes(self,arrival=0,*,details=False):
        assert len(self.log)==HORIZON
        episodes=[]
        for i in range(self.n):
            arm,j = divmod(i,len(BRANCHES))
            h,swap = BRANCHES[j]
            ep=dict(role=self.roles[arm], history=h, swap=swap, receipt_tick=self.receipt,
                    fast_adopt_tick=self.receipt, available_tick=self.ready,
                    pending=[row[7] for row in self.log])
            for idx,field in enumerate(("proposals","guarded","actions")):
                ep[field]=[int(row[idx][i]) for row in self.log]
            if details:
                ep.update(scores=[r[3][i].tolist() for r in self.log],initial_read=self.readout[j].tolist(),
                          cache_ms=self.stamps[j].tolist(),start_ns=[r[4]-arrival for r in self.log],
                          sent_ns=[r[5]-arrival for r in self.log],advanced_ns=[r[6]-arrival for r in self.log])
            episodes.append(ep)
        return episodes


@lru_cache(maxsize=4)
def _history(memory,seed):
    return freeze(memory,seed)


@lru_cache(maxsize=32)
def replay_fast(memory,factory,seed,receipt_tick,available_tick,prediction,side):
    """Deterministic four-way replay. No truth labels except where the independent judge supplies a side."""
    if prediction not in INTENTS or side not in (0,1,DEFER):
        raise ValueError("Bad replay decision")
    if available_tick is not None and not receipt_tick<=available_tick<HORIZON:
        raise ValueError("Unexpected adoption tick")
    batch = FastBatch(memory,factory,_history(memory,seed),receipt_tick,roles=("replay",))
    for t in range(HORIZON):
        batch.step({"replay":side} if t==receipt_tick else None,prediction if t==available_tick else None)
    return batch.episodes()


def timed(worker,item,rank,memory,factory,frozen,preview):
    identifier, context, text = item
    batches = [FastBatch(memory,factory,frozen,r) for r in RECEIPTS]
    shared = max(RECEIPTS)
    slots = HORIZON+shared-min(RECEIPTS)
    base = perf_counter_ns()
    boundaries=[]
    future = answer = None
    for step in range(slots):
        wait_until(base+step*PERIOD_NS)
        cutoff = perf_counter_ns()
        boundaries.append(cutoff)
        if step==shared:
            arrival = cutoff
            future = worker.request(context,text)
            preview_start = perf_counter_ns()
            sides,ready,scores = preview.predict(text)
            preview_end = perf_counter_ns()
        # Even if computation finishes mid-slot, all arms consume the same semantic edge.
        if future is not None and answer is None and future.done():
            candidate = future.result()
            if candidate["host_ready_ns"]<=cutoff:
                answer = candidate
        for batch in batches:
            t = step-shared+batch.receipt
            if not 0<=t<HORIZON:
                continue
            assert len(batch.log)==t
            activate = answer is not None and batch.ready is None
            batch.step(sides if step==shared else None,answer["prediction"] if activate else None)
    wait_until(base+slots*PERIOD_NS)
    end = perf_counter_ns()
    result = dict(future.result(timeout=60))
    for key in ("worker_start_ns","worker_done_ns","host_ready_ns"):
        result[key] -= arrival
    episodes = [e for batch in batches for e in batch.episodes(arrival,details=True)]
    assert 0 <= result["worker_start_ns"] <= result["worker_done_ns"] <= result["host_ready_ns"]
    fast_ready = {k:(v-arrival if v else 0) for k,v in ready.items()}
    return dict(id=identifier,rank=rank,seed=BASE_SCENE+rank,mode="preview",episodes=episodes,**result,
                latency_ms=result["host_ready_ns"]/1e6,scheduled_arrival_error_ns=arrival-base-shared*PERIOD_NS,
                decision_ns=[t-arrival for t in boundaries],elapsed_ns=end-base,fast_roles=sides,
                fast_ready_ns=fast_ready,fast_scores=scores,preview_start_ns=preview_start-arrival,
                preview_end_ns=preview_end-arrival)


def read_items(paths):
    items=[]
    for path,n in zip(paths,CATEGORIES,strict=True):
        data=json.loads(path.read_text(encoding="utf8"))
        if set(data)!={"context","items"} or len(data["items"])!=n:
            raise ValueError("Unexpected input schema")
        for item in data["items"]:
            if set(item)!={"text","id"}:
                raise ValueError("Only anonymous messages without labels are permitted")
            row=(item["id"],data["context"],item["text"])
            if not all(isinstance(s,str) and 0<len(s)<=1024 for s in row):
                raise ValueError("Unexpected field")
            items.append(row)
    if len({r[0] for r in items})!=len(items) or len({r[1] for r in items})!=1:
        raise ValueError("Expected a common background and distinct identifiers")
    return items


def validate(row,memory,factory):
    assert len(row["episodes"])==len(ROLES)*len(BRANCHES)*len(RECEIPTS)
    for ep in row["episodes"]:
        side = row["fast_roles"][ep["role"]]
        receipt = ep["receipt_tick"]
        assert 0<=row["fast_ready_ns"][ep["role"]]<=ep["start_ns"][receipt]
        if ep["available_tick"] is not None:
            assert ep["start_ns"][ep["available_tick"]]>=row["host_ready_ns"]
        branch = BRANCHES.index((ep["history"],ep["swap"]))
        expected = replay_fast(memory,factory,row["seed"],receipt,ep["available_tick"],row["prediction"],side)[branch]
        for key in ("actions","guarded","proposals","pending"):
            if ep[key]!=expected[key]:
                raise RuntimeError(f"Inconsistent replay in {key}")
        assert all(x not in (3,4) for x,p in zip(ep["actions"],ep["pending"]) if p)


def timing(row):
    arrival = row["scheduled_arrival_error_ns"]
    overruns = 0
    maximum = 0
    for step,edge in enumerate(row["decision_ns"]):
        ends=[]
        for ep in row["episodes"]:
            t = step-max(RECEIPTS)+ep["receipt_tick"]
            if 0<=t<HORIZON:
                ends.append(ep["advanced_ns"][t])
        maximum=max(maximum,max(ends)-edge)
        if max(ends)+arrival>(step+1-max(RECEIPTS))*PERIOD_NS:
            overruns+=1
    return overruns,maximum/1e6


def run(args):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    recipe=registration(args.weights)
    if args.mode=="formal":
        if not (args.inputs and args.unclear and args.lock):
            raise ValueError("Require the locked protocol and both anonymous input files")
        if json.loads(args.lock.read_text(encoding="utf8"))!=recipe:
            raise RuntimeError("Changed L3 protocol or checkpoint")
    elif args.inputs or args.unclear or args.lock:
        raise ValueError("Only the authorized formal run takes external messages")
    args.out.mkdir(exist_ok=False,parents=True)
    (args.out/"protocol.json").write_text(json.dumps(recipe,indent=2)+"\n",encoding="utf8")
    if args.mode=="lock":
        return
    fake=args.mode=="mock"
    if args.mode=="formal":
        items=read_items((args.inputs,args.unclear))
    else:
        items=[(f"dev{i:03d}",CONTEXT,text) for i,(text,_) in enumerate(development()) if i%12==0]
    memory=load_memory(MEMORY,device="cpu")
    factory=load_controller(CONTROL,device="cpu")
    preview=Previews(args.weights)
    warm=FastBatch(memory,factory,freeze(memory,91253),4)
    for t in range(HORIZON):
        warm.step(preview.predict(WARMUP[0])[0] if t==4 else None,"second" if t==8 else None)
    path=args.out/"traces.jsonl"
    delays,fast_ms,worst=[],[],[]
    overruns=0
    start=perf_counter_ns()
    with SemanticProcess(None if fake else args.model,mock_ms=145 if fake else None) as worker:
        for example in WARMUP:
            worker.request(CONTEXT,example).result(timeout=60)
        order=np.random.default_rng(ORDER).permutation(len(items))
        with path.open("x",encoding="utf8") as trace:
            for rank,index in enumerate(order):
                if rank%8==0:
                    worker.guard()
                    print("L3 messages complete",rank,flush=True)
                frozen=freeze(memory,BASE_SCENE+rank)
                row=timed(worker,items[int(index)],rank,memory,factory,frozen,preview)
                trace.write(json.dumps(row,ensure_ascii=False,allow_nan=False,separators=(",",":"))+"\n")
                trace.flush()
                if args.mode!="formal":
                    validate(row,memory,factory)
                count,maximum=timing(row)
                overruns+=count
                worst.append(maximum)
                delays.append(row["latency_ms"])
                fast_ms.append(row["preview_end_ns"]/1e6)
        worker.guard()
    summary=dict(mode=args.mode,worker=worker.info,messages=len(items),trace_sha256=sha(path),
                 elapsed_seconds=(perf_counter_ns()-start)/1e9,slot_overruns=overruns,
                 slot_work_max_ms=max(worst),latency_ms_p50_p95_max=np.percentile(delays,[50,95,100]).tolist(),
                 preview_ms_p50_p95_max=np.percentile(fast_ms,[50,95,100]).tolist())
    (args.out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf8")
    print(json.dumps(summary),flush=True)


def main():
    os.environ.update(OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",
                      TOKENIZERS_PARALLELISM="false",HF_HUB_OFFLINE="1",USE_HUB_KERNELS="0")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode",choices=("lock","mock","dev","formal"),required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--weights",type=Path,default=TRAINED)
    parser.add_argument("--model",type=Path,default=ROOT/"models/Qwen3.5-4B")
    parser.add_argument("--inputs",type=Path)
    parser.add_argument("--unclear",type=Path)
    parser.add_argument("--lock",type=Path)
    run(parser.parse_args())


if __name__=="__main__":
    main()
