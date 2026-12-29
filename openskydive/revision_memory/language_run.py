"""Staggered real-time two-cohort simulation. No physical input and no truth labels."""
from __future__ import annotations

import os
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from time import perf_counter_ns, sleep

import numpy as np
import torch

from .control import load_controller
from .language import BRANCHES, MODES, PERIOD_NS, RECEIPTS, Cohort, freeze, replay
from .language_worker import LETTERS, LABELS, PROMPT_SHA, SemanticProcess
from .memory import load_memory
from .scenario import HORIZON


RANDOM_ORDER = 731241
ROOT = Path(__file__).resolve().parents[2]
MEMORY = ROOT/"artifacts/memory/single/39101.pt"
CONTROL = ROOT/"artifacts/control/locked_731229/full.pt"
CONTEXT = "正在按住素材的副本向第一次亮过的卡片拖动，尚未松开鼠标。"
DEV = [
    ("first", "明确一点，放到最早亮起来的那一张。"),
    ("second", "目的地换成后面那次亮的。"),
    ("hold", "按键别抬，先停在那儿。"),
    ("cancel", "撤回本次拖动，我不要这份拷贝了。"),
    ("keep", "计划照旧，继续做你的。"),
    ("unsure", "换到那个。"),
    ("first", "我说的是第一次闪的那一张。"),
    ("second", "不是先亮的，选第二回。"),
    ("hold", "稍等我确认，手先压着。"),
    ("cancel", "放弃这一趟，把拖出来的东西撤回。"),
    ("keep", "刚才是题外话，继续原来的安排。"),
    ("unsure", "我还没决定撤回还是就这样等着。"),
]
WARMUP = ("暂时按住。", "请继续当前要求。", "选第二次亮的卡片。")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def protocol():
    home = Path(__file__).resolve().parent
    names = ("language.py", "language_worker.py", "language_run.py", "control.py",
             "memory.py", "scenario.py", "benchmark.py")
    return dict(engine="async-copy-v1", prompt_sha256=PROMPT_SHA, source_hashes={n:sha(home/n) for n in names},
                methods=list(MODES), receipts=list(RECEIPTS), batch=2*len(BRANCHES), order=RANDOM_ORDER,
                design=sha(ROOT/"research/REVISION_LANGUAGE_REGISTER.zh-CN.md"),
                memory=sha(MEMORY), control=sha(CONTROL), writer="learned",
                model="Qwen3.5-4B", labels=list(LABELS), letters=LETTERS, period_ns=PERIOD_NS,
                warmup_calls=len(WARMUP), allocation_gib=12)


def read_items(paths):
    result = []
    for path, n in zip(paths, (80, 12), strict=True):
        bundle = json.loads(path.read_text(encoding="utf8"))
        if set(bundle)!={"context", "items"} or len(bundle["items"])!=n:
            raise ValueError("Unexpected unlabeled bundle")
        context = bundle["context"]
        for row in bundle["items"]:
            if set(row)!={"id","text"} or not all(isinstance(x,str) and 0<len(x)<=1024
                                                 for x in (context,row["id"],row["text"])):
                raise ValueError("Expected a context and unlabeled messages")
            result.append((row["id"], context, row["text"]))
    if len({r[0] for r in result}) != len(result):
        raise ValueError("Repeated blind identifier")
    return result


def assignments(n):
    # All permutations are fixed before the first query. No ground truth is loaded here.
    rng = np.random.default_rng(RANDOM_ORDER)
    order = rng.permutation(n)
    first = rng.permutation(np.arange(n)%2)
    for rank,(idx,mode) in enumerate(zip(order,first)):
        yield rank,int(idx),MODES[::1 if mode==0 else -1]


def wait_until(deadline):
    while True:
        delta = deadline-perf_counter_ns()
        if delta<=0:
            return
        sleep(delta/1e9)


def timed(worker, bundle, rank, mode, memory, factory, frozen):
    blind_id, context, text = bundle
    cohorts = [Cohort(memory, factory, frozen, r, mode) for r in RECEIPTS]
    latest = max(RECEIPTS)
    slots = HORIZON + latest - min(RECEIPTS)
    future = None
    answer = None
    boundaries = []
    base = perf_counter_ns()
    for step in range(slots):
        wait_until(base+step*PERIOD_NS)
        cutoff = perf_counter_ns()
        boundaries.append(cutoff)
        if step == latest:
            arrival = cutoff
            future = worker.request(context, text)
        # Poll once per physical clock edge, before either B=4 motor invocation. Never block a send.
        if future is not None and answer is None and future.done():
            candidate = future.result()
            if candidate["host_ready_ns"] <= cutoff:
                answer = candidate
        for cohort in cohorts:
            local = step - latest + cohort.receipt
            if local < 0 or local >= HORIZON:
                continue
            assert cohort.t == local
            use = answer is not None and cohort.ready is None
            cohort.decide(answer["prediction"] if use else None)
    wait_until(base+slots*PERIOD_NS)
    end = perf_counter_ns()
    # If semantics missed all decisions, retain the late completion, never mutate the closed traces.
    result = dict(future.result(timeout=60))
    for key in ("worker_start_ns","worker_done_ns","host_ready_ns"):
        result[key] -= arrival
    episodes = [row for c in cohorts for row in c.episodes(arrival)]
    assert 0<=result["worker_start_ns"]<=result["worker_done_ns"]<=result["host_ready_ns"]
    return dict(id=blind_id, rank=rank, seed=1000+rank, mode=mode, episodes=episodes, **result,
                latency_ms=result["host_ready_ns"]/1e6, scheduled_arrival_error_ns=arrival-base-latest*PERIOD_NS,
                decision_ns=[t-arrival for t in boundaries], elapsed_ns=end-base)


def verify_trace(row, memory, factory):
    for ep in row["episodes"]:
        keys = {k:ep[k] for k in ("history","swap","receipt_tick","available_tick")}
        check = replay(memory, factory, seed=row["seed"], prediction=row["prediction"], mode=row["mode"], **keys)
        for key in ("proposals","guarded","actions"):
            if ep[key] != check[key]:
                raise RuntimeError("Fixed-schedule replay diverged")
        assert len(ep["actions"]) == len(ep["scores"]) == HORIZON
        if ep["available_tick"] is not None:
            available = ep["available_tick"]
            assert ep["start_ns"][available] >= row["host_ready_ns"]
        else:
            available = HORIZON
        left = ep["receipt_tick"]
        if row["mode"]=="freeze":
            assert not any(ep["actions"][left:available])


def run(args):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    registration = protocol()
    if args.mode == "formal":
        if not args.lock or not args.inputs or not args.unclear:
            raise ValueError("Provide a locked design and the two unlabeled inputs")
        if json.loads(args.lock.read_text(encoding="utf8")) != registration:
            raise RuntimeError("The model or experiment changed after registration")
    elif args.lock or args.inputs or args.unclear:
        raise ValueError("Only an authorized formal run may receive blind paths")
    args.out.mkdir(exist_ok=False, parents=True)
    (args.out/"protocol.json").write_text(json.dumps(registration,indent=2)+"\n", encoding="utf8")
    if args.mode=="lock":
        print("Language protocol locked.",flush=True)
        return
    fake = args.mode=="mock"
    if fake != (args.model is None):
        raise ValueError("Only GPU modes accept and require a local model path")
    if args.mode == "formal":
        items = read_items((args.inputs,args.unclear))
    else:
        items = [(f"dev{i:02d}",CONTEXT,text) for i,(_,text) in enumerate(DEV)]
        if fake:
            items = items[:2]
    memory = load_memory(MEMORY, device="cpu")
    factory = load_controller(CONTROL, device="cpu")
    # Warm sensor, adapter and clocks on a synthetic scenario outside the timed suite.
    warm = Cohort(memory, factory, freeze(memory, 91234), 4, "freeze")
    for _ in range(HORIZON):
        warm.decide()
    now = perf_counter_ns()
    scores = Counter()
    by_item = {}
    first_order = {}
    delays = []
    path = args.out/"traces.jsonl"
    with SemanticProcess(args.model, mock_ms=args.mock_ms if fake else None) as worker:
        for example in WARMUP:
            worker.request(CONTEXT,example).result(timeout=60)
        with path.open("x", encoding="utf8") as trace:
            for rank,idx,order in assignments(len(items)):
                if rank%8==0:
                    worker.guard()
                    print("Prepared message",rank,"of",len(items),flush=True)
                frozen = freeze(memory, 1000+rank)
                first_order[rank] = order[0]
                for mode in order:
                    row = timed(worker,items[idx],rank,mode,memory,factory,frozen)
                    trace.write(json.dumps(row,ensure_ascii=False,allow_nan=False,separators=(",",":"))+"\n")
                    trace.flush()
                    if args.mode!="formal":
                        verify_trace(row,memory,factory)
                    raw = row["raw_token"]
                    scores["raw_letter"] += int(raw in LETTERS and len(raw)==1)
                    scores["calls"] += 1
                    delays.append(row["latency_ms"])
                    by_item.setdefault(rank,[]).append(row["prediction"])
                    if args.mode=="dev":
                        scores["correct"] += int(row["prediction"]==DEV[idx][0])
        worker.guard()
    result = dict(mode=args.mode, worker=worker.info, counts=dict(scores), messages=len(items),
                  repeated_prediction_matches=sum(a==b for a,b in by_item.values()),
                  first_order=dict(Counter(first_order.values())), trace_sha256=sha(path),
                  latency_ms_p50_p95_max=np.percentile(delays,[50,95,100]).tolist(),
                  elapsed_seconds=(perf_counter_ns()-now)/1e9)
    (args.out/"summary.json").write_text(json.dumps(result,indent=2)+"\n", encoding="utf8")
    print("Finished",args.mode,result["counts"],flush=True)


def main():
    os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                      NUMEXPR_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false",
                      HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", USE_HUB_KERNELS="0")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("mock","dev","formal","lock"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--lock", type=Path)
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--unclear", type=Path)
    parser.add_argument("--mock-ms", type=int, default=83)
    args = parser.parse_args()
    if args.mode in ("dev", "formal") and args.model is None:
        args.model = ROOT/"models/Qwen3.5-4B"
    run(args)


if __name__=="__main__":
    main()
