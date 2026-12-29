"""One synthetic drag driven by local mixed-duration memory and scheduled Chinese messages.

No operating-system input, screen capture, network requests or semantic answer key.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from time import perf_counter_ns

import numpy as np
import torch

from .language import INTENTS, PERIOD_NS
from .language_burst import ORDERS
from .language_fast import DEFER, Previews, rule
from .language_queue import SingleServer
from .language_run import CONTEXT, ROOT, WARMUP, wait_until
from .language_worker import SemanticProcess
from .memory_episode import make_episode
from .replay import Models
from .scenario import ACTIONS, FIRST, HORIZON, LEFT, RIGHT, TICK_MS, WAIT, Episode

MS = 1_000_000
# All use the same prefix by default. Each instruction is a complete replacement.
EXAMPLES = {
    "redirect": ((100,"second"),),
    "burst": ((100,"first"),(150,"cancel"),(200,"second")),
    "spaced": ((50,"second"),(300,"cancel"),(550,"first")),
    "stop": ((125,"hold"),(325,"cancel")),
}
HISTORIES=("ll","lr","rl","rr")
SIDE=("左","右")


def validate_script(rows):
    """Never echo the original text, including in schema failures."""
    if not isinstance(rows,list) or not 1<=len(rows)<=3:
        raise ValueError("Provide a JSON array of one to three complete messages")
    result=[]
    for item in rows:
        if not isinstance(item,dict) or set(item)!={"at_ms","text"}:
            raise ValueError("Each message requires exactly at_ms and text")
        stamp,text=item["at_ms"],item["text"]
        if type(stamp) is not int or not 0<=stamp<=(HORIZON-1)*TICK_MS or (result and stamp<result[-1][0]):
            raise ValueError("at_ms must be nondecreasing integers from 0 to 750")
        if not isinstance(text,str) or not 1<=len(text)<=256 or not text.strip():
            raise ValueError("Provide one to 256 visible Chinese characters per request")
        result.append((stamp,text))
    return result


def schedule(name):
    return validate_script([{"at_ms":ms,"text":ORDERS[tag]} for ms,tag in EXAMPLES[name]])


def read_script():
    payload=sys.stdin.buffer.read(8193)
    if len(payload)>8192:
        raise ValueError("The message array must fit within 8 KiB")
    try:
        return validate_script(json.loads(payload.decode("utf-8-sig")))
    except (UnicodeError,json.JSONDecodeError):
        raise ValueError("Use a UTF-8 JSON array on standard input") from None


def milliseconds(ns):
    return round(ns/MS,4)


def submit_due(server, events, elapsed, origin, preview, predictor):
    """Register each clocked delivery. Never consume a reply between two same-time messages."""
    latest=None
    while events and events[0][0]<=elapsed:
        stamp=events[0][0]
        wait_until(origin+stamp*MS)
        with server.lock:
            now=perf_counter_ns()
            while events and events[0][0]==stamp:
                _,text=events.pop(0)
                server.queue.send(text,now)
            server.lock.notify_all()
        side=DEFER
        if preview=="rule":
            side=rule(text)
        elif preview=="learned":
            side=predictor.predict(text)[0]["learned"]
        latest=(side,perf_counter_ns())
    return latest


def dispatch(guarded,waiting,active,side):
    if waiting:
        return guarded if side in (0,1) and guarded in (LEFT,RIGHT) else WAIT
    return WAIT if active=="unsure" else guarded


def write_history(memory,frames,stamps):
    """Expose frames in time order, retaining no historical tensors outside the writer."""
    writer=memory.new_writer("learned",batch=1)
    measurements=[]
    started=perf_counter_ns()
    for i,(image,stamp) in enumerate(zip(frames,stamps,strict=True)):
        wait_until(started+int(stamp)*MS)
        begin=perf_counter_ns()
        writer.push(image[None],np.array([stamp],dtype=np.int64))
        end=perf_counter_ns()
        measurements.append(dict(frame=i,source_ms=int(stamp),start_ms=milliseconds(begin-started),
                                 compute_ms=milliseconds(end-begin)))
    cache,clock,indices=writer.snapshot()
    return started,cache[0],clock[0],indices[0],measurements


def public_jobs(jobs,source,origin):
    items=[]
    for job,event in zip(jobs,source,strict=True):
        res=job["result"]
        if job["superseded_ns"] is not None:
            state="merged_unstarted"
        elif job["accepted_tick"] is not None:
            state="adopted"
        elif job["version"]<len(source):
            state="stale_unadopted"
        else:
            state="missed_last_decision"
        entry=dict(version=job["version"],planned_ms=event[0],status=state,
                   arrival_ms=milliseconds(job["arrival_ns"]-origin),adopt_tick=job["accepted_tick"])
        if res is not None:
            entry.update(prediction=res["prediction"],ready_ms=milliseconds(res["host_ready_ns"]-origin),
                         elapsed_ms=milliseconds(res["host_ready_ns"]-job["arrival_ns"]),
                         compute_ms=milliseconds(res["worker_done_ns"]-res["worker_start_ns"]))
        items.append(entry)
    return items


def one(models,worker,name,events,seed,history,swap,preview,predictor=None):
    scene=make_episode(seed,HISTORIES.index(history),"dev")
    env=Episode(scene,FIRST,swap)
    server=SingleServer(worker,CONTEXT,"latest")
    try:
        start,cache,elapsed,indices,writes=write_history(models.reader,scene.frames,scene.elapsed_ms)
        # Only once the current frame is reached can the elapsed times be shifted to the fork.
        wait_until(start-int(scene.times_ms[0])*MS)
        stamps=elapsed+int(scene.times_ms[0])
        actor=models.factory(cache,stamps,FIRST)
        prev=WAIT
        active="first"
        side=DEFER
        records=[]
        effects=[]
        pending=list(events)
        origin=perf_counter_ns()
        for tick in range(HORIZON+1):
            new=submit_due(server,pending,tick*TICK_MS,origin,preview,predictor)
            wait_until(origin+tick*PERIOD_NS)
            if tick:
                env.advance(prev)
                # Diagnostic stream, never supplied to the controller.
                if env.effects and env.effects[-1][1]==tick:
                    i,k,a,offset,held,where=env.effects[-1]
                    effects.append(dict(sent_tick=i,effect_tick=k,observed_ms=milliseconds(perf_counter_ns()-origin),
                                        command=a,offset=offset,held=bool(held),location=where))
            if tick==HORIZON:
                break
            if new is not None:
                side,ready=new
                # A deferred replacement keeps the last confirmed target while masking dispatch.
                # Revoke any previous speculative direction without clearing issued commands.
                proposal = side if side!=DEFER else INTENTS[active]
                if proposal is not None:
                    actor.revise(proposal)
            cutoff,answer,waiting,current,accepted=server.tick(tick,[])
            if answer is not None:
                active=answer
                if INTENTS[active] is not None:
                    actor.revise(INTENTS[active])
            frame=env.rgb()
            begin=perf_counter_ns()
            guarded=actor(frame,tick*TICK_MS,prev)
            finish=perf_counter_ns()
            prev=dispatch(guarded,waiting,active,side)
            sent=perf_counter_ns()
            records.append(dict(tick=tick,newest=current,accepted=accepted,pending=waiting,
                                preview=side if waiting else None,active=active,proposed=actor.last_proposal,
                                guarded=guarded,sent=prev,cutoff_ms=milliseconds(cutoff-origin),
                                sent_ms=milliseconds(sent-origin),compute_ms=milliseconds(finish-begin),
                                position_before=env.offset,overrun=sent>origin+(tick+1)*PERIOD_NS,
                                preview_ready_ms=milliseconds(ready-origin) if new is not None else None))
        deadline=dict(held=bool(env.held),cancelled=bool(env.cancelled),location=env.location,offset=env.offset,
                      terminal_in_flight=any(a in (3,4) for a in env.actions[len(effects):]),
                      latest_unadopted=records[-1]["pending"])
        # Settle only the in-flight actions for observation. No synthetic WAIT is sent past the horizon.
        while len(effects)<HORIZON:
            wait_until(origin+(env.t+1)*PERIOD_NS)
            env.t+=1
            env._apply()
            if not env.effects or env.effects[-1][1]!=env.t or env.t>HORIZON+3:
                raise RuntimeError("Invalid synthetic delay queue")
            i,k,a,offset,held,where=env.effects[-1]
            effects.append(dict(sent_tick=i,effect_tick=k,observed_ms=milliseconds(perf_counter_ns()-origin),
                                command=a,offset=offset,held=bool(held),location=where))
    finally:
        jobs=server.drain()
    readings=actor.batch.logits[0]
    assert len(records)==len(effects)==HORIZON and not pending
    return dict(case=name,seed=seed,history=history,swap=swap,preview=preview,
                stored=indices.tolist(),cached_ms=stamps.tolist(),readout=readings.tolist(),
                direction=readings.argmax(-1).tolist(),writers=writes,
                jobs=public_jobs(jobs,events,origin),decisions=records,effects=effects,deadline=deadline,
                final=dict(held=bool(env.held),cancelled=bool(env.cancelled),location=env.location,
                           offset=env.offset,last_effect_tick=env.t,
                           on_time_released=any(e["command"] in (3,4) and e["effect_tick"]<=HORIZON
                                                for e in effects)))


def display(report):
    cfg=report["model"]
    print("隔离编辑器 · 不连接真实桌面 / Synthetic editor only")
    print(f"M2 {cfg['memory']} + recurrent {cfg['controller']} · {report['worker']['backend']}")
    print(f"CPU load {report['cpu_load_ms']:.1f} ms · semantic load {report['service_load_ms']:.1f} ms · "
          f"semantic warm-up {report['warmup_ms']:.1f} ms")
    for case in report["cases"]:
        print(f"\n{case['case']} · pending policy {case['preview']} · cache {case['stored']} "
              f"at {case['cached_ms']} ms · 首闪 {SIDE[case['direction'][0]]} 次闪 {SIDE[case['direction'][1]]}")
        for job in case["jobs"]:
            print(f"v{job['version']} delivered {job['arrival_ms']:.2f} ms "
                  f"reply {job.get('ready_ms','—')} ms {job.get('prediction','—')} "
                  f"{job['status']} adopted at {job['adopt_tick']}")
        print("tick   send ms   newest/used  pending  raw → guarded → sent     effect tick  position")
        for row,eff in zip(case["decisions"],case["effects"],strict=True):
            assert eff["sent_tick"]==row["tick"] and eff["command"]==row["sent"]
            triple=" → ".join(ACTIONS[row[n]] for n in ("proposed","guarded","sent"))
            print(f"{row['tick']:>4}  {row['sent_ms']:>8.2f}       {row['newest']}/{row['accepted']}      "
                  f"{str(row['pending']):<5}   {triple}     {eff['effect_tick']:>4}  "
                  f"{eff['offset']:+d}   {'LATE' if row['overrun'] else ''}")
        final=case["final"]
        print("deadline",json.dumps(case["deadline"],ensure_ascii=False))
        print("settled",json.dumps(final,ensure_ascii=False))
        if final["location"] in (0,1):
            print("原卡片 / original card",SIDE[final["location"]],
                  "落点 / physical side",SIDE[int(final["offset"]>0)])
        if case["decisions"][-1]["pending"]:
            print("语义在最后决策时仍未采用 / Pending at the last decision")
        if any(e["command"] in (3,4) and e["effect_tick"]>HORIZON for e in case["effects"]):
            print("截止时终结命令仍在途 / Terminal command in flight at the deadline")


def run(args,cases):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    before=perf_counter_ns()
    models=Models("mixed",0)
    predictor=Previews(args.weights) if args.preview=="learned" else None
    loaded=perf_counter_ns()
    with SemanticProcess(None if args.mock else args.model,mock_ms=145 if args.mock else None) as worker:
        active=perf_counter_ns()
        for text in WARMUP:
            worker.request(CONTEXT,text).result(timeout=60)
        warm=perf_counter_ns()
        reports=[]
        for name,events in cases:
            worker.guard()
            reports.append(one(models,worker,name,events,args.seed,args.history,args.swap,args.preview,predictor))
    return dict(format="single-editor-1",model=models.info,worker=worker.info,
                cpu_load_ms=milliseconds(loaded-before),service_load_ms=milliseconds(active-loaded),
                warmup_ms=milliseconds(warm-active),cases=reports)


def main():
    os.environ.update(OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",
                      TOKENIZERS_PARALLELISM="false",HF_HUB_OFFLINE="1",USE_HUB_KERNELS="0")
    parser=argparse.ArgumentParser(description=__doc__)
    inputs=parser.add_mutually_exclusive_group()
    inputs.add_argument("--preset",choices=tuple(EXAMPLES),default="burst")
    inputs.add_argument("--stdin",action="store_true",help="Read 1–3 UTF-8 JSON messages with at_ms and text")
    inputs.add_argument("--suite",action="store_true",help="Run all four presets in the same worker")
    parser.add_argument("--preview",choices=("wait","rule","learned"),default="wait",
                        help="Experimental previews can violate stop requests. Default waits.")
    parser.add_argument("--history",choices=HISTORIES,default="lr")
    parser.add_argument("--seed",type=int,default=73000)
    parser.add_argument("--swap",action="store_true")
    parser.add_argument("--mock",action="store_true",help="CPU plumbing test only. Always predicts second.")
    parser.add_argument("--model",type=Path,default=ROOT/"models/Qwen3.5-4B")
    parser.add_argument("--weights",type=Path,default=ROOT/"artifacts/language/fast_train01")
    parser.add_argument("--out",type=Path,help="New local JSON report. No message text is retained.")
    args=parser.parse_args()
    if args.seed<0:
        parser.error("Use a nonnegative scene seed")
    if args.out and (args.out.exists() or args.out.suffix.lower()!=".json"):
        parser.error("Choose an unused .json file")
    if args.stdin:
        try:
            cases=[("input",read_script())]
        except ValueError as exc:
            parser.error(str(exc))
    else:
        cases=[(k,schedule(k)) for k in (EXAMPLES if args.suite else (args.preset,))]
    report=run(args,cases)
    if args.out:
        args.out.parent.mkdir(exist_ok=True,parents=True)
        with args.out.open("x",encoding="utf8") as stream:
            json.dump(report,stream,ensure_ascii=False,allow_nan=False,separators=(",",":"))
            stream.write("\n")
    display(report)


if __name__=="__main__":
    main()
