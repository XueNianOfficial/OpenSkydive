"""Measure one warmed, causal frame at a time on closed-loop development episodes.

Use python -m tools.stream_policy_bench ... from the repository root. The timed
path uses Policy.forward on a one-frame tensor to isolate text encoding and
transport. It matches Policy.step, including choice by unmasked argmax. Logging,
trace copies, schedule setup, model construction and file I/O occur outside it.
"""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
from time import perf_counter_ns

import numpy as np
import torch

from openskydive.stream_policy import model
from openskydive.stream_policy.arena import (
    ACTIONS, HOLD_MS, MOVE, RESUME, T, TASKS, TIMED, Arena, make_schedule,
)
from openskydive.stream_policy.evaluate import episode_scores, summarize
from tools.stream_policy_report import aggregate, check, read, sha

PHASES = ("render", "prepare", "input", "forward", "output", "apply", "transfer",
          "policy", "loop")
GROUPS = ("all", "blank", "start", "revise", "pause", "resume", "stop")
RAW = ("action", "target", "maps", "goal", "held")


def feed(net, device, env, state):
    """Return a real decision; never give the network an Arena or a task label."""
    gpu = device.type == "cuda"
    t0 = perf_counter_ns()
    rgb, text, dt, prev = env.observe()
    t1 = perf_counter_ns()
    tokens = model.encode_text([[text[0]]])
    host = torch.from_numpy(rgb)[:, None], tokens, torch.from_numpy(dt)[:, None], torch.from_numpy(prev)[:, None]
    t2 = perf_counter_ns()
    if gpu:
        inputs = tuple(t.to(device) for t in host)
        torch.cuda.synchronize(device)
    else:
        inputs = host
    t3 = perf_counter_ns()
    out, state = net(*inputs, state=state)
    pair = torch.stack((out["action"][:, 0].argmax(-1), out["target"][:, 0].argmax(-1)))
    if gpu:
        torch.cuda.synchronize(device)
    t4 = perf_counter_ns()
    a, z = pair.cpu().numpy()
    t5 = perf_counter_ns()
    env.step(a, z)
    t6 = perf_counter_ns()
    # Each timestamp spans a consecutive wall-clock interval. No disk access
    # or asynchronous GPU logits export is included in the measured path.
    measures = (t1-t0, t2-t1, t3-t2, t4-t3, t5-t4, t6-t5,
                (t3-t2)+(t5-t4) if gpu else 0, t5-t1, t6-t0)
    return (rgb[0], text[0], dt[0], prev[0]), out, state, a[0], z[0], measures


def group(task, tick, message, returned):
    if not message:
        return "blank"
    if not tick:
        return "start"
    if task == RESUME:
        return "resume" if tick == returned else "pause"
    return TASKS[task]


def percentiles(x):
    if not len(x):
        return dict(n=0, p50=None, p95=None)
    p50, p95 = np.percentile(x, (50, 95))
    return dict(n=len(x), p50=round(float(p50), 6), p95=round(float(p95), 6))


def describe(groups, timings):
    results = {}
    for label in GROUPS:
        subset = timings if label == "all" else timings[groups == label]
        results[label] = {key: percentiles(subset[:, index] / 1e6)
                          for index, key in enumerate(PHASES)}
    return results


def timed_rows(plan, hist):
    """Post hoc timing analysis; readiness uses actual cursor, not an ideal route."""
    result = []
    clocks = plan.dt_ms.cumsum(1)
    for i in np.flatnonzero(plan.task == TIMED):
        down = int(hist["down"][i])
        end = int((hist["action"][i] >= 0).sum()) - 1
        released = bool(hist["released"][i])
        goal = plan.objects[i, 1 + plan.first[i]]
        elapsed = clocks[i] - clocks[i, max(0, down)]
        ready_at_goal = (elapsed >= HOLD_MS) & (hist["cursor"][i] == goal)
        ready = np.flatnonzero(ready_at_goal)
        first = int(ready[0]) if len(ready) and down >= 0 else None
        ms = int(elapsed[end]) if released and down >= 0 else None
        extra = end - first if first is not None and released else None
        result.append(dict(episode=int(i), down=down, end=end, released=released,
                           elapsed_ms=ms, first_eligible=first, extra_frames=extra))
    return result


def timed_stats(rows):
    extra = [r["extra_frames"] for r in rows if r["extra_frames"] is not None]
    elapsed = [r["elapsed_ms"] for r in rows if r["elapsed_ms"] is not None]
    return dict(n=len(rows), early=sum(x < HOLD_MS for x in elapsed),
                on_first_eligible=sum(x == 0 for x in extra),
                delayed=sum(x > 0 for x in extra), extra_frames=sum(extra),
                no_measured_release=len(rows)-len(elapsed),
                release_sim_ms=percentiles(elapsed))


@torch.inference_mode()
def measure(net, device, plan, warm=False):
    """Fully reset between episodes. Keep live model state across every frame."""
    history = {k: np.full((len(plan), T), -1, dtype=np.int64)
               for k in ("action", "target", "cursor")}
    terminal = defaultdict(list)
    rows, logits = defaultdict(list), defaultdict(list)
    for i, task in enumerate(plan.task):
        env = Arena(plan.subset(np.array([i])))
        state = None
        for tick in range(T):
            if not env.live[0]:
                break
            history["cursor"][i, tick] = env.cursor[0]
            inputs, out, state, a, z, timings = feed(net, device, env, state)
            if warm:
                continue
            history["action"][i, tick] = a
            if a == MOVE:
                history["target"][i, tick] = z
            rgb, message, dt, prev = inputs
            fields = dict(episode=i, tick=tick, task=TASKS[task], rgb=rgb, text=message,
                          dt_ms=dt, prev_action=prev, action=a, target=z, timings_ns=timings,
                          group=group(task, tick, message, env.returned_at[0]))
            for name, val in fields.items():
                rows[name].append(val)
            for name in RAW:
                logits[name].append(out[name])
        if not warm:
            for key in ("outcome", "accepted", "released", "canceled", "held", "down",
                        "changed_at", "returned_at"):
                terminal[key].append(getattr(env, key)[0])
    if warm:
        return
    history.update({k: np.asarray(v) for k, v in terminal.items()})
    trace = {name: np.asarray(vals) for name, vals in rows.items()}
    for key, parts in logits.items():
        trace["out_" + key] = torch.cat(parts)[:, 0].cpu().numpy()
    trace["phases"], trace["actions"] = np.asarray(PHASES), np.asarray(ACTIONS)
    trace["episode_success"] = episode_scores(plan, history)["success"]
    trace["episode_outcome"] = history["outcome"]
    check(np.array_equal(trace["action"], trace["out_action"].argmax(1)), "action trace")
    check(np.array_equal(trace["target"], trace["out_target"].argmax(1)), "target trace")
    check(np.array_equal(trace["timings_ns"][:, :6].sum(1), trace["timings_ns"][:, -1]),
          "non-contiguous timer")
    return trace, summarize(plan, history), timed_rows(plan, history)


def save(path, data):
    with path.open("x", encoding="utf8", newline="\n") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, allow_nan=False, sort_keys=True)
        f.write("\n")


def now():
    return datetime.now(timezone.utc)


def benchmark(args):
    device = torch.device(args.device)
    until = datetime.fromisoformat(args.until) if args.until else None
    gpu = device.type == "cuda"
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("high")
    if gpu:
        torch.cuda.set_per_process_memory_fraction(.45, 0)
    report = aggregate(args.root)
    # Integer training-step keys become strings in a JSON object.
    check(read(args.report) == json.loads(json.dumps(report)), "training report changed")
    source = Path(model.__file__).resolve().parent
    check({p.name: sha(p) for p in source.glob("*.py")} == report["source"], "source changed")
    plan = make_schedule(256, np.random.default_rng(123), split="dev", tasks=TASKS)
    warmup = make_schedule(16, np.random.default_rng(91234), split="dev", tasks=TASKS)
    args.out.mkdir(parents=True, exist_ok=False)
    info = dict(started=now().isoformat(), training_report=sha(args.report),
                script=sha(Path(__file__)), device=str(device),
                hardware=torch.cuda.get_device_name(0) if gpu else platform.processor(),
                torch=str(torch.__version__), numpy=str(np.__version__), python=platform.python_version(),
                os=platform.platform(), precision="float32 matmul high",
                threads=torch.get_num_threads(), batch=1, warmup=16, warmup_seed=91234,
                split="dev", seed=123, episodes=256, phases_ms=PHASES,
                note="Serial synchronized wall times. CPU transfer=0. Rendering is synthetic. "
                     "Times exclude startup, logging, trace extraction, file IO and scoring.")
    save(args.out / "settings.json", info)
    records = []
    all_ms, categories, all_timed = defaultdict(list), defaultdict(list), defaultdict(list)
    for run in report["runs"]:
        if until is not None and now() >= until:
            raise RuntimeError("benchmark deadline")
        if gpu:
            free, total = torch.cuda.mem_get_info(0)
            if free < 18 * 1024**3 or total-free > 20 * 1024**3:
                raise RuntimeError("insufficient free GPU memory")
        key = run["key"]
        pt = args.root / key / run["file"]
        check(sha(pt) == run["sha256"], "weights changed")
        net = model.load_policy(pt, device=device)
        measure(net, device, warmup, warm=True)
        trace, dev, timed = measure(net, device, plan)
        groups, ns = trace["group"], trace["timings_ns"]
        variant = run["variant"]
        all_ms[variant].append(ns)
        categories[variant].append(groups)
        all_timed[variant].extend(timed)
        raw = args.out / (key + ".npz")
        with raw.open("xb") as f:
            np.savez_compressed(f, **trace)
        stats = describe(groups, ns)
        result = dict(key=key, variant=variant, seed=run["seed"], model_sha256=run["sha256"],
                      trace=raw.name, trace_sha256=sha(raw), scores=dev, dev_delta=dev["success"]-run["success"],
                      timing_ms=stats, timed=timed, release=timed_stats(timed))
        save(args.out / (key + ".json"), result)
        records.append(result)
        print(key, dev["success"], stats["all"]["loop"], result["release"], flush=True)
        del net, trace
    pooled = {v: dict(timing_ms=describe(np.concatenate(categories[v]), np.concatenate(ns)),
                      release=timed_stats(all_timed[v])) for v, ns in all_ms.items()}
    save(args.out / "measured.json",
         dict(settings=info, finished=now().isoformat(), pooled=pooled, runs=records))
    print(sha(args.out / "measured.json"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--until", help="optional ISO-8601 UTC deadline")
    benchmark(parser.parse_args())


if __name__ == "__main__":
    main()
