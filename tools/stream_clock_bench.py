"""Balanced, synchronized batch-one closed-loop latency with per-model text caches."""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
import platform

import numpy as np
import torch

from openskydive.stream_policy.model import _encode
from openskydive.stream_clock.arena import ACTIONS, MOVE, RESUME, TASKS, Arena, make_schedule
from openskydive.stream_clock.evaluate import episode_scores, summarize
from openskydive.stream_clock.model import VARIANTS, load_policy
from tools.stream_policy_bench import PHASES, feed, percentiles
from tools.stream_clock_report import aggregate, check, checked_registration, read, save, sha

RAW = ("action", "target", "maps", "held", "goal", "request_ms", "elapsed_ms", "remaining_ms")
EVENTS = ("start", "revise", "pause", "resume", "stop")
CACHE = ("blank", "new", "cached")


def orders(seed_index):
    """14 rows: every position twice per model and all ordered neighbors twice."""
    base = [0, 1, 6, 2, 5, 3, 4]
    rows = [[VARIANTS[(x + n + seed_index*2) % 7] for x in base] for n in range(7)]
    return [entry for row in rows for entry in (row, row[::-1])]


def plans(spec):
    """Identical 196 development schedules, blocked in a fixed shuffled order."""
    cfg = spec["timing"]
    spans = spec["development"]["ms"]

    def make(n, seed):
        hold = np.repeat(spans, n//len(spans))
        return make_schedule(n, np.random.default_rng(seed), split="dev", tasks=TASKS, hold_ms=hold)

    main = make(cfg["per_model"], cfg["dev_seed"])
    warm = make(cfg["warmup_per_model"], cfg["warmup_seed"])
    perm = np.random.default_rng(cfg["shuffle_seed"]).permutation(len(main))
    return main, warm, perm.reshape(cfg["blocks"], cfg["per_block"])


def describe(cache, group, ns):
    results = {}
    masks = {key: cache == key for key in CACHE}
    masks.update({key: group == key for key in EVENTS})
    masks["all"] = np.ones(len(cache), dtype=bool)
    for key, mask in masks.items():
        rows = ns[mask]
        results[key] = {name: percentiles(rows[:, j]/1e6) for j, name in enumerate(PHASES)}
    return results


def event_name(task, tick, message, returned):
    if not message:
        return "blank"
    if not tick:
        return "start"
    if task == RESUME:
        return "resume" if tick == returned else "pause"
    return TASKS[task]


@torch.inference_mode()
def prewarm(net, device, plan):
    for i in range(len(plan)):
        env = Arena(plan.subset([i]))
        state = None
        while env.live[0] and env.t < plan.horizon:
            _, _, state, _, _, _ = feed(net, device, env, state)


class Capture:
    """One policy's own persistent state inside episodes, own text hits across blocks."""
    def __init__(self, net, device, plan):
        self.net, self.device, self.plan = net, device, plan
        self.seen = {""}
        self.rows, self.logits = defaultdict(list), defaultdict(list)
        self.hist = {k: np.full((len(plan), plan.horizon), -1, dtype=np.int64)
                     for k in ("action", "target", "cursor")}
        self.hist["blocked"] = np.zeros((len(plan), plan.horizon), dtype=bool)
        for key in ("outcome", "accepted", "released", "canceled", "held", "down",
                    "changed_at", "returned_at"):
            self.hist[key] = np.empty(len(plan), dtype=object if key == "outcome" else np.int64)
        self.done = np.zeros(len(plan), dtype=bool)

    @torch.inference_mode()
    def block(self, indices, block, position):
        # V1's character encoder has a process-wide LRU. Restore ONLY this
        # model's prior measured utterances before its next block. Discard
        # warmup strings. The vocabulary fits in the cache without eviction.
        _encode.cache_clear()
        for msg in sorted(self.seen):
            _encode(msg)
        before = _encode.cache_info()
        initial = len(self.seen)
        for i in indices:
            check(not self.done[i], "duplicate episode")
            env = Arena(self.plan.subset([i]))
            state = None
            for t in range(self.plan.horizon):
                if not env.live[0]:
                    break
                self.hist["cursor"][i, t] = env.cursor[0]
                inputs, out, state, a, z, ns = feed(self.net, self.device, env, state)
                rgb, text, dt, prev = inputs
                self.hist["action"][i, t] = a
                if a == MOVE:
                    self.hist["target"][i, t] = z
                cache = "blank" if not text else ("cached" if text in self.seen else "new")
                self.seen.add(text)
                values = dict(episode=i, tick=t, task=TASKS[self.plan.task[i]],
                              block=block, position=position, rgb=rgb, text=text, cache=cache,
                              group=event_name(self.plan.task[i], t, text, env.returned_at[0]),
                              dt_ms=dt, prev_action=prev, action=a, target=z, timings_ns=ns)
                for name, value in values.items():
                    self.rows[name].append(value)
                for name in RAW:
                    self.logits[name].append(out[name])
            for k in ("outcome", "accepted", "released", "canceled", "held", "down",
                      "changed_at", "returned_at"):
                self.hist[k][i] = getattr(env, k)[0]
            self.done[i] = True
        after = _encode.cache_info()
        check(after.misses - before.misses == len(self.seen) - initial, "unexpected text misses")
        check(after.currsize == len(self.seen), "unexpected vocabulary or eviction")

    @torch.inference_mode()
    def finish(self):
        check(self.done.all(), "missing episodes")
        trace = {k: np.asarray(v) for k, v in self.rows.items()}
        for key in RAW:
            trace["out_" + key] = torch.cat(self.logits[key])[:, 0].cpu().numpy()
        for k in ("released", "canceled", "held"):
            self.hist[k] = self.hist[k].astype(bool)
        trace["episode_success"] = episode_scores(self.plan, self.hist)["success"]
        trace["episode_outcome"] = self.hist["outcome"].astype(str)
        trace["phases"], trace["actions"] = np.asarray(PHASES), np.asarray(ACTIONS)
        check(np.array_equal(trace["out_action"].argmax(1), trace["action"]), "action logits")
        check(np.array_equal(trace["out_target"].argmax(1), trace["target"]), "point logits")
        ns = trace["timings_ns"]
        check(np.all(ns[:, :6].sum(1) == ns[:, -1]), "non-contiguous wall clock")
        return trace, summarize(self.plan, self.hist)


def save_run(out, rec, capture):
    trace, scores = capture.finish()
    raw = out / (rec["key"] + ".npz")
    with raw.open("xb") as f:
        np.savez_compressed(f, **trace)
    arrays = trace["cache"], trace["group"], trace["timings_ns"]
    result = dict(key=rec["key"], variant=rec["variant"], seed=rec["seed"],
                  model_sha256=rec["sha256"], scores=scores, trace=raw.name, trace_sha256=sha(raw),
                  timing_ms=describe(*arrays))
    save(raw.with_suffix(".json"), result)
    return result, arrays


def now():
    return datetime.now(timezone.utc)


def benchmark(args):
    device = torch.device(args.device)
    gpu = device.type == "cuda"
    deadline = datetime.fromisoformat(args.until) if args.until else None

    def check_budget():
        if deadline and now() >= deadline:
            raise RuntimeError("measurement deadline")
        if gpu:
            free, total = torch.cuda.mem_get_info(0)
            if free < 18*1024**3 or total-free > 20*1024**3:
                raise RuntimeError("GPU memory reservation unavailable")

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("high")
    if gpu:
        torch.cuda.set_per_process_memory_fraction(.45, 0)
    report = read(args.report)
    check(report == aggregate(args.root), "training manifest changed")
    spec, _ = checked_registration(args.root)
    check(list(VARIANTS) == spec["variants"], "variant order changed")
    plan, warmup, blocks = plans(spec)
    args.out.mkdir(parents=True, exist_ok=False)
    settings = dict(script=sha(Path(__file__)), timer=sha(Path(__file__).with_name("stream_policy_bench.py")),
                    started=now().isoformat(), training_report=sha(args.report), device=args.device,
                    hardware=torch.cuda.get_device_name(0) if gpu else platform.processor(),
                    threads=1, python=platform.python_version(), torch=str(torch.__version__),
                    numpy=str(np.__version__), os=platform.platform(), split="dev",
                    config=spec["timing"], blocks=blocks.tolist(), phases=list(PHASES),
                    orders={str(seed): orders(j) for j, seed in enumerate(spec["seeds"])},
                    note="Synchronized wall ns, one persistent frame at a time, no guard. "
                         "Model warmup before measurement. Text caches reset after warmup, then "
                         "private to each model. No replay export, disk IO or scoring in timers.")
    save(args.out / "settings.json", settings)
    by_variant, records = defaultdict(list), []
    for j, seed in enumerate(spec["seeds"]):
        chosen = {r["variant"]: r for r in report["runs"] if r["seed"] == seed}
        captures = {}
        for variant in orders(j)[0]:
            check_budget()
            item = chosen[variant]
            path = args.root / item["key"] / item["file"]
            check(sha(path) == item["sha256"], "weight mismatch")
            net = load_policy(path, device=device)
            prewarm(net, device, warmup)
            captures[variant] = Capture(net, device, plan)
        for k, (order, indices) in enumerate(zip(orders(j), blocks, strict=True)):
            check_budget()
            for position, variant in enumerate(order):
                captures[variant].block(indices, k, position)
            print(seed, "block", k+1, "of", len(blocks), flush=True)
        for variant in VARIANTS:
            row, arrays = save_run(args.out, chosen[variant], captures.pop(variant))
            records.append(row)
            by_variant[variant].append(arrays)
            print(row["key"], row["scores"]["success"], row["timing_ms"]["all"]["loop"], flush=True)
        del net
    pooled = {v: describe(*(np.concatenate(seq) for seq in zip(*rows, strict=True)))
              for v, rows in by_variant.items()}
    save(args.out / "measured.json", dict(settings=settings, finished=now().isoformat(),
                                         runs=records, pooled=pooled))
    print(sha(args.out / "measured.json"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=("cpu", "cuda:0"), required=True)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--report", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--until")
    benchmark(p.parse_args())


if __name__ == "__main__":
    main()
