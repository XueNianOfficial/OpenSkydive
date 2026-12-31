"""B foreground. Reads anonymous requests only. The ordinary entry point is CPU mock."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch

from ..revision_memory.language import PERIOD_NS
from ..revision_memory.language_run import CONTEXT, WARMUP, wait_until
from ..revision_memory.time_run import DEV
from ..revision_memory.time_worker import LABELS, TemporalProcess
from .judge import Batch, Group, HORIZON, Runtime
from .pace import LAYERS, load_pace
from .scene import RECEIPTS

ARMS = ("raw", "confidence", "lexical", "learned", "agree", "reject")
FRONT = ("p3", "learned")
LIVE_ARMS = ("raw", "agree")


def _decode(guard, text, slow):
    # Host IPC and the small model proceed independently of the foreground.
    start = perf_counter_ns()
    probe = guard.probe(text)
    probed = perf_counter_ns()
    answer = slow.result(timeout=60)
    began = perf_counter_ns()
    decisions = guard.decide(probe, answer["logits"])
    end = perf_counter_ns()
    if (set(decisions) != set(ARMS) or decisions["raw"] != answer["prediction"]
            or decisions["reject"] != "unsure"
            or set(decisions.values()) - {answer["prediction"], "unsure"}):
        raise RuntimeError("Semantic redirect or missing guard")
    return dict(probe=probe, decisions=decisions, answer=answer, probe_start_ns=start,
                probe_done_ns=probed, decide_start_ns=began, ready_ns=end)


def timed(worker, host, guard, runtime, bank, bundle, rank, item):
    band, receipt, identifier, text = (item[k] for k in ("band", "receipt", "id", "text"))
    groups = [Group(policy, band, arm) for policy in FRONT for arm in LIVE_ARMS]
    batch = Batch(runtime, bank, groups, bundle)
    task = result = None
    adopted = -1
    edges, steps = [], []
    start = perf_counter_ns()
    for tick in range(HORIZON):
        wait_until(start + tick * PERIOD_NS)
        edge = perf_counter_ns()
        edges.append(edge)
        if tick == receipt:
            arrival = edge
            task = host.submit(_decode, guard, text, worker.request(CONTEXT, text))
        labels = np.full(len(groups), -1)
        if task is not None and result is None and task.done():
            fresh = task.result()
            if fresh["ready_ns"] <= edge:
                adopted, result = tick, fresh
                labels[:] = [LABELS.index(result["decisions"][g.arm]) for g in groups]
        steps.append(batch.step(np.full(len(groups), tick == receipt), labels, details=True))
    wait_until(start + HORIZON * PERIOD_NS)
    end = perf_counter_ns()
    # If a late reply missed the horizon, observe additional clock edges without
    # advancing the environment. This retains the delay for earlier-arrival replays.
    while result is None:
        if len(edges) > HORIZON + 1200:
            raise TimeoutError("Semantic reply missed an additional 60 seconds")
        wait_until(start + len(edges) * PERIOD_NS)
        edge = perf_counter_ns()
        edges.append(edge)
        if task.done() and (fresh := task.result())["ready_ns"] <= edge:
            result = fresh
    delay = (adopted if adopted >= 0 else len(edges)-1) - receipt
    for k in ("probe_start_ns", "probe_done_ns", "decide_start_ns", "ready_ns"):
        result[k] -= arrival
    answer = result["answer"]
    for k in ("worker_start_ns", "worker_done_ns", "host_ready_ns"):
        answer[k] -= arrival
    if not (0 <= answer["worker_start_ns"] <= answer["worker_done_ns"] <= answer["host_ready_ns"]
            <= result["decide_start_ns"] <= result["ready_ns"] <= edges[receipt+delay] - arrival):
        raise ValueError("Causal order broken")
    for v in steps:
        v["stamps"] = [t-arrival for t in v["stamps"]]
    return dict(id=identifier, rank=rank, band=band, receipt=receipt, adopted=adopted, delay=delay,
                elapsed_ns=end-start, start_ns=start-arrival, edges_ns=[t-arrival for t in edges],
                steps=steps, direction=batch.direction.tolist(), seen=bank.seen.tolist(),
                stamps=bank.stamps.tolist(), onsets=bank.onsets.tolist(),
                history_ns=bank.history_ns, write_ns=bank.write_ns,
                episodes=list(batch.records(rank)), **result)


def read_items(path):
    rows = json.loads(path.read_text(encoding="utf8"))
    if (not isinstance(rows, list) or len(rows) != 144
            or any(set(v) != {"id", "text", "band", "receipt"} for v in rows)
            or not all(isinstance(v[k], str) and 0 < len(v[k]) <= 1024
                       for v in rows for k in ("id", "text"))
            or any(len({v[k] for v in rows}) != len(rows) for k in ("id", "text"))
            or Counter(v["band"] for v in rows) != {k: 48 for k in range(3)}
            or Counter(v["receipt"] for v in rows) != {r: 36 for r in RECEIPTS}):
        raise ValueError("Require 144 distinct anonymous scheduled messages")
    return rows


def _pct(values):
    return (np.percentile(values, (50, 95, 100)) / 1e6).tolist()


def timing(rows):
    step_spans, stages, overruns = [], [], 0
    for row in rows:
        for t, tick in enumerate(row["steps"]):
            edge = row["edges_ns"][t]
            stamps = np.array([edge, *tick["stamps"]])
            if np.any(np.diff(stamps) < 0):
                raise ValueError("Non-monotonic foreground clock")
            step_spans.append(stamps[-1]-edge)
            stages.append(np.diff(stamps))
            overruns += int(stamps[-1] > row["start_ns"] + (t+1)*PERIOD_NS)
    return dict(calls=len(rows), foreground=len(rows)*32, slots=len(step_spans), overruns=overruns,
                delay_ticks=dict(Counter(v["delay"] for v in rows)), slot_ms=_pct(step_spans),
                stages_ms={k: _pct(x) for k, x in zip(("dispatch", "rgb", "read", "control", "apply"),
                                                      np.asarray(stages).T, strict=True)},
                host_ms=_pct([v["answer"]["host_ready_ns"] for v in rows]),
                guard_ready_ms=_pct([v["ready_ns"] for v in rows]),
                admitted_ms=_pct([v["edges_ns"][v["receipt"] + v["delay"]] for v in rows]),
                probe_ms=_pct([v["probe_done_ns"]-v["probe_start_ns"] for v in rows]),
                decide_ms=_pct([v["ready_ns"]-v["decide_start_ns"] for v in rows]),
                history_ms=_pct([v["history_ns"] for v in rows]),
                write_ms=_pct([v["write_ns"] for v in rows]))


def read_record(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def _json(value):
    return json.dumps(value, allow_nan=False, ensure_ascii=False, separators=(",", ":")).encode()


def run(items, split, out, bundle, guard, *, model=None, mock_ms=None):
    out.mkdir(parents=True, exist_ok=False)
    runtime = Runtime()
    warm = Batch(runtime, runtime.prepare(31), [Group(p, 0, a) for p in FRONT for a in LIVE_ARMS], bundle)
    for tick in range(HORIZON):
        warm.step(np.full(4, tick == 3), np.full(4, LABELS.index("time") if tick == 7 else -1))
    started = perf_counter_ns()
    paths = []
    with TemporalProcess(model, mock_ms=mock_ms) as worker, ThreadPoolExecutor(max_workers=1) as pool:
        loaded = perf_counter_ns()
        for text in WARMUP:
            pool.submit(_decode, guard, text, worker.request(CONTEXT, text)).result(timeout=60)
        warmed = perf_counter_ns()
        for rank, item in enumerate(items):
            if rank % 8 == 0:
                worker.guard()
                print(f"Foreground completed {rank}/{len(items)}", flush=True)
            bank = runtime.prepare(rank, split)
            row = timed(worker, pool, guard, runtime, bank, bundle, rank, item)
            dest = out / f"{rank:03}.json.gz"
            with dest.open("xb") as f:
                f.write(gzip.compress(_json(row), compresslevel=1, mtime=0))
            paths.append(dest)
        worker.guard()
    ended = perf_counter_ns()
    rows = [read_record(path) for path in paths]
    report = dict(worker=worker.info, load_s=(loaded-started)/1e9,
                  warmup_s=(warmed-loaded)/1e9, elapsed_s=(ended-started)/1e9,
                  hashes={v.name: hashlib.sha256(v.read_bytes()).hexdigest() for v in paths},
                  first=timing(rows[:1]), steady=timing(rows[1:]), **timing(rows))
    (out / "sealed.json").write_bytes(_json(report))
    print(json.dumps({k: v for k, v in report.items() if k not in ("first", "steady", "hashes")}),
          flush=True)


class MockGuard:
    """Transport check only. It has no learned language model."""
    def probe(self, text):
        return {"prediction": "time", "test_only": True}

    def decide(self, probe, logits):
        return {arm: "unsure" if arm in ("agree", "reject") else "time" for arm in ARMS}


def dummy_bundle():
    return {f"learned.{letter}{i}": np.zeros(shape, np.float32)
            for i, (a, b) in enumerate(zip(LAYERS[:-1], LAYERS[1:], strict=True))
            for letter, shape in (("w", (5, b, a)), ("b", (5, b)))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pace", type=Path)
    parser.add_argument("--intent", type=Path)
    parser.add_argument("--mock-ms", type=int, default=145)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    guard = MockGuard()
    if args.intent:
        from .intent import IntentGuard
        guard = IntentGuard(args.intent)
    bundles = load_pace(args.pace) if args.pace else dummy_bundle()
    items = [dict(id=f"dev{i}", text=text, receipt=RECEIPTS[i % 4], band=i % 3)
             for i, text in enumerate(DEV)]
    run(items, "dev", args.out, bundles, guard, mock_ms=args.mock_ms)


if __name__ == "__main__":
    os.environ.update(HF_HUB_OFFLINE="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    main()
