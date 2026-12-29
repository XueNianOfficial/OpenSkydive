"""Warm, batch-one CPU timing for dev streams. No GUI, controller, GPU or live capture."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch

from .memory import load_memory
from .memory_episode import make_episode
from .memory_report import load_report
from .memory_shared import load_shared
from .scenario import make_prefix
from .train_memory import OUT, sha, dump


def describe(values):
    p50, p95 = np.percentile(np.asarray(values)/1e6, [50, 95])
    return {"n": len(values), "p50_ms": round(float(p50), 6), "p95_ms": round(float(p95), 6)}


def profile(model, method, streams):
    write, read, copy = [], [], []
    for i, p in enumerate(streams):
        writer = model.new_writer(method)
        assert writer.state_bytes() == 23088
        for t, (image, time) in enumerate(zip(p.frames, p.elapsed_ms)):
            pixels, now = image[None], np.asarray([time])
            start = perf_counter_ns()
            writer.push(pixels, now)
            stop = perf_counter_ns()
            if i >= 2 and t >= 2:
                write.append(stop-start)
        start = perf_counter_ns()
        cache, stamps, ids = writer.snapshot()
        copied = perf_counter_ns()
        logits = model.read(cache[0], stamps[0], p.current)
        stop = perf_counter_ns()
        assert np.isfinite(logits).all() and np.array_equal(cache[0], p.frames[ids[0]])
        if i >= 2:
            read.append(stop-copied)
            copy.append(copied-start)
    return {"push_after_initial_two": describe(write), "copy_out": describe(copy), "read": describe(read)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    load_report(OUT, False)
    load_report(OUT/"mixed", True)
    report = {"source": sha(Path(__file__)), "torch": str(torch.__version__), "threads": 1,
              "batch": 1, "warmup_streams": 2, "streams": 32, "split": "dev",
              "weights": {}, "profile": {}}
    for name, checkpoint in (("repeat", "repeat/39101.pt"), ("mixed", "mixed/49201.pt")):
        report["weights"][name] = sha(OUT/checkpoint)
        model = (load_shared if name == "mixed" else load_memory)(OUT/checkpoint)
        streams = [make_episode(k//4, k%4, "dev") if name == "mixed" else
                   make_prefix(k//4, k%4, "dev", repeat=True) for k in range(32)]
        for method in ("learned", "additive", "gap", "pixel"):
            report["profile"][f"{name}/{method}"] = profile(model, method, streams[:2] + streams)
    # Verify whether a known startup artefact explains every M1 single-gap dev miss.
    gap = {}
    streams = [make_prefix(i, h, "dev") for i in range(32) for h in range(4)]
    frames = np.stack([p.frames for p in streams])
    elapsed = np.stack([p.elapsed_ms for p in streams])
    truth = np.stack([p.cue_indices for p in streams])
    for seed in (39101, 39102, 39103):
        model = load_memory(OUT/"single"/f"{seed}.pt")
        selected = model.batch_select(frames, elapsed, "gap")
        missed = np.any(selected != truth, axis=1)
        startup = truth[:, 0] == 1
        gap[str(seed)] = {"miss": int(missed.sum()), "first_at_one": int(startup.sum()),
                          "identical": bool(np.array_equal(missed, startup))}
    report["single_gap_diagnostic"] = gap
    if args.save:
        dump(OUT/"cpu.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
