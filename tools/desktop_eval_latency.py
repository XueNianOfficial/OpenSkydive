"""Isolated B=1 CUDA latency. Uses only 64 warmup and 256 measured AgentNet dev rows.

Two passes per request. The direct model forward is timed with a synchronized
host clock. A separate equivalent decomposition uses CUDA events for stages.
Image loading, preprocessing, transfers and desktop interaction are excluded.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import time

import numpy as np

from tools.desktop_eval_audit import check_frames, frame_store
from tools.desktop_eval_capture import DEVICE, evidence, load_net, setup, timestamp
from tools.desktop_eval_data import agent_inputs, observation, rows
from tools.desktop_eval_protocol import KEYS, check, read, registered, sha, write

WARMUP, COUNT, BLOCK = 64, 256, 16
STAGES = ("vision", "language", "memory", "heads", "gpu_span", "forward_wall")


def schedule():
    """Reverse each deterministic block order, so mean run position is identical."""
    rng = np.random.default_rng(170695)
    order = []
    for _ in range(COUNT // (2 * BLOCK)):
        lead = rng.permutation(len(KEYS)).tolist()
        order.extend((lead, lead[::-1]))
    return np.asarray(order)


def dev_inputs(root):
    data = root / "processed/agentnet/dev.jsonl"
    expected = registered(root)["files"]["agentnet"]["dev.jsonl"]
    check(sha(data) == expected, "development sidecar")
    batch = list(rows(data))
    check(len(batch) >= COUNT + WARMUP and all(r["split"] == "dev" for r in batch),
          "dev latency coverage")
    x = agent_inputs(batch)
    order = sorted(range(len(batch)), key=lambda i: hashlib.sha256(
        ("desktop-latency-1/" + batch[i]["id"]).encode()).digest())
    keep = np.asarray(order[:COUNT + WARMUP])
    frames = frame_store(root, "agentnet")
    check_frames(root, "agentnet", frames, x["index"][keep], x["prior"][keep])
    arrays = observation(frames, x, keep, "full")
    return arrays, x["index"][keep], expected


def staged(net, tensors, events):
    rgb, tokens, history, prior, valid, dt = tensors
    import torch

    events[0].record()
    current, previous = net.visual(torch.cat((rgb, prior), 0)).chunk(2, 0)
    events[1].record()
    message = net.language(tokens)
    events[2].record()
    memory = net.memory(current, previous, valid.bool(), dt, message, history)
    events[3].record()
    out = net.heads(current, *memory)
    events[4].record()
    return out


def measure(net, tensors, events, *, verify=False):
    import torch

    torch.cuda.synchronize(DEVICE)
    start = time.perf_counter_ns()
    direct = net(*tensors)
    torch.cuda.synchronize(DEVICE)
    wall_ms = (time.perf_counter_ns() - start) * 1e-6
    split = staged(net, tensors, events)
    events[-1].synchronize()
    if verify:
        for k in ("action", "xy", "heatmap", "change"):
            torch.testing.assert_close(direct[k], split[k], rtol=1e-5, atol=1e-6)
    times = [a.elapsed_time(b) for a, b in zip(events[:-1], events[1:], strict=True)]
    return [*times, events[0].elapsed_time(events[-1]), wall_ms]


def benchmark(root, seal):
    import torch

    arrays, indices, dev_hash = dev_inputs(root)
    all_inputs = [torch.as_tensor(x, device=DEVICE) for x in arrays]
    samples = [tuple(x[i:i+1] for x in all_inputs) for i in range(len(indices))]
    nets = [load_net(root, k, seal["models"][k]) for k in KEYS]
    order = schedule()
    times = np.full((len(KEYS), COUNT, len(STAGES)), np.nan, dtype=np.float64)
    events = [torch.cuda.Event(enable_timing=True) for _ in range(5)]
    with torch.inference_mode():
        for net in nets:
            for i in range(WARMUP):
                measure(net, samples[i], events, verify=i == WARMUP - 1)
        for block, permutation in enumerate(order):
            for k in permutation:
                for i in range(block * BLOCK, (block + 1) * BLOCK):
                    times[k, i] = measure(nets[k], samples[WARMUP + i], events)
    torch.cuda.synchronize(DEVICE)
    check(np.isfinite(times).all() and (times >= 0).all(), "timing sample failure")
    return dict(milliseconds=times, frames=indices, permutation=order,
                previous=arrays[4], visible=arrays[1][:, 0] > 0), dev_hash


def summarize(times):
    check(times.shape == (len(KEYS), COUNT, len(STAGES)), "incomplete timing data")
    def summary(x):
        bounds = np.percentile(x, [50, 95], axis=0)
        return {stage: {"p50": float(bounds[0, i]), "p95": float(bounds[1, i])}
                for i, stage in enumerate(STAGES)}
    return {key: summary(times[k]) for k, key in enumerate(KEYS)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--name", default="desktop-v1")
    args = p.parse_args()
    check(args.name.replace("-", "_").isidentifier(), "invalid run name")
    run = args.root / "eval" / args.name
    seal = read(run / "seal.json")
    check(evidence(args.root, seal["formal"], seal["report"]) == seal, "stale seal")
    check(read(run / "audit.json")["seal"] == sha(run / "seal.json"), "incomplete audit")
    folder = run / "latency"
    folder.mkdir(exist_ok=False)
    started = timestamp()
    runtime = setup()
    arrays, dev_hash = benchmark(args.root, seal)
    path = folder / "timings.npz"
    np.savez(path, **arrays)
    import torch

    with np.load(path, allow_pickle=False) as z:
        check(np.array_equal(z["permutation"], schedule()), "timing order")
        result = summarize(z["milliseconds"])
    write(folder / "summary.json", dict(
        seal=sha(run / "seal.json"), dev_hash=dev_hash, raw=sha(path), runtime=runtime,
        started=started, ended=timestamp(), device_ms=list(STAGES[:-1]), host_ms=STAGES[-1],
        units="ms per B=1 forward", warmup=WARMUP, n=COUNT,
        peak_reserved_mb_all_models=torch.cuda.max_memory_reserved(DEVICE) // 2**20,
        runs=result,
    ))
    print("timed", len(result), sha(folder / "summary.json"))


if __name__ == "__main__":
    main()
