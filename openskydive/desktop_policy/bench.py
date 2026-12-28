"""Measure a causal single observation using full recomputation and state reuse.

This is an offline, synchronized host-to-device-to-host benchmark. It never
opens a real screen or injects a mouse or keyboard event. A changed instruction
uses a different development task's redacted sentence as a latency stressor
only. There is no task-success interpretation for that counterfactual.
"""
import argparse
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
from time import perf_counter_ns

import numpy as np
import torch

from .data import sha256
from .dev import shuffle_instructions
from .model import SIZES, StreamState, encode_text, load_policy
from .train import read_partition, save, verify_data


SCENARIOS = ("steady", "changed", "gap", "reset")
CONDITIONS = tuple((size, mode) for size in SIZES for mode in ("plain", "mixed"))
PHASES = ("prepare", "input", "visual", "language", "memory", "heads", "output", "total")
TRIAL_SEED = 920406


@dataclass(frozen=True)
class Trial:
    index: int
    scenario: str
    message_row: int
    run_cached_first: bool


def arrange(data, count=96, seed=TRIAL_SEED):
    """Use identical matched image pairs for repeated vs changed messages."""
    if data.split != "dev" or not data.labeled or count < 12 or count % 12:
        raise ValueError("expected a development partition and positive multiple of 12")
    rng = np.random.default_rng(seed)
    text = data.tokens[:, 0] != 0
    same_source = np.r_[False, data.sources[1:] == data.sources[:-1]]
    same_text = np.r_[False, (data.tokens[1:] == data.tokens[:-1]).all(1)]
    shuffled = shuffle_instructions(data)
    differs = np.any(data.tokens != data.tokens[shuffled], 1)
    candidates = dict(
        steady=np.flatnonzero(text & same_source & same_text & (data.prev >= 0) & differs),
        gap=np.flatnonzero(text & same_source & same_text & (data.prev == -1)),
        reset=np.flatnonzero(text & ~same_source),
    )
    if min(map(len, candidates.values())) < count:
        raise ValueError("insufficient disjoint timing cases")
    selected = {k: rng.permutation(rows)[:count] for k, rows in candidates.items()}
    selected["changed"] = selected["steady"]
    blocks = []
    for b in range(len(CONDITIONS)):
        trials = []
        for scenario in SCENARIOS:
            subset = selected[scenario].reshape(len(CONDITIONS), -1)[b]
            for j, idx in enumerate(subset):
                message_row = shuffled[idx] if scenario == "changed" else idx
                trials.append(Trial(int(idx), scenario, int(message_row), bool(j % 2)))
        rng.shuffle(trials)
        blocks.append(trials)
    return blocks


def order(seed_position, block):
    """Even Williams design for six model conditions, rotated per training seed."""
    return [CONDITIONS[(seed_position + block + i) % 6] for i in (0, 1, 5, 2, 4, 3)]


def decode(ids):
    return bytes((ids[ids > 0]-1).tolist()).decode("utf8")


def make_trial(data, item):
    """Host observation creation and source validation are outside the measured path."""
    idx = item.index
    reset = item.scenario == "reset"
    adjacent = item.scenario in ("steady", "changed")
    if adjacent != bool(data.prev[idx] >= 0):
        raise ValueError("inconsistent adjacency")
    if not reset and (idx == 0 or data.sources[idx-1] != data.sources[idx]):
        raise ValueError("crossed trajectory")
    x = data.observe([idx])
    message = decode(data.tokens[item.message_row])
    predecessor = None if reset else data.observe([idx-1])
    can_append = adjacent and np.array_equal(data.history[idx, :-1], data.history[idx-1, 1:])
    if not reset and item.scenario != "changed":
        if not np.array_equal(predecessor["tokens"], x["tokens"]):
            raise ValueError("stale instruction cache")
    return x, message, predecessor, can_append


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.inference_mode()
def prime(net, device, predecessor):
    if predecessor is None:
        return None
    # A real previous-frame state is made through the online API. The output
    # choice is ignored, as the benchmark replays observed past actions.
    _, state = net.step(torch.as_tensor(predecessor["rgb"], device=device),
                        torch.as_tensor(predecessor["tokens"], device=device),
                        history=torch.as_tensor(predecessor["history"], device=device))
    _sync(device)
    return state


@torch.inference_mode()
def timed(net, device, item, x, message, can_append, prior, cache):
    adjacent = item.scenario in ("steady", "changed")
    reuse_command = cache and item.scenario in ("steady", "gap")
    use_history = cache and can_append
    _sync(device)
    start = perf_counter_ns()
    ids = None if reuse_command else encode_text([message])
    inputs = {k: torch.from_numpy(x[k]) for k in ("rgb", "prev_valid", "dt_ms")}
    if adjacent and not cache:
        inputs["prev_rgb"] = torch.from_numpy(x["prev_rgb"])
    if ids is not None:
        inputs["tokens"] = ids
    inputs["events"] = torch.from_numpy(x["history"][:, -1:] if use_history else x["history"])
    host = perf_counter_ns()
    tensors = {k: v.to(device) for k, v in inputs.items()}
    _sync(device)
    uploaded = perf_counter_ns()
    if adjacent and not cache:
        current, previous = net.visual(torch.cat((tensors["rgb"], tensors["prev_rgb"]), 0)).chunk(2, 0)
    else:
        current = net.visual(tensors["rgb"])
        previous = prior.visual if adjacent else torch.zeros_like(current)
    _sync(device)
    seen = perf_counter_ns()
    language = prior.message if reuse_command else net.language(tensors["tokens"])
    _sync(device)
    language_time = perf_counter_ns()
    history = tensors["events"]
    if use_history:
        history = torch.cat((prior.history[:, 1:], history), 1)
    mixed = net.memory(current, previous, tensors["prev_valid"], tensors["dt_ms"], language, history)
    _sync(device)
    remembered = perf_counter_ns()
    out = net.heads(current, *mixed)
    state = StreamState(current, language, history)
    pick = torch.cat((out["action"].argmax(1, keepdim=True).float(), out["xy"]), 1)
    _sync(device)
    predicted = perf_counter_ns()
    response = pick.cpu().numpy()
    end = perf_counter_ns()
    intervals = (host-start, uploaded-host, seen-uploaded, language_time-seen,
                 remembered-language_time, predicted-remembered, end-predicted, end-start)
    return intervals, out, state, response


def samples(net, device, data, item):
    x, text, predecessor, append = make_trial(data, item)
    prior = prime(net, device, predecessor)
    if item.scenario == "reset" and prior is not None:
        raise ValueError("new task must not retain a state")
    measured = {}
    for cache in (item.run_cached_first, not item.run_cached_first):
        measured[cache] = timed(net, device, item, x, text, append, prior, cache)
    raw_ns, raw_out, raw_state, raw_prediction = measured[False]
    warm_ns, warm_out, warm_state, warm_prediction = measured[True]
    if not torch.equal(raw_state.history, warm_state.history):
        raise ValueError("cache history diverged")
    # Comparisons and extraction of unneeded outputs stay outside the timers.
    max_delta = torch.stack([(raw_out[k] - warm_out[k]).abs().max()
                             for k in ("action", "heatmap", "change")]).cpu().numpy()
    if not np.isfinite(max_delta).all():
        raise FloatingPointError("nonfinite cache output")
    return dict(full=raw_ns, cached=warm_ns, difference=max_delta,
                full_choice=raw_prediction[0], cached_choice=warm_prediction[0],
                instruction_bytes=len(text.encode("utf8")), history_append=append,
                index=item.index, scenario=item.scenario, cached_first=item.run_cached_first)


def quantiles(values):
    a = np.asarray(values, dtype=np.float64)
    p50, p95, p99 = np.percentile(a, (50, 95, 99))
    return dict(n=len(a), p50=float(p50), p95=float(p95), p99=float(p99))


def describe(arrays):
    result = {}
    if not np.array_equal(arrays["full"][:, :-1].sum(1), arrays["full"][:, -1]):
        raise ValueError("broken full timing")
    if not np.array_equal(arrays["cached"][:, :-1].sum(1), arrays["cached"][:, -1]):
        raise ValueError("broken cached timing")
    for label in (*SCENARIOS, "all"):
        mask = arrays["scenario"] == label if label != "all" else np.ones(len(arrays["full"]), bool)
        row = {}
        for kind in ("cached", "full"):
            ms = arrays[kind][mask] / 1e6
            row[kind] = {name: quantiles(ms[:, j]) for j, name in enumerate(PHASES)}
        delta = (arrays["full"][mask, -1] - arrays["cached"][mask, -1]) / 1e6
        a, b = arrays["full_choice"][mask], arrays["cached_choice"][mask]
        distance = np.linalg.norm(a[:, 1:]-b[:, 1:], axis=1)
        row.update(paired_saved_ms=quantiles(delta), faster_count=int((delta > 0).sum()),
                   changed_action=int((a[:, 0] != b[:, 0]).sum()),
                   xy_delta_max=float(distance.max()), xy_over_1e_minus_5=int((distance > 1e-5).sum()),
                   max_output_abs_delta=arrays["difference"][mask].max(0).tolist(),
                   append_count=int(arrays["history_append"][mask].sum()),
                   cached_first_count=int(arrays["cached_first"][mask].sum()))
        result[label] = row
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--report", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", choices=("cpu", "cuda:0"), required=True)
    ap.add_argument("--count", type=int, default=96)
    ap.add_argument("--until")
    cfg = ap.parse_args()
    deadline = datetime.fromisoformat(cfg.until) if cfg.until else None
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("high")
    device = torch.device(cfg.device)
    if device.type == "cuda":
        free, capacity = torch.cuda.mem_get_info(0)
        if free < 24*1024**3:
            raise RuntimeError("insufficient GPU memory")
        torch.cuda.set_per_process_memory_fraction(22*1024**3/capacity, 0)
    verify_data(cfg.root)
    data = read_partition(cfg.root, "agentnet", "dev")
    blocks = arrange(data, cfg.count)
    report = json.loads(cfg.report.read_text("utf8"))
    runs = report["runs"]
    seeds = sorted({r["seed"] for r in runs})
    cfg.out.mkdir(parents=True, exist_ok=False)
    meta = dict(device=cfg.device, hardware=torch.cuda.get_device_name(0) if device.type == "cuda"
                else platform.processor(), torch=str(torch.__version__), threads=1, split="dev",
                started_utc=datetime.now(timezone.utc).isoformat(),
                phases=PHASES, count=cfg.count, seed=TRIAL_SEED, net_warmup=12,
                training=sha256(cfg.report), script=sha256(Path(__file__)),
                note="Paired synchronized serial inference. No screen capture, disk ingestion, "
                     "OS dispatch, cache priming or scoring inside timers. The changed instruction "
                     "scenario is a latency-only counterfactual, not a task correctness measure.")
    save(cfg.out / "settings.json", meta)
    summary, grouped = {}, defaultdict(list)
    for j, seed in enumerate(seeds):
        candidates = {(r["size"], r["mode"]): r for r in runs if r["seed"] == seed}
        if set(candidates) != set(CONDITIONS):
            raise ValueError("missing model condition")
        models, events = {}, defaultdict(list)
        for condition in order(j, 0):
            rec = candidates[condition]
            key = rec["key"]
            if key != f"desktop-v1-{seed}-{condition[0]}-{condition[1]}":
                raise ValueError("unexpected run name")
            if rec["file"] != f"step-{int(rec['step']):06}.pt":
                raise ValueError("unexpected checkpoint name")
            path = cfg.report.parent / key / rec["file"]
            if sha256(path) != rec["sha256"]:
                raise ValueError("mismatched model")
            models[condition] = load_policy(path, device)
            for item in blocks[0][:12]:
                samples(models[condition], device, data, item)
        for b, block in enumerate(blocks):
            if deadline and datetime.now(timezone.utc) >= deadline:
                raise RuntimeError("benchmark deadline")
            for position, condition in enumerate(order(j, b)):
                for item in block:
                    row = samples(models[condition], device, data, item)
                    events[condition].append(dict(block=b, position=position, **row))
            print(seed, b+1, "of", len(blocks), flush=True)

        for condition, rows in events.items():
            rec = candidates[condition]
            key = rec["key"]
            arrays = {k: np.asarray([row[k] for row in rows]) for k in rows[0]}
            path = cfg.out / (key + ".npz")
            with path.open("xb") as f:
                np.savez_compressed(f, **arrays)
            summary[key] = dict(checkpoint=rec["sha256"], trace=sha256(path), timing=describe(arrays))
            grouped["-".join(condition)].append(arrays)
        del models
    pooled = {key: describe({k: np.concatenate([x[k] for x in rows]) for k in rows[0]})
              for key, rows in grouped.items()}
    save(cfg.out/"timings.json", dict(settings=meta, results=summary, pooled=pooled,
                                     finished_utc=datetime.now(timezone.utc).isoformat()))
    print(sha256(cfg.out/"timings.json"))


if __name__ == "__main__":
    main()
