"""Paired latency of a single host observation through host action/point. No screen or input APIs."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter, perf_counter_ns

import numpy as np
import torch

from openskydive.desktop_policy.model import encode_text
from .checkpoints import development, load_model
from .evaluate import save_array
from .metrics import swap_indices
from .protocol import (BENCH_WARMUP, DEADLINE_MS, RUNS, SCENARIOS, STEPS, TRIALS, TRIAL_SEED,
                       require, run_name, save)


@dataclass(frozen=True)
class Trial:
    scenario: str
    row: int
    instruction: int
    cached_first: bool


def trials(part, *, count=TRIALS, split="dev"):
    require(part.name == "v1" and split in ("train", "dev") and part.split == split
            and count > 0 and count % 2 == 0, "invalid timing population")
    rng = np.random.default_rng(TRIAL_SEED)
    alternate = swap_indices(part)
    known = part.tokens[:, 0] != 0
    same = np.r_[False, part.sources[1:] == part.sources[:-1]]
    candidates = {
        "steady": known & (part.prev >= 0) & (alternate != np.arange(len(part))),
        "gap": known & same & (part.prev < 0),
        "reset": known & ~same & (part.steps == 0),
    }
    choices = {k: rng.permutation(np.flatnonzero(mask))[:count] for k, mask in candidates.items()}
    require(all(len(rows) == count for rows in choices.values()), "insufficient distinct timing events")
    choices["changed"] = choices["steady"]
    result = []
    for scenario in SCENARIOS:
        for j, i in enumerate(choices[scenario]):
            command = alternate[i] if scenario == "changed" else i
            result.append(Trial(scenario, int(i), int(command), bool(j % 2)))
    rng.shuffle(result)
    return result


def host_trial(part, trial):
    """Storage access, pixel attestation and cache priming precede the measuring interval."""
    i = trial.row
    adjacent = trial.scenario in ("steady", "changed")
    require(trial.scenario in SCENARIOS and adjacent == (part.prev[i] >= 0), "wrong timing scenario")
    x = part.observe([i])
    cmd = part.tokens[trial.instruction]
    message = bytes((cmd[cmd > 0] - 1).tolist()).decode("utf8")
    require(bool(message), "blank timing instruction")
    if trial.scenario == "changed":
        require(part.groups[i] != part.groups[trial.instruction] and not np.array_equal(cmd, part.tokens[i]),
                "unchanged message")
    else:
        require(i == trial.instruction, "unexpected command substitution")
    prior = None
    if trial.scenario != "reset":
        require(i > 0 and part.sources[i] == part.sources[i-1] and np.array_equal(
                part.tokens[i], part.tokens[i-1]), "crossed cache boundary")
        prior = part.observe([i-1])
    else:
        require(part.steps[i] == 0 and not x["history"].any(), "uncleared scene")
    return x, message, prior


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def timed(net, device, x, message, state, scenario, cached):
    adjacent = scenario in ("steady", "changed")
    reuse = cached and scenario in ("steady", "gap")
    synchronize(device)
    start = perf_counter_ns()
    tokens = None if reuse else encode_text([message], device=device)
    inputs = {k: torch.as_tensor(x[k], device=device)
              for k in ("rgb", "prev_valid", "dt_ms", "history")}
    if adjacent and not cached:
        out = net(**inputs, tokens=tokens, prev_rgb=torch.as_tensor(x["prev_rgb"], device=device))
    else:
        out, _ = net.step(**inputs, tokens=tokens, state=state if cached else None)
    response = torch.cat((out["action"].argmax(1, keepdim=True).float(), out["xy"]), 1).cpu().numpy()
    elapsed = perf_counter_ns() - start
    return elapsed, out, response[0]


def serial_reference(net, x, message, device, adjacent):
    """Independent, untimed recomputation with the same single-frame shape as the cache."""
    current = net.visual(torch.as_tensor(x["rgb"], device=device))
    previous = (net.visual(torch.as_tensor(x["prev_rgb"], device=device))
                if adjacent else torch.zeros_like(current))
    text = net.language(encode_text([message], device=device))
    context = net.memory(current, previous, torch.as_tensor(x["prev_valid"], device=device),
                         torch.as_tensor(x["dt_ms"], device=device), text,
                         torch.as_tensor(x["history"], device=device))
    output = net.heads(current, *context)
    choice = torch.cat((output["action"].argmax(1, keepdim=True).float(), output["xy"]), 1)
    return output, choice[0].cpu().numpy()


def discrepancy(a, b):
    return torch.stack([(a[k] - b[k]).abs().max()
                        for k in ("action", "heatmap", "offsets", "change")]).cpu().numpy()


@torch.inference_mode()
def measure(net, part, trial, device):
    x, text, prior = host_trial(part, trial)
    state = None
    if prior is not None:
        _, state = net.step(torch.as_tensor(prior["rgb"], device=device),
                            tokens=torch.as_tensor(prior["tokens"], device=device),
                            history=torch.as_tensor(prior["history"], device=device))
    results = {flag: timed(net, device, x, text, state, trial.scenario, flag)
               for flag in (trial.cached_first, not trial.cached_first)}
    full, a, y = results[False]
    cached, b, z = results[True]
    reference, w = serial_reference(net, x, text, device, trial.scenario in ("steady", "changed"))
    difference, serial_difference = discrepancy(a, b), discrepancy(reference, b)
    require(all(np.isfinite(values).all() for values in (difference, serial_difference, y, z, w)),
            "nonfinite inference comparison")
    return dict(scenario=trial.scenario, index=part.indices[trial.row],
                instruction_index=part.indices[trial.instruction], cached_first=trial.cached_first,
                serial_choice=w, serial_difference=serial_difference,
                full_ns=full, cached_ns=cached, full_choice=y, cached_choice=z, difference=difference)


def describe(arrays):
    result = {}
    for name in (*SCENARIOS, "all"):
        keep = (arrays["scenario"] == name if name != "all"
                else np.ones(len(arrays["scenario"]), dtype=bool))
        row = {"n": int(keep.sum()), "cached_first": int(arrays["cached_first"][keep].sum())}
        require(row["n"] > 0 and row["cached_first"] * 2 == row["n"], "unbalanced timing order")
        for kind in ("full", "cached"):
            ms = arrays[kind + "_ns"][keep] / 1e6
            p50, p95, p99 = np.percentile(ms, [50, 95, 99])
            row[kind] = dict(p50_ms=float(p50), p95_ms=float(p95), p99_ms=float(p99),
                             max_ms=float(ms.max()), over_30ms=int((ms > DEADLINE_MS).sum()),
                             meets_p95=bool(p95 <= DEADLINE_MS))
        cached = arrays["cached_choice"][keep]
        for key, output, difference in (("cache_check", "full_choice", "difference"),
                                         ("single_frame_check", "serial_choice", "serial_difference")):
            raw = arrays[output][keep]
            delta = np.linalg.norm(raw[:, 1:] - cached[:, 1:], axis=1)
            row[key] = dict(action_disagreements=int((raw[:, 0] != cached[:, 0]).sum()),
                            xy_max_l2=float(delta.max()), xy_over_1e_5=int((delta > 1e-5).sum()),
                            max_abs=dict(zip(("action", "heatmap", "offsets", "change"),
                                             arrays[difference][keep].max(0).tolist(), strict=True)))
        result[name] = row
    return result


def bench_stage(stage, root, training):
    path = stage.path.parent / "train"
    part = development(root, path, training, timing=True)["v1"]
    events = trials(part)
    device = stage.budget.device
    results = {}
    for seed, arm in RUNS:
        start = perf_counter()
        stage.budget.reset()
        key = run_name(seed, arm)
        net = load_model(path, training, seed, arm, STEPS, device)
        for event in events[:BENCH_WARMUP]:
            measure(net, part, event, device)
        rows = []
        for j, event in enumerate(events):
            if j % 16 == 0:
                stage.budget.check()
            rows.append(measure(net, part, event, device))
        del net
        arrays = {k: np.array([x[k] for x in rows]) for k in rows[0]}
        trace = save_array(stage.path / (key + ".npz"), arrays)
        scores = describe(arrays)
        checkpoint = training["summary"]["arms"][key]["checkpoints"][str(STEPS)]["sha256"]
        results[key] = dict(checkpoint=checkpoint, timing=scores, trace=trace,
                            elapsed_seconds=perf_counter()-start, resources=stage.budget.check())
        print("timed", key, flush=True)
    save(stage.path / "timings.json", results)
    return dict(models=results, population="V1 dev only", io=part.io)
