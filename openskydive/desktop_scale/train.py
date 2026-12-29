"""Serial study training. A pilot gets separate evidence and cannot produce a study checkpoint."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import gc
import json
from pathlib import Path
import shutil
from time import perf_counter

import numpy as np
import torch

from openskydive.desktop_data.common import file_digest
from openskydive.desktop_policy.data import transfer
from openskydive.desktop_policy.loss import class_weights, objective
from openskydive.desktop_policy.train import learning_rate
from .data import open_split, verify_audits
from .evidence import utc
from .model import ScalePolicy, initial_digest, inventory
from .protocol import (BENCH_WARMUP, CLASSES, CLIP, DECAY, EVAL_BATCH, HALF, LIMIT_SECONDS, LR, MODES,
                       PARAMETERS, PILOT_ARMS, PILOT_SEED, PILOT_STEPS, PILOT_WARMUP, REPORT, RUNS,
                       SCENARIOS, SCHEMA, SPLITS, STEPS, TRIALS, WARMUP, require, run_name, save)
from .schedule import schedule


class GradientAudit:
    """Count elements with a nonzero loss gradient on at least one pre-clip backward pass."""

    def __init__(self, net):
        self.masks = [torch.zeros_like(p, dtype=torch.bool) for p in net.parameters()]

    @torch.no_grad()
    def observe(self, net):
        for param, flag in zip(net.parameters(), self.masks, strict=True):
            require(param.grad is not None, "disconnected parameter")
            flag.logical_or_(param.grad)

    def active(self):
        return int(torch.stack([x.sum() for x in self.masks]).sum().item())


def train_step(net, opt, batch, step, weights, audit, device):
    """The same optimizer path is exercised by a tiny CPU fixture with BF16 disabled."""
    x_host, y_host = batch
    for group in opt.param_groups:
        group["lr"] = learning_rate(step, STEPS, WARMUP, LR)
    opt.zero_grad(set_to_none=True)
    x = transfer(x_host, device)
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        output = net(**x)
    # Labels and future pixels stay on the host until the causal forward pass is finished.
    y = transfer(y_host, device)
    loss, diagnostics = objective(output, x["rgb"], y, weights)
    loss.backward()
    audit.observe(net)
    norm = torch.nn.utils.clip_grad_norm_(net.parameters(), CLIP, error_if_nonfinite=True)
    opt.step()
    return dict(loss=loss.detach(), grad_norm=norm, **diagnostics)


def batches(plan):
    """A single bounded host worker verifies actual RGB bytes for one following batch."""
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(plan.batch, 0)
        for i in range(len(plan.order)):
            batch = pending.result()
            if i + 1 < len(plan.order):
                pending = pool.submit(plan.batch, i + 1)
            yield batch


def save_model(path, net, seed, arm, step, manifest):
    require((seed, arm) in RUNS and step in (HALF, STEPS), "not a study checkpoint")
    record = dict(schema=SCHEMA, seed=seed, arm=arm, step=step, manifest=manifest,
                  classes=CLASSES, model={k: v.detach().cpu() for k, v in net.state_dict().items()})
    with path.open("xb") as f:
        torch.save(record, f)
    return dict(file=path.name, sha256=file_digest(path), bytes=path.stat().st_size, step=step)


def matched(table, key, value):
    require(table.setdefault(key, value) == value, "matched arm drift: " + key)


def verify_matching(table, seed, arm, initial, stats, counts):
    matched(table, f"{seed}/initial/{arm[0]}", initial)
    pool = "V" if arm.endswith("V") else "U"
    matched(table, f"{seed}/actions/{pool}", stats["action_order"])
    matched(table, f"counts/{pool}", counts)
    if arm != "X0":
        matched(table, f"{seed}/video", stats["video_order"])
    else:
        require(stats["video_order"] is None, "unexpected X0 video exposure")


def io_stats(data, baseline):
    return {k: {v: val - baseline[k][v] for v, val in p.io.items()} for k, p in data.items()}


def run_arm(path, data, seed, arm, budget, paired, registration, pilot):
    from .pilot import probe

    started = perf_counter()
    budget.reset()
    path.mkdir(exist_ok=False)
    steps = PILOT_STEPS if pilot else STEPS
    plan = schedule(data, arm, steps, seed)
    order = plan.stats()
    counts = torch.from_numpy(np.bincount(np.concatenate([p.action for p in plan.agents]),
                                         minlength=len(CLASSES)))
    weights = class_weights(counts)
    torch.random.default_generator.manual_seed(seed)
    net = ScalePolicy(arm[0])
    parameters = inventory(net)
    initial = initial_digest(net)
    verify_matching(paired, seed, arm, initial, order, counts.tolist())
    settings = dict(schema=SCHEMA, plan=registration, seed=seed, arm=arm, pilot=pilot, steps=steps,
                    parameters=parameters, initial=initial, started_utc=utc().isoformat(),
                    inputs={p.name: p.stats() for p in plan.agents},
                    video=plan.video.stats() if plan.video else None, exposure=order,
                    classes=list(CLASSES), counts=counts.tolist(), weights=weights.tolist())
    manifest = save(path / "settings.json", settings)
    device = budget.device
    net.to(device, memory_format=torch.channels_last)
    weights = weights.to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, betas=(.9, .999), eps=1e-8,
                            weight_decay=DECAY, fused=device.type == "cuda")
    audit = GradientAudit(net)
    checkpoints, buffer = {}, []
    prior = 0
    mark = perf_counter()
    post_warmup = None
    baseline = {k: p.io.copy() for k, p in data.items()}
    with (path / "curve.jsonl").open("x", encoding="utf8", newline="\n") as stream:
        stream_batches = batches(plan) if device.type == "cuda" else (plan.batch(k) for k in range(steps))
        for step, batch in enumerate(stream_batches, 1):
            if step % 10 == 1:
                budget.check()
            metrics = train_step(net, opt, batch, step, weights, audit, device)
            buffer.append(torch.stack(list(metrics.values())))
            if step in (1, steps) or step % REPORT == 0 or (pilot and step == PILOT_WARMUP):
                values = torch.stack(buffer).mean(0).cpu().tolist()
                duration = perf_counter() - mark
                if pilot and step == steps:
                    post_warmup = duration / (step - prior)
                    require(prior == PILOT_WARMUP, "unexpected pilot timing window")
                record = dict(step=step, utc=utc().isoformat(), lr=opt.param_groups[0]["lr"],
                              interval_updates=step-prior, interval_seconds=duration,
                              update_ms=1000 * duration / (step-prior), **budget.check(),
                              **dict(zip(metrics, values, strict=True)))
                stream.write(json.dumps(record, allow_nan=False) + "\n")
                stream.flush()
                print(path.name, step, round(record["update_ms"], 2), "ms/update", flush=True)
                buffer.clear()
                if not pilot and step in (HALF, STEPS):
                    checkpoints[str(step)] = save_model(path / f"step-{step}.pt", net,
                                                         seed, arm, step, manifest)
                prior, mark = step, perf_counter()
    require(prior == steps, "incomplete updates")
    params = dict(**parameters, with_grad_every_update=parameters["requires_grad"],
                  ever_nonzero_gradient=audit.active())
    require(0 < params["ever_nonzero_gradient"] <= params["excluding_padding"],
            "invalid active parameter count")
    train_seconds = perf_counter() - started
    reads = io_stats(data, baseline)
    require({k: s["frames"] for k, s in reads.items()} == order["expected_frame_reads"],
            "unexpected per-release frame access count")
    probes = {}
    if pilot:
        baseline = {k: p.io.copy() for k, p in data.items()}
        del opt, audit, batch, metrics
        net.eval()
        probes = dict(seconds_per_update=post_warmup, **probe(net, data, budget))
        probes["io"] = io_stats(data, baseline)
    results = dict(manifest=manifest, curve=file_digest(path / "curve.jsonl"), training_io=reads,
                   parameters=params, updates=steps, train_seconds=train_seconds,
                   elapsed_seconds=perf_counter() - started, resources=budget.check(),
                   bytes_before_receipt=sum(p.stat().st_size for p in path.iterdir()),
                   checkpoints=checkpoints, probes=probes, finished_utc=utc().isoformat())
    save(path / "complete.json", results)
    return results


def projection(arms, sizes, setup_seconds):
    """Include both repeats and releases, paired timings, plus an explicit margin."""
    action_batches = sum((sizes[k]["dev"] + EVAL_BATCH - 1) // EVAL_BATCH for k in SPLITS)
    video_batches = (sizes["video"]["dev"] + EVAL_BATCH - 1) // EVAL_BATCH
    estimate = {}
    for name in sorted(arms):
        run = arms[name]
        probe = run["probes"]
        train = run["train_seconds"] + (STEPS - PILOT_STEPS) * probe["seconds_per_update"]
        evaluation = ((1 + len(MODES)) * action_batches * probe["action_batch_s"]
                      + video_batches * probe["video_batch_s"])
        timing = (TRIALS * len(SCENARIOS) + BENCH_WARMUP) * probe["paired_event_s"]
        estimate[name] = dict(train_s=train, development_s=evaluation, paired_timing_s=timing)
    raw = 2 * sum(sum(t.values()) for t in estimate.values()) + 3 * setup_seconds
    total = raw * 1.15 + 600
    return dict(by_arm_one_seed=estimate, nominal_seconds=raw, margin=.15, overhead_seconds=600,
                projected_seconds=total, admitted=total <= LIMIT_SECONDS,
                checkpoint_tensor_bytes=2 * sum(PARAMETERS[a[0]] * 4 for _, a in RUNS))


def train_stage(stage, root: Path, *, pilot):
    arms, matches = {}, {}
    sequence = [(PILOT_SEED, arm) for arm in PILOT_ARMS] if pilot else RUNS
    initial = perf_counter()
    data, witnesses = open_split(root, "train")
    sizes = verify_audits(root)
    with (stage.path / "isolation.npy").open("xb") as f:
        np.save(f, witnesses, allow_pickle=False)
    setup = perf_counter() - initial
    stage.budget.check()
    required = 0 if pilot else 2 * sum(PARAMETERS[a[0]] * 4 for _, a in RUNS)
    require(shutil.disk_usage(stage.path).free > required + 2 * 1024**3, "insufficient output space")
    for seed, arm in sequence:
        key = run_name(seed, arm)
        arms[key] = run_arm(stage.path / key, data, seed, arm, stage.budget, matches, stage.plan, pilot)
        gc.collect()
        stage.budget.check()
    require(verify_audits(root) == sizes, "upstream changed during training")
    result = dict(arms=arms, matches=matches, setup_seconds=setup,
                  sequence=[run_name(*pair) for pair in sequence],
                  populations={k: part.stats() for k, part in data.items()})
    if pilot:
        result["projection"] = projection(arms, sizes, setup)
        result["projection_populations"] = sizes
    return result
