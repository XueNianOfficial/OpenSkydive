"""Train one shared writer/reader and a paired no-complement control on mixed durations."""
from __future__ import annotations
import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from .memory import SHAPE
from .memory_episode import LENGTH, make_episode, proxy_matrix, targets
from .memory_shared import MIXED_FORMAT, MIXED_SEEDS, SharedNet
from .train_memory import ROOT, OUT, dump, sha, sample_gpu

TRAIN, BATCH, STEPS = 240, 6, 600
MIXED_OUT = OUT/"mixed"
FILES = ("research/REVISION_MEMORY_TRAIN_MIXED_PLAN.md", *(
    "openskydive/revision_memory/"+name+".py" for name in
    ("scenario", "benchmark", "memory", "train_memory", "memory_episode", "memory_shared", "memory_fit_shared")))


def build_bank():
    n = 4*TRAIN
    images = np.empty((n, LENGTH, *SHAPE), np.uint8)
    forks = np.empty((n, *SHAPE), np.uint8)
    directions = np.full((n, LENGTH), -1, np.int64)
    potential = np.empty((n, LENGTH), np.float32)
    target = np.empty((n, LENGTH, LENGTH), np.float32)
    stats = dict(histories=n, timings=TRAIN, full_pairs=0, duplicate_pairs=0,
                 adjacent_histories=0, same_side_adjacent=0, single_ticks=0,
                 q_matches_support=0)
    for k in range(n):
        p = make_episode(k//4, k%4, split="train")
        assert p.split == "train" and p.prepared
        images[k], forks[k] = p.frames, p.current
        scores = proxy_matrix(p)
        assert np.array_equal(np.unique(scores), [-1, 0.5, 1.0])
        q, v = targets(scores)
        potential[k], target[k] = q, v
        a, b = p.evidence
        directions[k, list(a)] = p.sides[0]
        directions[k, list(b)] = p.sides[1]
        assert np.array_equal(q, directions[k] >= 0)
        assert np.sum(v) == 2*len(a)*len(b) and np.all(v[np.ix_(a, b)] == 1)
        stats["q_matches_support"] += 1
        stats["full_pairs"] += len(a)*len(b)
        stats["duplicate_pairs"] += sum(len(x)*(len(x)-1)//2 for x in (a, b))
        stats["single_ticks"] += (len(a) == 1) + (len(b) == 1)
        if b[0] == a[-1]+1:
            stats["adjacent_histories"] += 1
            stats["same_side_adjacent"] += int(p.sides[0] == p.sides[1])
    assert np.all(forks.reshape(-1, 4, *SHAPE) == forks[::4, None])
    return tuple(torch.from_numpy(v) for v in (images, forks, directions, potential, target)), stats


def balanced_loss(logits, positive, negative):
    pos = positive.sum()
    neg = negative.sum()
    loss = ((F.softplus(-logits)*positive).sum()/pos.clamp_min(1)
            + (F.softplus(logits)*negative).sum()/neg.clamp_min(1))
    return loss/((pos > 0).float()+(neg > 0).float()).clamp_min(1)


def objective(net, use_pair, batch, upper):
    frames, current, side, potential, paired = batch
    if use_pair:
        h, code = net.describe(frames)
    else:
        h = net.encode(frames)
    q = net.single(h).squeeze(-1)
    d = net.directions(h, net.encode(current))
    left_right = F.cross_entropy(d.flatten(0, 1), side.flatten(), ignore_index=-1)
    identify = balanced_loss(q, potential, 1-potential)
    complementary = identify.new_zeros(())
    if use_pair:
        # Only eligible pairs train this head. Ineligible pairs are modelled by q.
        eligible = potential[:, :, None]*potential[:, None, :]*upper
        complementary = balanced_loss(net.complement(code), eligible*paired, eligible*(1-paired))
    return (left_right + identify + complementary,
            torch.stack((left_right.detach(), identify.detach(), complementary.detach())))


def monitor(event, device):
    if device != "cuda":
        return
    state = sample_gpu()
    if torch.cuda.is_initialized():
        state.update(reserved_mib=round(torch.cuda.max_memory_reserved()/2**20, 2),
                     allocated_mib=round(torch.cuda.max_memory_allocated()/2**20, 2))
    with (MIXED_OUT/"load.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(dict(event=event, **state))+"\n")
    if event.startswith("before") and (state["free_mib"] < 16384 or state["busy_pct"] > 30):
        raise RuntimeError("GPU busy before mixed-duration training")
    if state["free_mib"] < 10240 or state.get("reserved_mib", 0) > 6144:
        raise RuntimeError("Insufficient GPU headroom")


def train(bank, seed, device):
    torch.manual_seed(seed)
    initial = SharedNet()
    nets = {name: deepcopy(initial).to(device) for name in ("joint", "no_pair")}
    optimizers = {name: torch.optim.AdamW(net.parameters(), lr=.0025, weight_decay=.001, foreach=False)
                  for name, net in nets.items()}
    rng = torch.Generator().manual_seed(seed+307)
    scenes = torch.randint(TRAIN, (STEPS, BATCH), generator=rng)
    rows = (4*scenes[:, :, None]+torch.arange(4)).reshape(STEPS, -1)
    digest = hashlib.sha256(rows.numpy().tobytes()).hexdigest()
    rows = rows.to(device)
    upper = torch.ones(LENGTH, LENGTH, device=device).triu(1)
    history = []
    for step in range(STEPS):
        batch = tuple(a.index_select(0, rows[step]) for a in bank)
        losses = []
        for key, net in nets.items():
            opt = optimizers[key]
            opt.zero_grad(set_to_none=True)
            loss, terms = objective(net, key == "joint", batch, upper)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            losses.append(terms)
        history.append(torch.stack(losses))
        if (step+1) % 100 == 0:
            rolling = torch.stack(history[-100:]).mean(0).cpu().numpy()
            assert np.isfinite(rolling).all()
            print("seed", seed, "step", step+1, rolling.round(6), flush=True)
            monitor(f"{seed}-{step+1}", device)
    log = torch.stack(history).cpu().numpy()
    weights = {k: {key: value.detach().cpu() for key, value in net.state_dict().items()}
               for k, net in nets.items()}
    assert all(torch.isfinite(v).all() for state in weights.values() for v in state.values())
    path = MIXED_OUT/f"{seed}.pt"
    with path.open("xb") as f:
        torch.save(dict(format=MIXED_FORMAT, seed=seed, steps=STEPS, nets=weights), f)
    report = dict(weights=sha(path), seed=seed, batch_sha256=digest, models=list(nets),
                  parameters=sum(v.numel() for v in initial.parameters()),
                  learned={name: sum(v.numel() for v in net.parameters() if v.grad is not None)
                           for name, net in nets.items()},
                  terms=["direction", "quality", "complement"],
                  mean_terms_per_20=log.reshape(-1, 20, 2, 3).mean(1).tolist())
    dump(path.with_suffix(".json"), report)
    return report["weights"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", required=True, choices=("cpu", "cuda"))
    ap.add_argument("--resume", action="store_true")
    opt = ap.parse_args()
    assert __debug__
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    MIXED_OUT.mkdir(parents=True, exist_ok=True)
    lock = dict(source={f: sha(ROOT/f) for f in FILES}, seeds=list(MIXED_SEEDS), steps=STEPS,
                device=opt.device, torch=str(torch.__version__), batch=BATCH, training_scenes=TRAIN)
    path = MIXED_OUT/"lock.json"
    if opt.resume:
        assert json.loads(path.read_bytes()) == lock
    else:
        dump(path, lock)
    start = time.monotonic()
    bank, stats = build_bank()
    out = MIXED_OUT/"supervision.json"
    if out.exists():
        assert json.loads(out.read_bytes()) == stats
    else:
        dump(out, stats)
    print("train proxy", stats, flush=True)
    for k in range(3):
        monitor(f"before-{k}", opt.device)
    if opt.device == "cuda":
        assert "5090" in torch.cuda.get_device_name(0)
        torch.cuda.set_per_process_memory_fraction(6*2**30/torch.cuda.get_device_properties(0).total_memory, 0)
    bank = tuple(x.to(opt.device) for x in bank)
    manifest = {}
    for seed in MIXED_SEEDS:
        path = MIXED_OUT/f"{seed}.pt"
        if opt.resume and path.with_suffix(".json").exists():
            manifest[path.name] = json.loads(path.with_suffix(".json").read_bytes())["weights"]
            assert sha(path) == manifest[path.name]
        else:
            manifest[path.name] = train(bank, seed, opt.device)
        print("complete", seed, "elapsed", time.monotonic()-start, flush=True)
    monitor("done", opt.device)
    assert all(sha(ROOT/f) == h for f, h in lock["source"].items())
    dump(MIXED_OUT/"trained.json", dict(lock=sha(MIXED_OUT/"lock.json"), weights=manifest))


if __name__ == "__main__":
    main()
