"""M4 conditional on a complete, verified CPU teacher manifest. No new rollouts."""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
import os
import time

import numpy as np
import torch
from torch.nn import functional as F

from .memory import SHAPE
from .memory_action import ACTION_ARMS, ACTION_FORMAT, ACTION_SEEDS, CONTEXTS, ActionNet
from .memory_action_pilot import PAIR, coverage
from .memory_action_teacher import (
    ACTION_OUT, LABELS, TRAIN_IDS, gather_samples, normalize, verify_teacher,
)
from .memory_episode import LENGTH
from .train_memory import ROOT, dump, sample_gpu, sha

BATCH, STEPS = 6, 600
SOURCE = ("openskydive/revision_memory/memory_fit_action.py",)


def training_bank():
    n = len(TRAIN_IDS)*len(CONTEXTS)
    images = np.empty((n, 4, LENGTH, *SHAPE), np.uint8)
    raw = np.empty((n, 2, len(PAIR)), np.float32)
    for i, seed in enumerate(TRAIN_IDS):
        with np.load(LABELS/f"{seed}.npz", allow_pickle=False) as row:
            for k, name in enumerate(CONTEXTS):
                index = i*len(CONTEXTS)+k
                samples = gather_samples(seed, "train", name)
                assert np.array_equal(coverage(samples[0]), row["support"][k])
                for h, p in enumerate(samples):
                    images[index, h] = p.frames
                raw[index, 0] = row["v"][k]
                raw[index, 1] = row["support"][k]/2
    target, q = normalize(raw)
    assert (raw >= 0).all() and (raw <= 1).all()
    stats = {"views": n, "histories": n*4, "equal": (np.ptp(raw, axis=-1) == 0).sum(axis=0).tolist(),
             "label_order": ["action", "coverage"], "raw_mean": raw.mean(axis=(0, 2), dtype=np.float64).tolist(),
             "raw_sha256": hashlib.sha256(raw.tobytes()).hexdigest(),
             "normalized_sha256": hashlib.sha256(target.tobytes()).hexdigest()}
    return tuple(torch.from_numpy(x) for x in (images, target, q)), stats


def schedule(seed):
    rng = np.random.default_rng(np.random.SeedSequence([seed, 35814]))
    scenes = rng.integers(0, len(TRAIN_IDS), (STEPS, BATCH), dtype=np.int64)
    contexts = np.repeat(np.arange(len(CONTEXTS), dtype=np.int64), 2)
    indices = len(CONTEXTS)*scenes+contexts[None]
    return torch.from_numpy(indices), hashlib.sha256(indices.tobytes()).hexdigest()


def objective(net, method, batch, ij):
    if method not in ACTION_ARMS:
        raise ValueError("Unknown training arm")
    images, target, q = batch
    mode = int(method.startswith("coverage_"))
    score, confidence = net(images.flatten(0, 1), *ij, pair=method.endswith("_pair"))
    expected = target[:, mode, None, :].expand(-1, 4, -1).flatten(0, 1)
    potential = q[:, mode, None, :].expand(-1, 4, -1).flatten(0, 1)
    regression = F.mse_loss(score, expected)
    auxiliary = F.mse_loss(confidence, potential)
    return regression+auxiliary, torch.stack((regression.detach(), auxiliary.detach()))


def monitor(event, device):
    if device != "cuda":
        return
    state = sample_gpu()
    if torch.cuda.is_initialized():
        state.update(reserved_mib=round(torch.cuda.max_memory_reserved()/2**20, 2),
                     allocated_mib=round(torch.cuda.max_memory_allocated()/2**20, 2))
    with (ACTION_OUT/"load.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(dict(event=event, **state))+"\n")
    if event.startswith("before") and (state["free_mib"] < 16384 or state["busy_pct"] > 30):
        raise RuntimeError("GPU busy before M4 training")
    if state["free_mib"] < 10240 or state.get("reserved_mib", 0) > 6144:
        raise RuntimeError("GPU headroom insufficient")


def train(data, seed, device):
    torch.manual_seed(seed)
    base = ActionNet()
    models = {k: deepcopy(base).to(device) for k in ACTION_ARMS}
    optimizers = {k: torch.optim.AdamW(v.parameters(), lr=.0025, weight_decay=.001, foreach=False)
                  for k, v in models.items()}
    order, digest = schedule(seed)
    rows = order.to(device)
    ij = tuple(torch.tensor(column, device=device) for column in PAIR.T)
    history = []
    for step in range(STEPS):
        batch = tuple(x.index_select(0, rows[step]) for x in data)
        log = []
        for method, net in models.items():
            opt = optimizers[method]
            opt.zero_grad(set_to_none=True)
            value, terms = objective(net, method, batch, ij)
            value.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
            opt.step()
            log.append(terms)
        history.append(torch.stack(log))
        if (step+1) % 100 == 0:
            rolling = torch.stack(history[-100:]).mean(0).cpu().numpy()
            assert np.isfinite(rolling).all()
            print(seed, step+1, rolling.round(6), flush=True)
            monitor(f"{seed}-{step+1}", device)
    curve = torch.stack(history).cpu().numpy()
    states = {name: {k: t.detach().cpu() for k, t in model.state_dict().items()}
              for name, model in models.items()}
    assert all(torch.isfinite(v).all() for state in states.values() for v in state.values())
    checkpoint = dict(seed=seed, format=ACTION_FORMAT, steps=STEPS, nets=states)
    path = ACTION_OUT/f"{seed}.pt"
    with path.open("xb") as f:
        torch.save(checkpoint, f)
    summary = dict(seed=seed, models=list(models), weights=sha(path), order_sha256=digest,
                   parameters_each=sum(p.numel() for p in base.parameters()),
                   trained={k: sum(p.numel() for p in model.parameters() if p.grad is not None)
                            for k, model in models.items()},
                   terms=["matrix", "potential"], loss_every_20=curve.reshape(-1, 20, 4, 2).mean(1).tolist())
    dump(path.with_suffix(".json"), summary)
    return summary["weights"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", required=True, choices=("cuda", "cpu"))
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    assert __debug__
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    verify_teacher()
    started = time.monotonic()
    lock = dict(teacher=sha(LABELS/"complete.json"), source={f: sha(ROOT/f) for f in SOURCE},
                seeds=list(ACTION_SEEDS), contexts=list(CONTEXTS), arms=list(ACTION_ARMS),
                device=args.device, steps=STEPS, batch=BATCH, torch=str(torch.__version__))
    if args.resume:
        assert json.loads((ACTION_OUT/"lock.json").read_bytes()) == lock
    else:
        dump(ACTION_OUT/"lock.json", lock)
    data, stats = training_bank()
    if (ACTION_OUT/"training.json").exists():
        assert json.loads((ACTION_OUT/"training.json").read_bytes()) == stats
    else:
        dump(ACTION_OUT/"training.json", stats)
    print(stats, flush=True)
    for n in range(3):
        monitor(f"before-{n}", args.device)
    if args.device == "cuda":
        assert "5090" in torch.cuda.get_device_name(0)
        torch.cuda.set_per_process_memory_fraction(6*2**30/torch.cuda.get_device_properties(0).total_memory, 0)
    data = tuple(x.to(args.device) for x in data)
    manifest = {}
    for seed in ACTION_SEEDS:
        name = f"{seed}.pt"
        metadata = ACTION_OUT/f"{seed}.json"
        if args.resume and metadata.exists():
            manifest[name] = json.loads(metadata.read_bytes())["weights"]
            assert sha(ACTION_OUT/name) == manifest[name]
        else:
            manifest[name] = train(data, seed, args.device)
        print("Stored", name, "elapsed", round(time.monotonic()-started, 3), flush=True)
    monitor("done", args.device)
    assert all(sha(ROOT/n) == h for n, h in lock["source"].items())
    assert sha(LABELS/"complete.json") == lock["teacher"]
    dump(ACTION_OUT/"trained.json", dict(lock=sha(ACTION_OUT/"lock.json"), weights=manifest,
                                        elapsed=time.monotonic()-started))


if __name__ == "__main__":
    main()
