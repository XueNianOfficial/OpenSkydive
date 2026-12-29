"""Controlled 2x2 M3 training. This module never opens a held-out domain."""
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
from .memory_episode import LENGTH, make_episode
from .memory_reader import (
    READER_ARMS, READER_FORMAT, READER_SEEDS, FlatReader, RelativeReader,
)
from .train_memory import ROOT, OUT, dump, sha, sample_gpu, balanced

READERS = OUT/"readers"
TRAIN, BATCH, STEPS = 240, 6, 600
SOURCE = ("research/REVISION_MEMORY_TRAIN_READER_PLAN.md", *(
    "openskydive/revision_memory/"+name+".py" for name in
    ("scenario", "benchmark", "memory", "train_memory", "memory_episode", "memory_reader",
     "memory_fit_reader")))


def training_bank():
    pixels = np.empty((4*TRAIN, LENGTH+1, *SHAPE), np.uint8)
    labels = np.full((4*TRAIN, LENGTH), -1, np.int64)
    for row in range(4*TRAIN):
        p = make_episode(row//4, row%4, "train")
        assert p.split == "train" and p.prepared
        pixels[row, :-1] = p.frames
        pixels[row, -1] = p.current
        for group, side in zip(p.evidence, p.sides):
            labels[row, list(group)] = side
    assert np.all(pixels[::4, None, -1] == pixels[:, -1].reshape(-1, 4, *SHAPE))
    return torch.from_numpy(pixels), torch.from_numpy(labels)


def schedule(seed, steps=STEPS, batch=BATCH):
    rng = np.random.default_rng(np.random.SeedSequence([seed, 580022]))
    scenes = rng.integers(0, TRAIN, (steps, batch), dtype=np.int64)
    rows = (4*scenes[:, :, None]+np.arange(4)).reshape(steps, -1)
    move = rng.integers(-2, 3, (steps, batch, 2), dtype=np.int64)
    gain = rng.uniform(.94, 1.06, (steps, batch, 3)).astype(np.float32)
    bias = rng.integers(-5, 6, (steps, batch, 3)).astype(np.float32)
    values = [rows, move, gain, bias]
    hashes = [hashlib.sha256(x.tobytes()).hexdigest() for x in values]
    return tuple(torch.from_numpy(x) for x in values), hashes


def augment(pixels, shift, gain, bias):
    """Each group of four histories, including every fork image, shares one transform."""
    _, steps, channels, height, width = pixels.shape
    b = len(shift)
    if len(pixels) != 4*b or channels != 3 or shift.shape != (b, 2):
        raise ValueError("Expected full batches of four histories")
    xx = torch.arange(width, device=pixels.device)[None, :]-shift[:, 0, None]
    yy = torch.arange(height, device=pixels.device)[None, :]-shift[:, 1, None]
    xx, yy = xx.clamp(0, width-1), yy.clamp(0, height-1)
    positions = (yy[:, :, None]*width+xx[:, None, :]).reshape(b, 1, -1)
    source = pixels.reshape(b, 4*steps*channels, height*width)
    shifted = torch.gather(source, 2, positions.expand_as(source))
    rgb = shifted.reshape(b, 4*steps, channels, height, width).float()
    result = rgb*gain[:, None, :, None, None]+bias[:, None, :, None, None]
    return result.round().clamp(0, 255).to(torch.uint8).reshape_as(pixels)


def initialize(seed):
    torch.manual_seed(seed)
    flat = FlatReader()
    torch.manual_seed(seed)
    relative = RelativeReader()
    assert all(torch.equal(v, flat.trunk.state_dict()[name])
               for name, v in relative.trunk.state_dict().items())
    return {"flat": flat, "flat_aug": deepcopy(flat),
            "relative": relative, "relative_aug": deepcopy(relative)}


def objective(net, pixels, labels):
    q, d = net(pixels[:, :-1], pixels[:, -1])
    presence = balanced(q, (labels >= 0).float())
    direction = F.cross_entropy(d.flatten(0, 1), labels.flatten(), ignore_index=-1)
    return presence+direction, torch.stack((presence.detach(), direction.detach()))


def monitor(event, device):
    if device != "cuda":
        return
    state = sample_gpu()
    if torch.cuda.is_initialized():
        state.update(reserved_mib=round(torch.cuda.max_memory_reserved()/2**20, 2),
                     allocated_mib=round(torch.cuda.max_memory_allocated()/2**20, 2))
    with (READERS/"load.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(dict(event=event, **state))+"\n")
    if event.startswith("before") and (state["free_mib"] < 16384 or state["busy_pct"] > 30):
        raise RuntimeError("GPU busy before readout training")
    if state["free_mib"] < 10240 or state.get("reserved_mib", 0) > 6144:
        raise RuntimeError("GPU headroom insufficient")


def train(data, seed, device):
    pixels, labels = data
    nets = {name: net.to(device) for name, net in initialize(seed).items()}
    optimizers = {name: torch.optim.AdamW(net.parameters(), lr=.0025, weight_decay=.001,
                                         foreach=False) for name, net in nets.items()}
    arrays, hashes = schedule(seed)
    indices, shift, gain, bias = (v.to(device) for v in arrays)
    log = []
    for step in range(STEPS):
        x = pixels.index_select(0, indices[step])
        y = labels.index_select(0, indices[step])
        transformed = augment(x, shift[step], gain[step], bias[step])
        terms = []
        for name, net in nets.items():
            opt = optimizers[name]
            opt.zero_grad(set_to_none=True)
            loss, stats = objective(net, transformed if name.endswith("_aug") else x, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
            opt.step()
            terms.append(stats)
        log.append(torch.stack(terms))
        if (step+1) % 100 == 0:
            rolling = torch.stack(log[-100:]).mean(0).cpu().numpy()
            assert np.isfinite(rolling).all()
            print(seed, step+1, rolling.round(6), flush=True)
            monitor(f"{seed}-{step+1}", device)
    values = torch.stack(log).cpu().numpy()
    states = {k: {n: v.detach().cpu() for n, v in model.state_dict().items()}
              for k, model in nets.items()}
    assert all(torch.isfinite(v).all() for state in states.values() for v in state.values())
    bundle = dict(format=READER_FORMAT, seed=seed, steps=STEPS, nets=states)
    file = READERS/f"{seed}.pt"
    with file.open("xb") as f:
        torch.save(bundle, f)
    report = dict(seed=seed, weights=sha(file), models=list(nets),
                  sampling_sha256=dict(zip(("rows", "shift", "gain", "bias"), hashes)),
                  parameters={name: sum(v.numel() for v in net.parameters()) for name, net in nets.items()},
                  trained={name: sum(v.numel() for v in net.parameters() if v.grad is not None)
                           for name, net in nets.items()}, terms=["presence", "direction"],
                  loss_every_20=values.reshape(-1, 20, 4, 2).mean(1).tolist())
    dump(file.with_suffix(".json"), report)
    return report["weights"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", required=True, choices=("cpu", "cuda"))
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    assert __debug__
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    READERS.mkdir(parents=True, exist_ok=True)
    lock = dict(source={f: sha(ROOT/f) for f in SOURCE}, seeds=list(READER_SEEDS),
                arms=list(READER_ARMS), device=args.device, torch=str(torch.__version__),
                training=TRAIN, steps=STEPS, batch=BATCH)
    if args.resume:
        assert json.loads((READERS/"lock.json").read_bytes()) == lock
    else:
        dump(READERS/"lock.json", lock)
    started = time.monotonic()
    data = training_bank()
    report = dict(histories=len(data[0]), visible=int((data[1] >= 0).sum()),
                  left=int((data[1] == 0).sum()), right=int((data[1] == 1).sum()),
                  labels_sha256=hashlib.sha256(data[1].numpy().tobytes()).hexdigest())
    if (READERS/"training.json").exists():
        assert json.loads((READERS/"training.json").read_bytes()) == report
    else:
        dump(READERS/"training.json", report)
    print("Training bank", report, flush=True)
    for n in range(3):
        monitor(f"before-{n}", args.device)
    if args.device == "cuda":
        assert "5090" in torch.cuda.get_device_name(0)
        torch.cuda.set_per_process_memory_fraction(6*2**30/torch.cuda.get_device_properties(0).total_memory, 0)
    data = tuple(x.to(args.device) for x in data)
    manifest = {}
    for seed in READER_SEEDS:
        name = f"{seed}.pt"
        info = READERS/f"{seed}.json"
        if args.resume and info.exists():
            manifest[name] = json.loads(info.read_bytes())["weights"]
            assert sha(READERS/name) == manifest[name]
        else:
            manifest[name] = train(data, seed, args.device)
        print("Stored", name, "elapsed", time.monotonic()-started, flush=True)
    monitor("done", args.device)
    assert all(sha(ROOT/f) == h for f, h in lock["source"].items())
    dump(READERS/"trained.json", dict(lock=sha(READERS/"lock.json"), weights=manifest))


if __name__ == "__main__":
    main()
