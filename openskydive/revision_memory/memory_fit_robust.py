"""M5 paired training using the original M2 renderer, objectives and M3 training augmentation."""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
import os
import time

import torch

from .memory_episode import LENGTH
from .memory_fit_reader import augment, schedule
from .memory_fit_shared import build_bank, balanced_loss, objective
from .memory_robust import ROBUST_ARMS, ROBUST_FORMAT, ROBUST_SEEDS
from .memory_shared import SharedNet
from .train_memory import ROOT, OUT, dump, sample_gpu, sha

ROBUST_OUT = OUT/"robust"
STEPS, BATCH = 600, 6
SOURCES = ("research/REVISION_MEMORY_TRAIN_ROBUST_PLAN.md", *(
    "openskydive/revision_memory/"+name+".py" for name in
    ("scenario", "benchmark", "memory", "train_memory", "memory_episode", "memory_shared",
     "memory_fit_shared", "memory_reader", "memory_fit_reader", "memory_robust", "memory_fit_robust")))


def augmented(batch, shift, gain, bias):
    frames, current, side, q, target = batch
    source = torch.cat((frames, current[:, None]), 1)
    transformed = augment(source, shift, gain, bias)
    return transformed[:, :-1], transformed[:, -1], side, q, target


def loss(net, arm, batch, upper):
    if arm not in ROBUST_ARMS:
        raise ValueError("Unexpected M5 arm")
    if arm != "writer_aug":
        return objective(net, True, batch, upper)
    frames, _, _, q, target = batch
    h, code = net.describe(frames)
    membership = balanced_loss(net.single(h).squeeze(-1), q, 1-q)
    eligible = q[:, :, None]*q[:, None, :]*upper
    complementary = balanced_loss(net.complement(code), eligible*target, eligible*(1-target))
    terms = torch.stack((membership.new_zeros(()), membership.detach(), complementary.detach()))
    return membership+complementary, terms


def monitor(event, device):
    if device != "cuda":
        return
    state = sample_gpu()
    if torch.cuda.is_initialized():
        state.update(reserved_mib=round(torch.cuda.max_memory_reserved()/2**20, 2),
                     allocated_mib=round(torch.cuda.max_memory_allocated()/2**20, 2))
    with (ROBUST_OUT/"load.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(dict(event=event, **state))+"\n")
    if event.startswith("before") and (state["free_mib"] < 16384 or state["busy_pct"] > 30):
        raise RuntimeError("GPU busy before M5 training")
    if state["free_mib"] < 10240 or state.get("reserved_mib", 0) > 6144:
        raise RuntimeError("GPU headroom insufficient")


def train(data, seed, device):
    torch.manual_seed(seed)
    initial = SharedNet()
    nets = {name: deepcopy(initial).to(device) for name in ROBUST_ARMS}
    opts = {name: torch.optim.AdamW(net.parameters(), lr=.0025, weight_decay=.001, foreach=False)
            for name, net in nets.items()}
    draws, hashes = schedule(seed, steps=STEPS, batch=BATCH)
    rows, shift, gain, bias = (x.to(device) for x in draws)
    upper = torch.ones(LENGTH, LENGTH, device=device).triu(1)
    log = []
    for step in range(STEPS):
        clean = tuple(x.index_select(0, rows[step]) for x in data)
        altered = augmented(clean, shift[step], gain[step], bias[step])
        batch_log = []
        for method, net in nets.items():
            opt = opts[method]
            opt.zero_grad(set_to_none=True)
            value, details = loss(net, method, clean if method == "clean" else altered, upper)
            value.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            batch_log.append(details)
        log.append(torch.stack(batch_log))
        if (step+1) % 100 == 0:
            rolling = torch.stack(log[-100:]).mean(0).cpu()
            assert torch.isfinite(rolling).all()
            print(seed, step+1, rolling.numpy().round(6), flush=True)
            monitor(f"{seed}-{step+1}", device)
    curve = torch.stack(log).cpu().numpy()
    weights = {name: {k: t.detach().cpu() for k, t in net.state_dict().items()}
               for name, net in nets.items()}
    assert all(torch.isfinite(p).all() for values in weights.values() for p in values.values())
    for key, value in initial.direction.state_dict().items():
        assert torch.equal(weights["writer_aug"]["direction."+key], value)
    file = ROBUST_OUT/f"{seed}.pt"
    with file.open("xb") as f:
        torch.save(dict(format=ROBUST_FORMAT, seed=seed, steps=STEPS, nets=weights), f)
    stats = dict(weights=sha(file), seed=seed, arms=list(nets),
                 sampling_sha256=dict(zip(("rows", "shift", "gain", "bias"), hashes)),
                 parameters_each=sum(p.numel() for p in initial.parameters()),
                 trained={name: sum(p.numel() for p in net.parameters() if p.grad is not None)
                          for name, net in nets.items()},
                 terms=["direction", "quality", "complement"],
                 loss_every_20=curve.reshape(-1, 20, len(nets), 3).mean(1).tolist())
    dump(file.with_suffix(".json"), stats)
    return stats["weights"]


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
    ROBUST_OUT.mkdir(exist_ok=True, parents=True)
    lock = dict(source={f: sha(ROOT/f) for f in SOURCES}, seeds=list(ROBUST_SEEDS),
                arms=list(ROBUST_ARMS), steps=STEPS, batch=BATCH, device=args.device,
                torch=str(torch.__version__), training_scenes=240,
                m2=sha(OUT/"mixed"/"trained.json"), m3=sha(OUT/"readers"/"trained.json"))
    if args.resume:
        assert json.loads((ROBUST_OUT/"lock.json").read_bytes()) == lock
    else:
        dump(ROBUST_OUT/"lock.json", lock)
    started = time.monotonic()
    data, labels = build_bank()
    assert labels == json.loads((OUT/"mixed"/"supervision.json").read_bytes())
    if (ROBUST_OUT/"training.json").exists():
        assert json.loads((ROBUST_OUT/"training.json").read_bytes()) == labels
    else:
        dump(ROBUST_OUT/"training.json", labels)
    print("M2 proxy counts verified", labels, flush=True)
    for n in range(3):
        monitor(f"before-{n}", args.device)
    if args.device == "cuda":
        assert "5090" in torch.cuda.get_device_name(0)
        torch.cuda.set_per_process_memory_fraction(6*2**30/torch.cuda.get_device_properties(0).total_memory, 0)
    data = tuple(x.to(args.device) for x in data)
    manifest = {}
    for seed in ROBUST_SEEDS:
        file = ROBUST_OUT/f"{seed}.pt"
        if args.resume and file.with_suffix(".json").exists():
            manifest[file.name] = json.loads(file.with_suffix(".json").read_bytes())["weights"]
            assert manifest[file.name] == sha(file)
        else:
            manifest[file.name] = train(data, seed, args.device)
        print("Finished", seed, "seconds", round(time.monotonic()-started, 2), flush=True)
    monitor("done", args.device)
    assert all(sha(ROOT/k) == h for k, h in lock["source"].items())
    dump(ROBUST_OUT/"trained.json", dict(lock=sha(ROBUST_OUT/"lock.json"),
                                         weights=manifest, elapsed=time.monotonic()-started))


if __name__ == "__main__":
    main()
