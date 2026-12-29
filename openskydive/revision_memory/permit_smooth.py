"""One frozen training comparison: soft spatial pooling during fitting, hard max at deployment."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .permit import FORMAT, MODELS, SEEDS, PixelNet
from .permit_train import (BATCH, DECAY, RATE, STEPS, TRAIN, dataset, development, digest, fingerprints,
                           manifest, require, save)

PLAN = Path("research/REVISION_PERMIT_SMOOTH_REGISTER.zh-CN.md")
BASE = "d516e327cecce8565a5e3cf3134c8d0f970763905ee60d16f75a679ed6d28450"


def registration():
    shared = manifest()
    require(STEPS == 256 and digest(PLAN) == "2c1e96ca917d2d8b997f4587b476a5252d2154dc5db7cb7582da3d32d09eba19")
    serialized = json.dumps(shared, indent=2, sort_keys=True, allow_nan=False) + "\n"
    from hashlib import sha256
    require(sha256(serialized.encode()).hexdigest() == BASE)
    return dict(shared=shared, baseline=BASE, source=digest(Path(__file__)), plan=digest(PLAN),
                start_temperature=.2, final_temperature=.02, deployment="hard_max")


def field(model, rgb, reference):
    image = torch.cat((rgb, reference), dim=1) if model.arm == "pair" else rgb
    pixels = image.flatten(2).transpose(1, 2).contiguous().float().div_(255.)
    return model.net(pixels).squeeze(-1)


def pooled(model, rgb, reference, step):
    value = field(model, rgb, reference)
    tau = .2*(.02/.2)**(step/255)
    score = tau * (torch.logsumexp(value/tau, dim=1) - math.log(value.shape[1]))
    return -score if model.arm == "locked" else score


@torch.inference_mode()
def inspect(model, data):
    x, reference, y = data
    require(torch.equal(y, torch.tensor([0., 1.]).repeat(len(x)//2)))
    rows = []
    for start in range(0, len(x), 16):
        current, initial = x[start:start+16], reference[start:start+16]
        value = field(model, current, initial)
        high = value.amax(1, keepdim=True)
        hard = model(current, initial)
        require(torch.equal(high[:, 0], -hard if model.arm == "locked" else hard))
        change = (current[0::2] != current[1::2]).any(1).flatten(1)
        require((change.sum(1) == 35).all())
        tie = high[0::2, 0] == high[1::2, 0]
        on_lamp = ((value == high) & change.repeat_interleave(2, dim=0)).any(1)
        rows.append(torch.stack((tie, on_lamp[0::2], on_lamp[1::2]), dim=1))
    matrix = torch.cat(rows)
    result = {}
    for flag, label in enumerate(("plain", "decoy")):
        same, off, on = matrix[flag::2].unbind(1)
        result[label] = dict(pairs=len(same), equal=int(same.sum()), hits_off=int(off.sum()),
                             hits_on=int(on.sum()), equal_neither=int((same & ~off & ~on).sum()))
    return result


def fit(data, seed):
    x, reference, labels = data
    sampler = torch.Generator().manual_seed(seed)
    order = torch.randint(len(TRAIN), (STEPS, BATCH), generator=sampler)
    batches = (4*order[:, :, None] + torch.arange(4)).flatten(1)
    models, optimizers, losses = {}, {}, {name:[] for name in MODELS}
    for name in MODELS:
        torch.manual_seed(seed)
        models[name] = PixelNet(name)
        optimizers[name] = torch.optim.AdamW(models[name].parameters(), lr=RATE, weight_decay=DECAY)
    require(all(torch.equal(a,b) for a,b in zip(models["rgb"].parameters(), models["locked"].parameters())))
    initial_scores = {name:inspect(model, data) for name,model in models.items()}
    require(initial_scores["rgb"] == initial_scores["locked"])
    for step, ids in enumerate(batches):
        current, initial, targets = x[ids], reference[ids], labels[ids]
        for name, net in models.items():
            opt = optimizers[name]
            opt.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(pooled(net, current, initial, step), targets)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite loss")
            loss.backward()
            opt.step()
            losses[name].append(float(loss.detach()))
    params = {name:net.eval().state_dict() for name,net in models.items()}
    report = {n:dict(first16=float(np.mean(v[:16])), last16=float(np.mean(v[-16:]))) for n,v in losses.items()}
    return params, report, initial_scores


def train(folder):
    lock = folder / "lock.json"
    state = json.loads(lock.read_text("utf-8"))
    require(state == registration() and set(folder.iterdir()) == {lock})
    data = dataset("train")
    require(fingerprints(data) == state["shared"]["train"])
    report = dict(format=FORMAT, seeds=list(SEEDS), lock=digest(lock), weights={}, losses={}, initial={})
    for seed in SEEDS:
        params, losses, initial = fit(data, seed)
        path = folder/f"{seed}.pt"
        with path.open("xb") as output:
            torch.save(dict(format=FORMAT, seed=seed, nets=params, lock=report["lock"]), output)
        report["weights"][path.name] = digest(path)
        report["losses"][seed], report["initial"][seed] = losses, initial
        print(seed, losses, flush=True)
    require(state == registration() and digest(lock) == report["lock"])
    save(folder/"trained.json", report)
    dev = development(folder)
    save(folder/"dev.json", dev)
    print({name:{c:v["rows"][-1] for c,v in r.items()} for name,r in dev.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("lock", "train", "check"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.stage == "lock":
        lock = registration()
        args.out.mkdir(parents=True, exist_ok=False)
        save(args.out/"lock.json", lock)
        print("Smoothed training lock", digest(args.out/"lock.json"))
    elif args.stage == "train":
        train(args.out)
    else:
        require(registration() == json.loads((args.out/"lock.json").read_text("utf-8")))
        require(development(args.out) == json.loads((args.out/"dev.json").read_text("utf-8")))
        print("Smoothed training hashes and hard-max development predictions verified")


if __name__ == "__main__":
    main()
