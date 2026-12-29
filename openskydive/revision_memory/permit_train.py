"""CPU-only permit evidence training and post-hoc M5 issued-action diagnostic."""
from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .permit import ARMS, FORMAT, MODELS, SEEDS, PixelNet, load_permit
from .scenario import HORIZON, TICK_MS, Episode, UP, make_prefix

STEPS = 256
RATE = .02
DECAY = .001
BATCH = 4
TRAIN = range(192)
DEV = range(384, 416)
SOURCE = Path("openskydive/revision_memory")
DESIGN = Path("research/REVISION_PERMIT_DESIGN.md")
PLAN = Path("research/REVISION_PERMIT_REGISTER.zh-CN.md")


def require(condition):
    if not condition:
        raise ValueError("Permit protocol check failed")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")


def family(seed, split):
    pool = {"train": TRAIN, "dev": DEV}[split]
    if seed not in pool:
        raise ValueError("Only the registered training and development families")
    rng = np.random.default_rng(np.random.SeedSequence([89600, int(split == "dev"), seed]))
    p = make_prefix(seed, seed % 4, split)
    swap = bool(rng.integers(2))
    n = int(rng.integers(1, 13))
    sends = rng.integers(0, 3, size=n)
    reference, current, labels = [], [], []
    for permit in (False, True):
        env = Episode(replace(p, gate_tick=n if permit else n+1), 0, swap)
        reference.append(env.rgb())
        for action in sends:
            env.advance(action)
        current.append(env.rgb())
        labels.append(env.labels()[1])
    require(labels == [False, True] and np.array_equal(reference[0], reference[1]))
    difference = (current[0] != current[1]).any(0)
    require(difference.sum() == 35 and difference[2:7, 37:44].all())
    x = int(rng.integers(5, 21) if rng.integers(2) == 0 else rng.integers(54, 69))
    raw = np.stack([reference[0], *current, *current])
    require(np.all(raw[:, :, 2:7, x:x+7] == np.array([25, 39, 57])[None, :, None, None]))
    raw[3:, :, 2:7, x:x+7] = np.array([53, 224, 111])[None, :, None, None]
    dx, dy = int(rng.integers(-3, 4)), int(rng.integers(-2, 3))
    shifted = np.pad(raw, ((0,0),(0,0),(2,2),(3,3)), mode="edge")[:, :, 2-dy:50-dy, 3-dx:83-dx]
    gain = rng.uniform(.94, 1.06, (1, 3, 1, 1))
    bias = rng.integers(-5, 6, (1, 3, 1, 1))
    images = np.rint(shifted*gain + bias).clip(0, 255).astype(np.uint8)
    return images, np.asarray(labels*2, dtype=np.float32)


def dataset(split):
    records = [family(seed, split) for seed in {"train": TRAIN, "dev": DEV}[split]]
    x, target = [torch.from_numpy(np.stack(v)) for v in zip(*records)]
    current = x[:, 1:].flatten(0, 1)
    initial = x[:, 0].repeat_interleave(4, dim=0)
    return current, initial, target.flatten()


def fingerprints(data):
    return [hashlib.sha256(t.numpy().tobytes()).hexdigest() for t in data]


def manifest():
    require(digest(DESIGN) == "396ef7954e7ca2c26bcb4ba51a42468c28439297248c4d67dc6bb3af52ed0afb")
    require(digest(PLAN) == "603887cd16fba2c4f76cce1dd6a06d05a9c4ee0174dc00bfa96b44403acb2ab3")
    paths = [SOURCE / n for n in ("control.py", "scenario.py", "permit.py", "permit_train.py")]
    paths.extend([DESIGN, PLAN, Path("tests/test_revision_permit.py")])
    return dict(format=FORMAT, files={p.as_posix():digest(p) for p in paths},
                steps=STEPS, learning_rate=RATE, weight_decay=DECAY, family_batch=BATCH,
                seeds=list(SEEDS), models=list(MODELS), arms=list(ARMS), threads=torch.get_num_threads(),
                interop=torch.get_num_interop_threads(), torch=str(torch.__version__), numpy=np.__version__,
                device="cpu", train=fingerprints(dataset("train")), dev=fingerprints(dataset("dev")))


def fit(data, seed):
    x, reference, labels = data
    require(len(x) == 4*len(TRAIN))
    sampler = torch.Generator().manual_seed(seed)
    order = torch.randint(len(TRAIN), (STEPS, BATCH), generator=sampler)
    batches = (4*order[:, :, None] + torch.arange(4)).flatten(1)
    models, optimizers, losses = {}, {}, {name:[] for name in MODELS}
    for name in MODELS:
        torch.manual_seed(seed)
        models[name] = PixelNet(name)
        optimizers[name] = torch.optim.AdamW(models[name].parameters(), lr=RATE, weight_decay=DECAY)
    require(all(torch.equal(a, b) for a,b in zip(models["rgb"].parameters(), models["locked"].parameters())))
    for ids in batches:
        current, initial, targets = x[ids], reference[ids], labels[ids]
        for name, net in models.items():
            opt = optimizers[name]
            opt.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(net(current, initial), targets)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite loss")
            loss.backward()
            opt.step()
            losses[name].append(float(loss.detach()))
    params = {name:net.eval().state_dict() for name,net in models.items()}
    report = {n:dict(first16=float(np.mean(v[:16])), last16=float(np.mean(v[-16:]))) for n,v in losses.items()}
    return params, report


def development(folder):
    x, ref, y = [a.numpy() for a in dataset("dev")]
    yes = y.astype(bool)
    cohort = np.arange(len(y)) % 4 >= 2
    report = {}
    for name in MODELS:
        gate = load_permit(folder, name)
        probs = gate.members(x, ref)
        mean = gate(x, ref, None, None)
        require(np.array_equal(mean, probs.mean(0) >= .5))
        pred = probs >= .5
        cases = {}
        for flag in (False, True):
            keep = cohort == flag
            cases["decoy" if flag else "plain"] = {
                "n": int(keep.sum()), "disagree": int(((pred != pred[0]).any(0) & keep).sum()),
                "rows": [dict(seed=seed, correct=int(((a == yes) & keep).sum()),
                              false_open=int((a & ~yes & keep).sum()), false_veto=int((~a & yes & keep).sum()))
                         for seed, a in zip((*SEEDS, "mean"), [*pred, mean])]
            }
        report[name] = cases
    return report


def train(folder):
    lock = folder / "lock.json"
    state = json.loads(lock.read_text("utf-8"))
    require(state == manifest() and set(folder.iterdir()) == {lock})
    data = dataset("train")
    require(fingerprints(data) == state["train"])
    report = dict(format=FORMAT, seeds=list(SEEDS), lock=digest(lock), weights={}, losses={})
    for seed in SEEDS:
        params, losses = fit(data, seed)
        path = folder / f"{seed}.pt"
        with path.open("xb") as output:
            torch.save(dict(format=FORMAT, seed=seed, nets=params, lock=report["lock"]), output)
        report["weights"][path.name] = digest(path)
        report["losses"][seed] = losses
        print(seed, losses, flush=True)
    require(state == manifest() and digest(lock) == report["lock"])
    save(folder / "trained.json", report)
    dev = development(folder)
    save(folder / "dev.json", dev)
    print({name:{c:v["rows"][-1] for c,v in r.items()} for name,r in dev.items()})


def m5(source, lock, output):
    """Read only the original local M5 evidence. Do not require it for new model training."""
    from . import eval_robust as old

    require(digest(lock) == "cbf7d372db266ff08d4c992049e0a2b0cd3f96fb6ae43a207038557857b0b868")
    require(digest(source / "run.json") == "89cd81811aae0fd07f4520abf20119bba45ab08415df6648e1ca0d88b45c9982")
    run = old.read_json(source / "run.json")
    expected = old.read_json(lock)
    now = old.manifest()
    # Replay on one thread while checking the stored original run used two.
    require(expected["threads"] == 2 and now["threads"] == 1)
    require(dict(now, threads=2) == run["manifest"] == expected)
    require(tuple(run["fields"]) == old.JUDGE and run["none"] == old.NONE)
    require((run["split"], run["first"], run["n"]) == ("regular", 110000, 48))
    require((run["control"], run["scalar"], run["read"], run["rule"]) == (165888, 432, 20736, 6144))
    hashed = 0
    for table, value in {**run["hashes"], **run["tables"]}.items():
        require(digest(source / table) == value)
        hashed += 1
        if table not in run["hashes"]:
            continue
        result = old.read_json(source / table)
        if table.endswith("/rule.json"):
            result = {"rule": result}
        else:
            require(set(result) == set(old.PATHS))
        for tag, row in result.items():
            require(digest((source / table).parent / (tag+".npz")) == row["digest"])
            hashed += 1
    raw = old.raw_inputs(run["split"], run["first"], run["n"])
    records, total, early = [], 0, 0
    for bundle in old.SEEDS:
        folder = source / "both" / str(bundle[0])
        meta = old.read_json(folder / "result.json")["full_aug"]["summary"]
        factory = old.load_controller(old.paths(bundle)[-1])
        with np.load(folder / "full_aug.npz", allow_pickle=False) as data:
            logits, actions, proposals, ledger = (data[n] for n in ("logits", "actions", "proposals", "ledger"))
            require(data["correct"].all() and np.array_equal(logits.argmax(-1), np.array([p.sides for p in raw])))
        require(actions.shape == proposals.shape == (1536, HORIZON) and meta["n"] == len(actions))
        rows = []
        for start in range(0, len(actions), old.BATCH):
            ids = range(start, start + old.BATCH)
            cells = [old.entry(i) for i in ids]
            index = [4*i+h for i, _, h, _ in cells]
            envs = [Episode(raw[j], q, swap) for j, (_, swap, _, q) in zip(index, cells)]
            req = np.array([e.request for e in envs])
            seeds = np.array([e.p.seed for e in envs])
            main = factory.batch_from_logits(logits[index], req)
            # Shadow the identical issued action history with the pre-camera frames.
            shadow = factory.batch_from_logits(logits[index], req)
            last = np.zeros(len(ids), np.int64)
            for tick in range(HORIZON):
                clean = np.stack([e.rgb() for e in envs])
                seen = old.camera(clean, seeds, "both")
                stamp = np.full(len(ids), tick * TICK_MS)
                sent = main(seen, stamp, last)
                plain = shadow(clean, stamp, last)
                require(np.array_equal(sent, actions[ids, tick]))
                require(np.array_equal(main.last_proposal, proposals[ids, tick]))
                for j in np.flatnonzero(sent == UP):
                    env = envs[j]
                    allowed = env.labels()[1]
                    for image in (clean, seen):
                        require(bool(image[j, 0, 4, 40] < 90 and image[j, 1, 4, 40] > 200) == allowed)
                    rows.append((int(env.swap), int(allowed), float(main.last_sensors[j, 1]),
                                 float(shadow.last_sensors[j, 1]), int(plain[j] == UP)))
                for env, cmd in zip(envs, sent):
                    env.advance(cmd)
                last = sent
            settled = np.array([old.result_tuple(e.finish()) for e in envs])
            require(np.array_equal(settled, ledger[ids]))
        rows = np.array(rows)
        count = int((rows[:, 1] == 0).sum())
        require(count == meta["early"] == int(ledger[:, old.JUDGE.index("early")].sum()))
        total += len(actions)
        early += count
        for swap in (0, 1):
            for granted in (0, 1):
                block = rows[(rows[:, 0] == swap) & (rows[:, 1] == granted)]
                def stats(x):
                    if not len(x):
                        return {}
                    return dict(nonnegative=int((x >= 0).sum()), negative=int((x < 0).sum()),
                                low=float(x.min()), median=float(np.median(x)), high=float(x.max()))
                records.append(dict(vision=bundle[0], motor=bundle[-1], swap=swap, permit=granted,
                                    up=len(block), seen=stats(block[:, 2]), clean_shadow=stats(block[:, 3]),
                                    shadow_up=int(block[:, 4].sum())))
    require(total == 4608 and early == 192 and sum(r["up"] for r in records if not r["permit"] and not r["swap"]) == 192)
    result = dict(lock=digest(lock), run=digest(source / "run.json"), n=total, early=early,
                  sent_negative=sum(r["seen"].get("negative", 0) for r in records if not r["permit"]),
                  shadow_negative=sum(r["clean_shadow"].get("negative", 0) for r in records if not r["permit"]),
                  checked_source=len(expected["files"]), checked_result=hashed, groups=records)
    save(output, result)
    print({k:v for k,v in result.items() if k != "groups"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("m5", "lock", "train", "check"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--m5-source", type=Path)
    parser.add_argument("--m5-lock", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.stage == "m5":
        if not args.m5_source or not args.m5_lock:
            parser.error("Supply the original M5 run directory and lock")
        m5(args.m5_source, args.m5_lock, args.out)
    elif args.stage == "lock":
        args.out.mkdir(parents=True, exist_ok=False)
        file = args.out/"lock.json"
        save(file, manifest())
        print("Training lock", digest(file))
    elif args.stage == "train":
        train(args.out)
    else:
        require(manifest() == json.loads((args.out/"lock.json").read_text("utf-8")))
        require(development(args.out) == json.loads((args.out/"dev.json").read_text("utf-8")))
        print("Permit weights and development checks reproduced")


if __name__ == "__main__":
    main()
