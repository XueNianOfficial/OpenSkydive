"""M4 pilot on twelve fresh synthetic train families. No training or held-out input."""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import torch

from .control import load_controller
from .memory_episode import LENGTH, make_episode
from .memory_shared import SharedWriter, load_shared
from .scenario import HORIZON, TICK_MS, Episode, WAIT
from .train_memory import OUT, ROOT, dump, sha

PILOT = OUT/"action_pilot"
SEEDS = tuple(range(81000, 81012))
PAIR = np.stack(np.triu_indices(LENGTH, 1), axis=1)
PLANS = tuple([(q, -1, -1) for q in range(4)] + [
    (initial, 1-initial, tick) for initial in (0, 1) for tick in (2, 6, 8)])
CONDITIONS = tuple((*plan, swap) for plan in PLANS for swap in (False, True))
POLICIES = ("raw", "stretch", "stretch_clear")
MEMORY = OUT/"mixed"/"49201.pt"
CONTROL = ROOT/"artifacts"/"control"/"locked_731229"/"full.pt"
LUT = np.zeros((LENGTH, LENGTH), dtype=np.int64)
LUT[PAIR[:, 0], PAIR[:, 1]] = np.arange(len(PAIR))
DESIGN = np.concatenate([np.eye(LENGTH)[PAIR[:, 0]], np.eye(LENGTH)[PAIR[:, 1]]], axis=1)


def attenuate(p, seed):
    rng = np.random.default_rng(np.random.SeedSequence([68224, int(seed)]))
    factors = rng.choice([1., .25, .05], size=len(p.frames), p=[.5, .25, .25]).astype(np.float32)
    changed = 128 + (p.frames.astype(np.float32)-128)*factors[:, None, None, None]
    return replace(p, frames=changed.round().astype(np.uint8))


class Stretched(SharedWriter):
    """Compare temporary min-max normalizations while retaining unaltered RGB tensors."""
    def __init__(self, net, batch, prefer):
        super().__init__("learned", net, batch, "cpu")
        self.prefer = prefer

    def _rank(self, image, ticks):
        bottom = image.amin(dim=(2, 3, 4), keepdim=True)
        width = image.amax(dim=(2, 3, 4), keepdim=True)-bottom
        full = (image-bottom).float()*255/width.clamp_min(1)
        rank = super()._rank(full.round().to(torch.uint8), ticks)
        if self.prefer:
            span = width.flatten(2).squeeze(-1).float()/255
            rank = rank+.2*(span[:, [0, 0, 1]]+span[:, [1, 2, 2]])
        return rank


def select_three(memory, samples):
    pixels = np.stack([p.frames for p in samples])
    clocks = np.stack([p.elapsed_ms for p in samples])
    results = [memory.batch_select(pixels, clocks, "learned")]
    for prefer in (False, True):
        writer = Stretched(memory.nets["direct"], len(samples), prefer)
        for t in range(pixels.shape[1]):
            writer.push(pixels[:, t], clocks[:, t])
        cache, _, index = writer.snapshot()
        assert np.array_equal(cache, pixels[np.arange(len(samples))[:, None], index])
        assert writer.state_bytes() == 23088*len(samples)
        results.append(index)
    return np.stack(results)


def physical_table(samples, factory):
    """Run every (history, condition, predicted-direction pair) through the actual FIFO."""
    if len(samples) != 4 or any(p.history != i for i, p in enumerate(samples)):
        raise ValueError("Expected the full four-history family")
    jobs = [(p, case, q) for p in samples for case in CONDITIONS for q in range(4)]
    worlds = [Episode(p, case[0], case[3]) for p, case, _ in jobs]
    logits = np.eye(2, dtype=np.float32)[[divmod(q, 2) for _, _, q in jobs]]
    requests = np.array([c[0] for _, c, _ in jobs])
    actor = factory.batch_from_logits(logits, requests)
    previous = np.full(len(jobs), WAIT, np.int64)
    for t in range(HORIZON):
        if t in (2, 6, 8):
            for i, (_, case, _) in enumerate(jobs):
                if t == case[2]:
                    requests[i] = case[1]
                    worlds[i].revise(case[1])
            actor.revise(requests)
        frames = np.stack([w.rgb() for w in worlds])
        actions = actor(frames, np.full(len(jobs), t*TICK_MS, np.int64), previous)
        for w, action in zip(worlds, actions):
            w.advance(int(action))
        previous = actions
    results = [w.finish() for w in worlds]
    shape = (4, len(CONDITIONS), 4)
    fields = ("success", "wrong", "late", "committed_before_revision", "stop_ups")
    evidence = {key: np.array([getattr(row, key) for row in results], np.int16).reshape(shape)
                for key in fields}
    actions = np.array([w.actions for w in worlds], np.int8).reshape(*shape, HORIZON)
    assert np.all(actions == actions[0:1])
    return evidence, actions


def table_readout(samples, reader, rng, exhaustive):
    # In this reader, two images are each read independently. Longer calls switch methods.
    frames = np.stack([p.frames for p in samples])
    times = np.stack([p.times_ms for p in samples])
    forks = np.stack([p.current for p in samples])
    assert len(samples) == 4 and frames.shape[1] == LENGTH and LENGTH % 2 == 0
    packed = frames.reshape(-1, 2, *frames.shape[2:])
    logits = reader.batch_read(packed, times.reshape(-1, 2), np.repeat(forks, LENGTH//2, axis=0))
    answer = logits.argmax(axis=-1).reshape(4, LENGTH)
    if exhaustive:
        check = np.tile(PAIR[None], (4, 1, 1))
    else:
        check = np.stack([PAIR[rng.choice(len(PAIR), size=8, replace=False)] for _ in range(4)])
    h = np.arange(4)[:, None, None]
    for row in range(4):
        direct = reader.batch_read(frames[row, check[row]], times[row, check[row]],
                                   np.repeat(forks[row:row+1], len(check[row]), axis=0))
        if not np.array_equal(direct.argmax(axis=-1), answer[h, check][row]):
            raise AssertionError("Per-frame lookup disagrees with the original two-image reader")
    return answer, int(np.prod(check.shape[:2]))


def direct_audit(samples, actor_factory, answers, actual, actions, rng):
    audit = []
    for row, p in enumerate(samples):
        pair_id = int(rng.integers(len(PAIR)))
        case_id = int(rng.integers(len(CONDITIONS)))
        i, j = PAIR[pair_id]
        first, revised, at, swap = CONDITIONS[case_id]
        env = Episode(p, first, swap)
        actor = actor_factory(p.frames[[i, j]], p.times_ms[[i, j]], first)
        previous = WAIT
        for t in range(HORIZON):
            if t == at:
                actor.revise(revised)
                env.revise(revised)
            previous = actor(env.rgb(), t*TICK_MS, previous)
            env.advance(previous)
        result = env.finish()
        z = int(2*answers[row, i]+answers[row, j])
        if not np.array_equal(env.actions, actions[row, case_id, z]):
            raise AssertionError("Physical lookup changed the action stream")
        for key, table in actual.items():
            if getattr(result, key) != table[row, case_id, z]:
                raise AssertionError("Terminal adjudication changed")
        audit.append([row, pair_id, case_id, z])
    return audit


def values(answers, success):
    """[4,20,4] to [4,20,276] without averaging over histories until indices align."""
    index = 2*answers[:, PAIR[:, 0]]+answers[:, PAIR[:, 1]]
    raw = success[np.arange(4)[:, None, None], np.arange(len(CONDITIONS))[None, :, None],
                  index[:, None, :]]
    return raw, raw.mean(axis=(0, 1))


def additive_residual(v):
    coefficients = np.linalg.lstsq(DESIGN, v, rcond=None)[0]
    prediction = DESIGN@coefficients
    err = np.abs(prediction-v)
    best = np.isclose(v, v.max(), atol=1e-10, rtol=0)
    projected = np.isclose(prediction, prediction.max(), atol=1e-10, rtol=0)
    return {"max_abs": float(err.max()), "rmse": float(np.sqrt((err**2).mean())),
            "optimal": int(best.sum()), "projected_optimal": int(projected.sum()),
            "common": int((best & projected).sum()),
            "equal_best_set": bool(np.array_equal(best, projected))}


def coverage(p):
    membership = np.zeros((LENGTH, 2), bool)
    for k, group in enumerate(p.evidence):
        membership[list(group), k] = True
    return membership[PAIR].any(axis=1).sum(axis=1)


def interaction(success):
    return success[..., 0]+success[..., 3]-success[..., 1]-success[..., 2]

def evaluate_version(samples, evidence, actions, memory, factory, rng, exhaustive):
    answer, checks = table_readout(samples, memory, rng, exhaustive)
    audit = direct_audit(samples, factory, answer, evidence, actions, rng)
    response, v = values(answer, evidence["success"])
    cover = coverage(samples[0])
    complete = v[cover == 2]
    assert len(complete) > 0 and np.isfinite(v).all()
    keep = select_three(memory, samples)
    oracle_idx = np.flatnonzero(v == v.max())[0]
    oracle = np.repeat(PAIR[oracle_idx][None], 4, axis=0)
    slots = np.concatenate((keep, oracle[None]), axis=0)
    summary = {}
    for label, indices in zip((*POLICIES, "same_index_oracle"), slots):
        idx = LUT[indices[:, 0], indices[:, 1]]
        h = np.arange(4)
        chosen = response[h, :, idx]
        selected_direction = (answer[h, indices[:, 0]]*2 + answer[h, indices[:, 1]])
        wrong = evidence["wrong"][h, :, selected_direction]
        assert np.array_equal(chosen, evidence["success"][h, :, selected_direction])
        summary[label] = {"success": int(chosen.sum()), "by_plan": chosen.reshape(4, -1, 2).sum((0, 2)).tolist(),
                          "wrong": int(wrong.sum()), "coverage": int((cover[idx] == 2).sum()),
                          "same_index_mean": float(v[idx].mean())}
    record = {"read_check": checks, "replays": len(audit), "full_min": float(complete.min()),
              "full_max": float(complete.max()), "max": float(v.max()), "min": float(v.min()),
              "full_n": len(complete), "fit": additive_residual(v),
              "fit_by_plan": [additive_residual(r.mean((0, 1))) for r in
                              response.reshape(4, -1, 2, len(v)).transpose(1, 0, 2, 3)],
              "policy": summary}
    arrays = {"answer": answer, "audit": np.array(audit), "matrix": v, "slots": slots,
              "coverage": cover}
    return record, arrays


def run_family(seed, memory, factory):
    samples = [make_episode(seed, i, "train") for i in range(4)]
    assert all(p.split == "train" and p.prepared for p in samples)
    assert all(p.evidence == samples[0].evidence and np.array_equal(p.current, samples[0].current)
               for p in samples)
    evidence, actions = physical_table(samples, factory)
    delta = interaction(evidence["success"])
    assert np.all(delta[:, :8] == 0)
    arrays = dict(actions=actions, **evidence)
    report = {"seed": seed, "delta_by_plan": (delta != 0).reshape(4, -1, 2).sum((0, 2)).tolist()}
    rng = np.random.default_rng(np.random.SeedSequence([672423, seed]))
    for version, items in (("clear", samples), ("faded", [attenuate(p, seed) for p in samples])):
        record, fields = evaluate_version(items, evidence, actions, memory, factory, rng, seed == SEEDS[0])
        arrays.update({version+"_"+key: item for key, item in fields.items()})
        report[version] = record
    return report, arrays


def aggregate(rows):
    out = {"samples": len(rows), "physical": len(rows)*4*len(CONDITIONS)*4,
           "plans": PLANS, "interaction_by_plan": np.sum([r["delta_by_plan"] for r in rows], axis=0).tolist()}
    for version in ("clear", "faded"):
        records = [r[version] for r in rows]
        output = {
            "read_check": sum(r["read_check"] for r in records),
            "replays": sum(r["replays"] for r in records),
            "variable_full": sum(r["full_max"] > r["full_min"] for r in records),
            "variable_possible": sum(r["full_n"] > 1 for r in records),
            "mean_full_range": float(np.mean([r["full_max"]-r["full_min"] for r in records])),
            "worst_fit": max(r["fit"]["max_abs"] for r in records),
            "nonadditive_scenes": sum(r["fit"]["max_abs"] > 1e-10 for r in records),
            "equal_best_set": sum(r["fit"]["equal_best_set"] for r in records),
            "nonadditive_by_plan": np.sum([[v["max_abs"] > 1e-10 for v in r["fit_by_plan"]]
                                           for r in records], axis=0).tolist(),
            "policy": {}}
        for name in (*POLICIES, "same_index_oracle"):
            policies = [r["policy"][name] for r in records]
            output["policy"][name] = {
                "success": sum(p["success"] for p in policies), "total": len(rows)*4*len(CONDITIONS),
                "coverage": sum(p["coverage"] for p in policies), "histories": len(rows)*4,
                "wrong": sum(p["wrong"] for p in policies),
                "by_plan": np.sum([p["by_plan"] for p in policies], axis=0).tolist()}
        out[version] = output
    return out


def main():
    import argparse
    import time
    parser = argparse.ArgumentParser()
    parser.add_argument("--until", type=int, choices=range(1, 13), default=12)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    assert __debug__
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    start = time.monotonic()
    sources = ["research/REVISION_MEMORY_TRAIN_ACTION_PILOT.md"]+[
        "openskydive/revision_memory/"+name+".py" for name in
        ("memory_action_pilot", "memory_episode", "scenario", "benchmark", "memory_shared", "memory", "control")]
    lock = dict(seeds=list(SEEDS), memory=sha(MEMORY), controller=sha(CONTROL),
                source={s: sha(ROOT/s) for s in sources}, torch=str(torch.__version__))
    PILOT.mkdir(parents=True, exist_ok=True)
    if args.resume:
        assert json.loads((PILOT/"lock.json").read_bytes()) == lock
    else:
        dump(PILOT/"lock.json", lock)
    memory = load_shared(MEMORY)
    factory = load_controller(CONTROL, memory=memory)
    rows = []
    for seed in SEEDS[:args.until]:
        path = PILOT/f"{seed}.json"
        archive = PILOT/f"{seed}.npz"
        if args.resume and path.exists():
            row = json.loads(path.read_bytes())
            assert row["archive"] == sha(archive)
        else:
            row, arrays = run_family(seed, memory, factory)
            with archive.open("xb") as handle:
                np.savez_compressed(handle, **arrays)
            row["archive"] = sha(archive)
            dump(path, row)
        rows.append(row)
        print("mechanism check", seed, "seconds", round(time.monotonic()-start, 2), flush=True)
    if len(rows) == len(SEEDS):
        assert all(sha(ROOT/f) == h for f, h in lock["source"].items())
        result = aggregate(rows)
        result["manifest"] = {f"{k}.json": sha(PILOT/f"{k}.json") for k in SEEDS}
        result["lock"] = sha(PILOT/"lock.json")
        dump(PILOT/"pilot.json", result)
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
