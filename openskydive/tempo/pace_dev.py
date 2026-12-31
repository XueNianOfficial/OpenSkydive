"""Independent live motor check of pace prefixes on the public development deck.

No text or semantic router is run here. Each delayed request is adopted with its
correct four-way physical intent, to isolate the post-adoption motor error.
"""

from __future__ import annotations

import argparse
import json
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from ..revision_memory.scenario import Episode, FIRST, HORIZON, LEFT, RIGHT, TICK_MS, WAIT
from .pace import FITTED, POLICIES, WINDOW, Pace, load_pace
from .pace_rollout import INTENTS, INTENT_MASS, load_frozen, read_scene, revision_labels
from .pace_train import OUT, SEEDS
from .scene import BRANCHES, DELAYS, RATES, RECEIPTS, SIZES

NB = len(BRANCHES)
NH = len(RATES)
TASKS = tuple((r, d, g) for r in RECEIPTS for d in DELAYS for g in INTENTS)


def methods(root, seeds):
    primary = load_pace(root/f"{seeds[0]}.npz")
    arms = {policy: (policy, primary) for policy in POLICIES}
    for seed in seeds[1:]:
        weights = load_pace(root/f"{seed}.npz")
        if weights["seed"] != seed or not np.array_equal(primary["table"], weights["table"]):
            raise ValueError("Inconsistent seed or shared table")
        arms.update({f"{name}_{seed}": (name, weights) for name in FITTED})
    return arms


def ordinary(scenes, logits, history, factory, arms):
    """One live gate per policy. All streams have their own recurrent state."""
    length = NB*NH
    batches = len(arms)*NH
    gates = [Pace(policy, np.repeat(history, NB, axis=0), n=length, bundle=weights)
             for policy, weights in arms.values()]
    episodes = [Episode(scenes[b//2], FIRST, swap)
                for _ in range(batches) for b, (_, _, swap) in enumerate(BRANCHES)]
    n = len(episodes)
    motor = factory.batch_from_logits(np.tile(np.repeat(logits, 2, axis=0), (batches, 1, 1)),
                                     np.full(n, FIRST))
    prev = np.full(n, WAIT)
    veto = np.zeros((n, WINDOW), bool)
    for t in range(HORIZON):
        guarded = motor(np.stack([e.rgb() for e in episodes]), np.full(n, t*TICK_MS), prev)
        sent = np.empty_like(guarded)
        for k, gate in enumerate(gates):
            index = slice(k*length, (k+1)*length)
            view = SimpleNamespace(logits=motor.logits[index], last_sensors=motor.last_sensors[index],
                                   issued=SimpleNamespace(offset=motor.issued.offset[index]))
            sent[index] = gate.step(t, view, guarded[index], False)
            if t < WINDOW:
                veto[index, t] = gate.feedback.veto
        for e, a in zip(episodes, sent, strict=True):
            e.advance(a)
        prev = sent
    outcomes = [e.finish() for e in episodes]
    sent = np.stack([e.actions for e in episodes]).astype(np.int8).reshape(batches, NB, HORIZON)
    success = np.array([r.success for r in outcomes]).reshape(batches, NB)
    elapsed = np.array([r.effect_tick if r.success else HORIZON for r in outcomes]).reshape(batches, NB)
    for b in range(0, NB, 2):
        t = scenes[b//2].swap_tick
        if not np.array_equal(sent[:, b, :t], sent[:, b+1, :t]):
            raise AssertionError("Future swap affected an earlier action")
    return sent, success, elapsed, veto.reshape(batches, NB, WINDOW)


def replay_chunk(scenes, logits, factory, keys):
    """Replay each distinct signed prefix from tick zero, then adopt the new request."""
    n = len(keys)
    branch, prefix, receipt, delay, goal = zip(*keys, strict=True)
    receipt, goal = np.array(receipt), np.array(goal)
    ready = receipt + np.array(delay)
    expected = np.full((n, HORIZON), WAIT)
    for j, seq in enumerate(prefix):
        expected[j, :len(seq)] = seq
    episodes = [Episode(scenes[b//2], FIRST, BRANCHES[b][2]) for b in branch]
    motor = factory.batch_from_logits(logits[np.array(branch)//2], np.full(n, FIRST))
    prev = np.full(n, WAIT)
    for t in range(HORIZON):
        for j in np.flatnonzero(t == receipt):
            episodes[j].revise(int(goal[j]))
        if (t == ready).any():
            motor.revise(np.where(t >= ready, goal, FIRST))
        guarded = motor(np.stack([e.rgb() for e in episodes]), np.full(n, t*TICK_MS), prev)
        before = t < receipt
        changed = before & (guarded != expected[:, t])
        legal = (t < WINDOW) & ((guarded == LEFT) | (guarded == RIGHT)) & (expected[:, t] == WAIT)
        if (changed & ~legal).any():
            raise AssertionError("The stored prefix cannot be replayed by legal vetoes")
        sent = np.where(before, expected[:, t], np.where(t < ready, WAIT, guarded))
        for e, a in zip(episodes, sent, strict=True):
            e.advance(a)
        prev = sent
    result = [e.finish() for e in episodes]
    return np.array([(r.success, r.committed_before_revision, r.terminal_before_revision,
                      r.old_ups, r.old_effects, r.wrong) for r in result], np.int16)


def check_scene(i, split, memory, factory, arms):
    scenes, logits, history = read_scene(i, split, memory, factory)
    sent, success, elapsed, veto = ordinary(scenes, logits, history, factory, arms)
    teacher = np.stack([revision_labels(scenes[b//2], swap, sent[:, b], success[:, b])
                        for b, (_, _, swap) in enumerate(BRANCHES)], axis=1)
    unique = {}
    rows = []
    for group in sent:
        for b, full in enumerate(group):
            for r, d, g in TASKS:
                key = (b, tuple(full[:r]), r, d, g)
                rows.append(unique.setdefault(key, len(unique)))
    keys = list(unique)
    batch = 192
    actual = np.concatenate([replay_chunk(scenes, logits, factory, keys[j:j+batch])
                             for j in range(0, len(keys), batch)])
    actual = actual[rows].reshape(*teacher.shape, -1)
    result = dict(normal=success, ticks=elapsed, veto=veto, teacher=teacher, actual=actual[..., 0].astype(bool),
                  committed=actual[..., 1].astype(bool), terminal=actual[..., 2].astype(bool),
                  old_ups=actual[..., 3], old_effects=actual[..., 4], wrong=actual[..., 5])
    return {k: v.reshape(len(arms), NH, NB, *v.shape[2:]) for k, v in result.items()}, len(keys)


def count(outcomes):
    return {"pass": int(outcomes.sum()), "n": int(outcomes.size)}


def comparison(left, right):
    return {"recovered": int((left & ~right).sum()), "new_failures": int((right & ~left).sum())}


def summarize(records, arms):
    data = {k: np.stack([r[k] for r in records], axis=1) for k in records[0]}
    profiles = dict(aligned=np.array(RATES), independent=np.full(NH, .5), reverse=np.array(RATES[::-1]))
    references = ["p0", "p3", "p4", "rule", "table"]
    summary = {}
    for index, name in enumerate(arms):
        x = {k: v[index] for k, v in data.items()}
        success, ticks, acts, teacher = x["normal"], x["ticks"], x["actual"], x["teacher"]
        ordinary_ms = ticks[success] * TICK_MS
        report = {
            "normal": count(success), "revision": count(acts), "teacher": count(teacher),
            "teacher_optimistic": int((teacher & ~acts).sum()),
            "teacher_pessimistic": int((acts & ~teacher).sum()),
            "receipt": {r: count(acts[..., j, :, :]) for j, r in enumerate(RECEIPTS)},
            "intent": {g: count(acts[..., g]) for g in INTENTS},
            "veto_by_tick": x["veto"].sum((0, 1, 2)).tolist(),
            "mean_ms": float(ordinary_ms.mean()) if len(ordinary_ms) else None,
            "p95_ms": float(np.percentile(ordinary_ms, 95)) if len(ordinary_ms) else None,
            "already_signed": count(acts[x["committed"]]),
            "already_landed": count(acts[x["terminal"]]),
            "old_ups": int(x["old_ups"].sum()), "old_effects": int(x["old_effects"].sum()),
            "wrong": int(x["wrong"].sum()),
            "versus": {ref: dict(normal=comparison(success, data["normal"][list(arms).index(ref)]),
                                 revised=comparison(acts, data["actual"][list(arms).index(ref)]))
                       for ref in references},
            "profiles": {},
        }
        for key, rates in profiles.items():
            swap = np.array([s for _, _, s in BRANCHES])
            weights = 2*np.where(swap, rates[:, None], 1-rates[:, None])
            s = (success * weights).mean()
            d = (ticks * weights).mean()
            r = ((acts @ INTENT_MASS).mean((-1, -2)) * weights).mean()
            report["profiles"][key] = dict(S=s, D=d, R=r, U=.5*(s-d/HORIZON+r))
        summary[name] = report
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Check one extra training scene")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    out = OUT/"smoke" if args.smoke else OUT
    split, indices = ("train", [2]) if args.smoke else ("dev", range(SIZES["dev"]))
    arms = methods(out, SEEDS[:1] if args.smoke else SEEDS)
    memory, factory = load_frozen()
    records, total = [], 0
    start = perf_counter()
    for i in indices:
        row, n = check_scene(i, split, memory, factory, arms)
        records.append(row)
        total += n
        print(f"{split} {i}: {n} distinct replays, {perf_counter()-start:.2f}s", flush=True)
    report = dict(split=split, scenes=list(indices), seconds=perf_counter()-start, unique_replays=total,
                  arms=summarize(records, arms))
    (out/"development.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf8")
    for name, result in report["arms"].items():
        print(name, result["revision"], result["profiles"]["aligned"], flush=True)


if __name__ == "__main__":
    main()
