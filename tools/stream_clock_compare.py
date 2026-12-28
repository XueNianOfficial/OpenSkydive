"""Cross-check balanced V2 raw CPU/GPU schedules, cache strata and execution traces."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from openskydive.stream_clock.arena import MOVE, WAIT
from openskydive.stream_clock.evaluate import rollout, summarize
from tools.stream_clock_bench import PHASES, describe, orders, plans
from tools.stream_clock_report import aggregate, checked_registration, check, read, save, sha


def replay(plan, raw, device, expected_positions, expected_blocks):
    """Validate the logged input/action path without trusting the score sidecar."""
    episode, tick = raw["episode"], raw["tick"]
    action, target = raw["action"], raw["target"]
    text, prev, dt = raw["text"], raw["prev_action"], raw["dt_ms"]
    cache, group, ns = raw["cache"], raw["group"], raw["timings_ns"]
    check(tuple(raw["phases"]) == PHASES and np.all(ns >= 0), "bad timing labels")
    check(np.all(ns[:, :6].sum(1) == ns[:, -1]) and
          np.all(ns[:, 1:5].sum(1) == ns[:, -2]), "timing accounting")
    check(np.all(ns[:, -3] == (ns[:, 2] + ns[:, 4] if device != "cpu" else 0)),
          "transfer accounting")
    check(np.array_equal(action, raw["out_action"].argmax(1)) and
          np.array_equal(target, raw["out_target"].argmax(1)), "logit mismatch")
    check(np.array_equal(episode[tick == 0], expected_blocks.ravel()), "episode order")
    for field, expected in (("block", np.arange(len(expected_positions))),
                            ("position", expected_positions)):
        check(np.array_equal(raw[field][tick == 0],
                             np.repeat(expected, expected_blocks.shape[1])), field)
    seen = set()
    for msg, state in zip(text, cache, strict=True):
        check(state == ("blank" if not msg else ("cached" if msg in seen else "new")), "cache")
        seen.add(msg)
    rgb = raw["rgb"]
    slots = np.full((len(plan), plan.horizon), -1, dtype=np.int64)
    slots[episode, tick] = np.arange(len(episode))
    check((slots >= 0).sum() == len(episode), "duplicate ticks")

    def recorded(pixels, msg, delta, previous, state):
        t = state or 0
        index = slots[:, t]
        visible = index >= 0
        idx = index[visible]
        check(np.array_equal(rgb[idx], pixels[visible]) and
              np.array_equal(prev[idx], previous[visible]) and
              np.array_equal(dt[idx], delta[visible]) and
              np.array_equal(text[idx], np.asarray(msg)[visible]), "observation mismatch")
        return np.where(visible, action[index], WAIT), target[index], t+1

    hist = rollout(plan, recorded)
    check(np.array_equal(hist["action"] >= 0, slots >= 0), "missing live frames")
    outcomes = summarize(plan, hist)
    check(outcomes["success"] == int(raw["episode_success"].sum()), "success counter")
    check(np.array_equal(hist["outcome"], raw["episode_outcome"]), "outcome mismatch")
    pairs = np.stack((episode, tick, action, np.where(action == MOVE, target, -1)), axis=1)
    return outcomes, pairs, (cache, group, ns)


def audit(directory, report, spec, device):
    result = read(directory / "measured.json")
    settings = read(directory / "settings.json")
    check(settings == result["settings"] and settings["device"] == device and
          settings["config"] == spec["timing"], "settings")
    plan, _, blocks = plans(spec)
    check(settings["blocks"] == blocks.tolist(), "block partition")
    expected = {r["key"]: r for r in report["runs"]}
    pairs, groups = {}, defaultdict(list)
    for row in result["runs"]:
        key = row["key"]
        rec = expected[key]
        v, seed = rec["variant"], rec["seed"]
        path = directory / (key + ".npz")
        check(row["variant"] == v and row["seed"] == seed and key not in pairs
              and row["model_sha256"] == rec["sha256"] and row["trace"] == path.name
              and row["trace_sha256"] == sha(path) and read(path.with_suffix(".json")) == row, key)
        order = orders(spec["seeds"].index(seed))
        check(order == settings["orders"][str(seed)], "incorrect model order")
        positions = [o.index(v) for o in order]
        with np.load(path, allow_pickle=False) as raw:
            scores, pairs[key], arrays = replay(plan, raw, device, positions, blocks)
        check(scores == row["scores"] and describe(*arrays) == row["timing_ms"], key + " stats")
        groups[v].append(arrays)
    check(set(pairs) == set(expected), "missing models")
    pooled = {v: describe(*(np.concatenate(seq) for seq in zip(*items, strict=True)))
              for v, items in groups.items()}
    check(pooled == result["pooled"], "pooled timing discrepancy")
    return dict(device=device, frames=sum(map(len, pairs.values())), episodes=len(plan)*len(pairs),
                pooled=pooled, sha256=sha(directory/"measured.json")), pairs


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "cpu", "gpu", "out"):
        ap.add_argument("--" + name, type=Path, required=True)
    args = ap.parse_args()
    spec, _ = checked_registration(args.root)
    report = aggregate(args.root)
    cpu, a = audit(args.cpu, report, spec, "cpu")
    gpu, b = audit(args.gpu, report, spec, "cuda:0")
    diff = [k for k in a if not np.array_equal(a[k], b[k])]
    save(args.out, dict(cpu=cpu, gpu=gpu, runs_with_different_executed_actions=diff))
    for data in (cpu, gpu):
        print(data["device"], data["frames"], data["episodes"])
        for v in spec["variants"]:
            print(v, data["pooled"][v]["all"]["loop"])
    print("Different executed paths", diff)
    print(sha(args.out))


if __name__ == "__main__":
    main()
