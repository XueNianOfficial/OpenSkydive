"""Confirm older evidence twice using expected age at simulated dispatch."""

import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from . import activation as act
from . import (
    deadlines,
    delivery,
    delivery_model,
    evidence,
    renew,
    renew_latency,
    resume_cases,
)
from .deadline_score import score

MODES = ("direct", "age", "double", "drop")
CUTS = (0, 8000)
BASE = renew_latency.BASE.with_name("renew_latency.json.gz")
PARENT = "53a9a8abf078e524c239f064604526e7fc51352d2ff86a3252198cb3def2946e"


def worlds():
    events, y = resume_cases._generate("occluded", 85364)
    yield "rapid", events, y
    for seed, name in ((958264, "persistent"), (958265, "variable")):
        raw = delivery_model.render(seed, events, name)
        yield name, raw, np.stack([resume_cases._targets(r) for r in raw])


def candidates(data, times, sources, actions, mode):
    """Take at most one proposal. A command clears pending confirmation."""
    if mode not in MODES:
        raise ValueError("unknown mode")
    items = []
    for i, clock in enumerate(times.tolist()):
        start = None
        prior = 0
        latest = -1
        for j, now in enumerate(clock):
            if now < 0:
                break
            obs = data[i, j]
            if obs[8:].any():
                start = now if obs[11] else None
                prior, latest = 0, -1
            if start is None:
                continue
            source = int(sources[i, j])
            if source < start or source <= latest:
                continue
            latest = source
            a = int(actions[i, j])
            if not a or not obs[a - 1]:
                prior = 0
                continue
            fresh = now + act.LAG - source <= renew.BUDGET
            if (
                mode == "direct"
                or (mode in ("age", "drop") and fresh)
                or (mode in ("age", "double") and prior == a)
            ):
                items.append([i, start, now, source, a])
                start = None
            prior = a
    return items


def gate(direct, age):
    return (
        age["within_30ms"] >= direct["within_30ms"]
        and age["false_actions"] + age["wrong_target"]
        < direct["false_actions"] + direct["wrong_target"]
        and age["correct"] * 100 >= direct["correct"] * 99
    )


def counts(rows, cut):
    total = {mode: Counter() for mode in MODES}
    for key, row in rows.items():
        if key.rsplit("/", 1)[-1] != str(cut):
            continue
        for mode, out in total.items():
            out.update({k: v for k, v in row[mode]["score"].items() if type(v) is int})
    return total


def run(saved=None, refit=False):
    if sha256(BASE.read_bytes()).hexdigest() != PARENT:
        raise ValueError("wrong latency reference")
    torch.set_num_threads(1)
    parent = act.load(BASE)
    report = {"schema": 1, "parent": PARENT, "runs": []}
    for i, ((seed, visual, _, schedules), previous) in enumerate(
        zip(deadlines.experiments(), parent["runs"], strict=True)
    ):
        if previous["seed"] != seed:
            raise ValueError("wrong seed")
        net = evidence.policy.fit(seed, True) if saved is None or refit else None
        record = {"seed": seed}
        for label, inputs in (("old", delivery.worlds()), ("new", worlds())):
            rows = {}
            for world, x, y in inputs:
                obs = delivery.visual(x, visual)
                for name, tracks in schedules.items():
                    for cut in CUTS:
                        key = f"{world}/{name}/{cut}"
                        packed = act.build(
                            obs, renew_latency.accelerate(tracks, cut), "arrival"
                        )
                        codes = (
                            None
                            if net is not None
                            else saved["runs"][i][label][key]["actions"]
                        )
                        actions, raw = renew_latency.predict(packed, net, codes)
                        result = {"actions": raw}
                        for mode in MODES:
                            items = candidates(*packed, actions, mode)
                            result[mode] = {
                                "items": items,
                                "score": score(x, y, items, act.LAG),
                            }
                        if result["direct"]["items"] != deadlines.proposals(
                            *packed, actions, "arrival"
                        ):
                            raise ValueError("direct baseline mismatch")
                        if result["double"]["items"] != deadlines.proposals(
                            *packed, actions, "confirm"
                        ):
                            raise ValueError("confirmation baseline mismatch")
                        if label == "old":
                            baseline = previous["groups"][key]
                            if (
                                baseline["actions"] != raw
                                or baseline["proposals"] != result["direct"]["items"]
                                or baseline["metrics"] != result["direct"]["score"]
                            ):
                                raise ValueError("changed old arm")
                        rows[key] = result
            record[label] = rows
        primary = counts(record["new"], 8000)
        record["pass"] = gate(primary["direct"], primary["age"])
        report["runs"].append(record)
        print("completed", seed, flush=True)
    report["pass"] = all(t["pass"] for t in report["runs"])
    if saved is not None and act.encode(saved) != act.encode(report):
        raise ValueError("changed age confirmation results")
    return report


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    target = cli.add_mutually_exclusive_group(required=True)
    target.add_argument("--output", type=Path)
    target.add_argument("--verify", type=Path)
    cli.add_argument("--refit", action="store_true")
    args = cli.parse_args()
    data = run(act.load(args.verify) if args.verify else None, args.refit)
    if args.output:
        act.save(args.output, data)
    fields = (
        "tasks",
        "opportunities",
        "correct",
        "false_actions",
        "wrong_target",
        "cancelled",
        "no_proposal",
        "within_30ms",
    )
    print("seed cohort cut_us arm", *fields)
    for trial in data["runs"]:
        for cohort in ("old", "new"):
            for cut in CUTS:
                for mode, c in counts(trial[cohort], cut).items():
                    print(trial["seed"], cohort, cut, mode, *(c[k] for k in fields))
    print("primary gate", data["pass"])


if __name__ == "__main__":
    main()
