"""Counterfactual delivery sensitivity. Rebuild and rerun the GRU for each clock."""

import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from . import activation as act
from . import deadlines, delivery, evidence, renew
from .deadline_score import score

BASE = renew.BASE.with_name("renew.json.gz")
PARENT = "c8367ce1e19da8a30d0bdb9d6de81836bd86d0fce8799b7898edb277abfb6e94"


def accelerate(tracks, cut):
    """Keep every draw and shift every delivery, flooring delay at zero."""
    if type(cut) is not int or cut < 0:
        raise ValueError("invalid delay reduction")
    return [
        sorted(((s, max(s, t - cut)) for s, t in row), key=lambda x: x[1])
        for row in tracks
    ]


def predict(packed, net, codes):
    valid = packed[1] >= 0
    if net is not None:
        actions = evidence.infer(net, packed[0])
        return actions, [
            row[mask].astype(np.uint8).tobytes().hex()
            for row, mask in zip(actions, valid, strict=True)
        ]
    actions = np.zeros(valid.shape, dtype=np.uint8)
    for j, (mask, code) in enumerate(zip(valid, codes, strict=True)):
        values = np.frombuffer(bytes.fromhex(code), dtype=np.uint8)
        if (
            len(values) != mask.sum()
            or (values > 4).any()
            or code != values.tobytes().hex()
        ):
            raise ValueError("changed action length or code")
        actions[j, mask] = values
    return actions, codes


def witnessed(x, y, stream, items):
    """Audit successful proposals after prediction. No labels enter the gate."""
    windows = renew._windows(x, y)
    valid = set()
    for i, start, now, source, action in items:
        end, first = windows[i, start]
        due = now + act.LAG
        if (
            first is None
            or due >= end
            or due - first > renew.BUDGET
            or y[i, due // renew.STEP_US] != action
        ):
            continue
        if (
            source < first
            or y[i, source // renew.STEP_US] != action
            or (source, now) not in stream[(i // 2) % len(stream)]
        ):
            raise ValueError("timely action without a supporting source")
        valid.add((i, start))
    return valid


def run(saved=None, refit=False):
    if sha256(BASE.read_bytes()).hexdigest() != PARENT:
        raise ValueError("wrong renewal baseline")
    torch.set_num_threads(1)
    base = act.load(BASE)
    rep = {"schema": 1, "parent": PARENT, "runs": []}
    for i, ((seed, visual, _, schedules), baseline) in enumerate(
        zip(deadlines.experiments(), base["runs"], strict=True)
    ):
        if seed != baseline["seed"]:
            raise ValueError("changed seed")
        net = evidence.policy.fit(seed, True) if saved is None or refit else None
        groups = {}
        for world, x, y in delivery.worlds():
            obs = delivery.visual(x, visual)
            for name, tracks in schedules.items():
                pair = f"{world}/{name}"
                for cut in renew.REDUCTIONS:
                    key = f"{pair}/{cut}"
                    stream = accelerate(tracks, cut)
                    packed = act.build(obs, stream, "arrival")
                    previous = (
                        None
                        if net is not None
                        else saved["runs"][i]["groups"][key]["actions"]
                    )
                    actions, raw = predict(packed, net, previous)
                    items, _ = renew.propose(*packed, actions, "all")
                    metrics = score(x, y, items, act.LAG)
                    if not cut:
                        full = baseline["groups"][pair]["all"]
                        if items != full["proposals"] or metrics != full["dispatch"]:
                            raise ValueError("zero-cut baseline mismatch")
                    actual = witnessed(x, y, stream, items)
                    limit = base["bounds"][pair][str(cut)].get("feasible", 0)
                    if len(actual) != metrics["within_30ms"] or len(actual) > limit:
                        raise ValueError("inconsistent timely evidence count")
                    groups[key] = {
                        "actions": raw,
                        "proposals": items,
                        "metrics": metrics,
                    }
        rep["runs"].append({"seed": seed, "groups": groups})
        print("completed", seed, flush=True)
    if saved is not None and act.encode(rep) != act.encode(saved):
        raise ValueError("renewal sensitivity mismatch")
    return rep


def totals(run, cut):
    out = Counter()
    for key, row in run["groups"].items():
        if key.split("/")[-1] == str(cut):
            out.update({k: v for k, v in row["metrics"].items() if type(v) is int})
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    dest = parser.add_mutually_exclusive_group(required=True)
    dest.add_argument("--output", type=Path)
    dest.add_argument("--verify", type=Path)
    parser.add_argument("--refit", action="store_true")
    args = parser.parse_args()
    rep = run(act.load(args.verify) if args.verify else None, args.refit)
    if args.output:
        act.save(args.output, rep)
    fields = (
        "correct",
        "false_actions",
        "wrong_target",
        "cancelled",
        "no_proposal",
        "within_30ms",
    )
    print("seed reduction_us", *fields)
    for trial in rep["runs"]:
        for cut in renew.REDUCTIONS:
            summary = totals(trial, cut)
            print(trial["seed"], cut, *(summary[k] for k in fields))


if __name__ == "__main__":
    main()
