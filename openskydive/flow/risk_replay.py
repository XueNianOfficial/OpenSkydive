"""Frozen-policy transfer study on fresh synthetic occlusion histories."""

import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from . import activation as act
from . import age_confirm as age
from . import (
    deadlines,
    delivery,
    delivery_model,
    evidence,
    renew,
    renew_latency,
    resume_cases,
)
from . import risk_route as risk
from .deadline_score import STEP_US, _windows, score

BASE = age.BASE.with_name("age_confirm.json.gz")
PARENT = "0b76121315cfb3802b79edbd959fafcefd7dcbd53f9acc047b8483f1d51b16e4"


def histories():
    events, y = resume_cases._generate("occluded", 85373)
    yield "rapid", events, y
    for seed, name in ((958273, "persistent"), (958274, "variable")):
        x = delivery_model.render(seed, events, name)
        yield name, x, np.stack([resume_cases._targets(r) for r in x])


def streams(worlds, visual, schedules):
    for world, x, y in worlds:
        obs = delivery.visual(x, visual)
        for name, tracks in schedules.items():
            for cut in age.CUTS:
                packed = act.build(
                    obs, renew_latency.accelerate(tracks, cut), "arrival"
                )
                yield f"{world}/{name}/{cut}", x, y, packed


def validate(packed, actions, items, decisions):
    """Check the streaming choices against two independent counterfactual paths."""
    for name in ("direct", "age"):
        if items[name] != age.candidates(*packed, actions, name):
            raise ValueError("baseline changed")
    old = [p for p in items["direct"] if p[2] + act.LAG - p[3] > renew.BUDGET]
    if [p for p, _ in decisions] != old:
        raise ValueError("candidate selection mismatch")
    delayed = {tuple(p[:2]): p for p in items["age"]}
    choices = {tuple(p[:2]): probs for p, probs in decisions}
    for name in risk.PROBES:
        expected = []
        for item in items["direct"]:
            key = tuple(item[:2])
            if key in choices and choices[key][name] >= risk.THRESHOLD:
                if key in delayed:
                    expected.append(delayed[key])
            else:
                expected.append(item)
        if expected != items[name]:
            raise ValueError("route changed after first candidate")


def diagnostics(x, y, decisions):
    """Only here may the scorer read the environment and cancellation times."""
    windows = _windows(x, y)
    out = Counter()
    for (i, start, now, drawn, action), probs in decisions:
        out["old"] += 1
        for k, p in probs.items():
            out["held_" + k] += int(p >= risk.THRESHOLD)
        out["different"] += int(
            (probs["fixed"] >= risk.THRESHOLD) != (probs["actual"] >= risk.THRESHOLD)
        )
        due = now + act.LAG
        if due >= windows[i, start][0]:
            out["cancelled"] += 1
            continue
        out["eligible"] += 1
        out["absent_source"] += int(not x[i, drawn // STEP_US, action - 1])
        absent = int(not x[i, due // STEP_US, action - 1])
        out["absent"] += absent
        for k, p in probs.items():
            out["squared_" + k] += (p - absent) ** 2
    return {k: round(v, 12) for k, v in out.items()}


def gate(res):
    def errors(row):
        return row["false_actions"] + row["wrong_target"]

    def utility(row):
        return row["correct"] - 4 * errors(row)

    actual, fixed = res["actual"], res["fixed"]
    return (
        age.gate(res["direct"], actual)
        and errors(actual) <= errors(fixed)
        and utility(actual) > utility(fixed)
    )


def counts(groups, cut):
    totals = {name: Counter() for name in risk.MODES}
    checks = Counter()
    for key, row in groups.items():
        if key.rsplit("/", 1)[-1] != str(cut):
            continue
        for name in risk.MODES:
            totals[name].update(
                {k: v for k, v in row["scores"][name].items() if type(v) is int}
            )
        checks.update(row["diag"])
    return totals, checks


def run(saved=None, refit=False):
    if sha256(BASE.read_bytes()).hexdigest() != PARENT:
        raise ValueError("wrong age reference")
    torch.set_num_threads(1)
    parent = act.load(BASE)
    report = {"schema": 1, "parent": PARENT, "runs": []}
    for i, ((seed, visual, _, schedules), previous) in enumerate(
        zip(deadlines.experiments(), parent["runs"], strict=True)
    ):
        if previous["seed"] != seed:
            raise ValueError("seed mismatch")
        net = None
        if saved is None or refit:
            net = evidence.policy.fit(seed, True)
            for key, _, _, packed in streams(age.worlds(), visual, schedules):
                if (
                    renew_latency.predict(packed, net, None)[1]
                    != previous["new"][key]["actions"]
                ):
                    raise ValueError("previous cohort actions changed")
        groups = {}
        for key, x, y, packed in streams(histories(), visual, schedules):
            codes = saved["runs"][i]["groups"][key]["actions"] if net is None else None
            actions, raw = renew_latency.predict(packed, net, codes)
            items, decisions = risk.propose(*packed, actions, act.LAG, renew.BUDGET)
            validate(packed, actions, items, decisions)
            groups[key] = {
                "actions": raw,
                "items": items,
                "scores": {k: score(x, y, v, act.LAG) for k, v in items.items()},
                "diag": diagnostics(x, y, decisions),
            }
        passed = gate(counts(groups, 8000)[0])
        report["runs"].append({"seed": seed, "groups": groups, "pass": passed})
    report["pass"] = all(row["pass"] for row in report["runs"])
    if saved is not None and act.encode(report) != act.encode(saved):
        raise ValueError("risk replay mismatch")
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
    for trial in data["runs"]:
        for cut in age.CUTS:
            totals, diag = counts(trial["groups"], cut)
            for k, v in totals.items():
                print(
                    trial["seed"],
                    cut,
                    k,
                    *(
                        v[f]
                        for f in (
                            "tasks",
                            "within_30ms",
                            "correct",
                            "false_actions",
                            "wrong_target",
                            "cancelled",
                            "no_proposal",
                        )
                    ),
                )
            print(dict(diag))
    print("primary gate", data["pass"])


if __name__ == "__main__":
    main()
