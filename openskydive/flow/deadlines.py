"""One proposal per resume command on periodic and arrival-driven simulations."""

import argparse
import gzip
import json
from pathlib import Path

import torch

from . import OUT, delivery
from . import deadline_gate as gate
from . import delivery_model as dm
from . import evidence as ev
from .deadline_score import score
from .deadline_stream import build

BASE = ev.DATA / "delivery.json.gz"
RULES = ("periodic", "arrival", "confirm", "forecast")
LAGS = (0, gate.LAG, 24000)


def proposals(data, times, sources, actions, rule, allowed=None):
    """Issue at most once per command. Never consult subsequent slots."""
    if rule not in RULES:
        raise ValueError("unknown gate")
    result = []
    for i in range(len(data)):
        start = None
        last = None
        for j, (t, s, a) in enumerate(
            zip(
                times[i].tolist(), sources[i].tolist(), actions[i].tolist(), strict=True
            )
        ):
            if t < 0:
                break
            if data[i, j, 8:].any():
                start = t // dm.STEP * dm.STEP if data[i, j, 11] else None
                last = None
            if start is None or s < start:
                continue
            if not a or not data[i, j, a - 1]:
                last = None
                continue
            if rule == "forecast" and not allowed[i, j, a - 1]:
                continue
            if rule == "confirm" and (last is None or last[1] != a or last[0] >= s):
                last = s, a
                continue
            result.append([i, start, t, s, a])
            start = None
    return result


def row(x, y, data, times, sources, actions, rule, allowed=None):
    items = proposals(data, times, sources, actions, rule, allowed)
    return {"proposals": items, "scores": {str(l): score(x, y, items, l) for l in LAGS}}


def experiments():
    schedules = delivery.schedules()
    with gzip.open(BASE, "rt") as f:
        baseline = json.load(f)["runs"]
    for seed, visual, old in zip(
        ev.mr.TRAIN_SEEDS, delivery.prior_runs(), baseline, strict=True
    ):
        if seed != visual["seed"] or seed != old["seed"]:
            raise ValueError("seed alignment")
        yield seed, visual, old, schedules


def run():
    torch.set_num_threads(1)
    report = {"prior": ev.sha256(BASE.read_bytes()).hexdigest(), "runs": []}
    for seed, visual, old, schedules in experiments():
        model = ev.policy.fit(seed, True)
        head = gate.fit(seed)
        groups = {}
        for name, x, y in delivery.worlds():
            obs = delivery.visual(x, visual)
            for k, track in schedules.items():
                group = {}
                groups[f"{name}/{k}"] = group
                for mode in ("periodic", "arrival"):
                    data, times, sources = build(obs, track, mode)
                    actions = ev.infer(model, data)
                    raw = ev.mr.codes(actions)
                    if (
                        mode == "periodic"
                        and raw != old["worlds"][name][k]["boundary"]["actions"]
                    ):
                        raise ValueError("periodic policy did not reproduce")
                    group[mode + "_actions"] = raw
                    group[mode + "_steps"] = int((times >= 0).sum())
                    if mode == "arrival":
                        permit = gate.permit(head, data, times, sources)
                        group["permit"] = delivery.encode(permit)
                    for rule in ("periodic",) if mode == "periodic" else RULES[1:]:
                        group[rule] = row(
                            x,
                            y,
                            data,
                            times,
                            sources,
                            actions,
                            rule,
                            permit if rule == "forecast" else None,
                        )
                print(
                    seed,
                    name,
                    k,
                    [
                        (
                            group[m]["scores"]["8000"]["correct"],
                            group[m]["scores"]["8000"]["false_actions"],
                        )
                        for m in RULES
                    ],
                    flush=True,
                )
        report["runs"].append({"seed": seed, "groups": groups})
    return report


def verify(report, refit=False):
    """Reconstruct clocks and proposals. Refit additionally validates network outputs."""
    if report["prior"] != ev.sha256(BASE.read_bytes()).hexdigest():
        raise ValueError("parent delivery archive changed")
    for (seed, visual, old, schedules), trial in zip(
        experiments(), report["runs"], strict=True
    ):
        if trial["seed"] != seed or set(trial["groups"]) != {
            f"{name}/{k}" for name in dm.WORLDS for k in schedules
        }:
            raise ValueError("trial mismatch")
        for name, x, y in delivery.worlds():
            obs = delivery.visual(x, visual)
            for k, track in schedules.items():
                group = trial["groups"][f"{name}/{k}"]
                for mode in ("periodic", "arrival"):
                    data, times, sources = build(obs, track, mode)
                    raw = group[mode + "_actions"]
                    actions = ev.control.decisions(raw)
                    if actions.shape != times.shape or group[mode + "_steps"] != int(
                        (times >= 0).sum()
                    ):
                        raise ValueError("clock mismatch")
                    if (
                        mode == "periodic"
                        and raw != old["worlds"][name][k]["boundary"]["actions"]
                    ):
                        raise ValueError("changed periodic baseline")
                    allowed = (
                        delivery.decode(group["permit"], data[:, :, :4].shape)
                        if mode == "arrival"
                        else None
                    )
                    for rule in ("periodic",) if mode == "periodic" else RULES[1:]:
                        if (
                            row(x, y, data, times, sources, actions, rule, allowed)
                            != group[rule]
                        ):
                            raise ValueError(
                                f"proposal or score mismatch {seed}/{name}/{k}/{rule}"
                            )
    if refit and run() != report:
        raise ValueError("independent refit disagreed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    target = parser.add_mutually_exclusive_group()
    target.add_argument("--output", type=Path, default=OUT / "deadlines.json.gz")
    target.add_argument("--verify", type=Path)
    parser.add_argument("--refit", action="store_true")
    args = parser.parse_args()
    if args.verify:
        with gzip.open(args.verify, "rt") as handle:
            verify(json.load(handle), args.refit)
        print("Verified", args.verify)
    elif args.refit:
        parser.error("--refit requires --verify")
    else:
        report = run()
        verify(report)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_bytes(
            gzip.compress(
                json.dumps(report, allow_nan=False, separators=(",", ":")).encode(),
                mtime=0,
            )
        )
        print("Wrote", args.output)


if __name__ == "__main__":
    main()
