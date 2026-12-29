"""Independent paired test of an absence monitor and a single bounded retry."""

import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path

import torch

from . import absence_memory as memory
from . import activation as act
from . import affordance, age_confirm, deadlines, evidence, renew_latency
from . import continuous_monitor as base
from . import continuous_scene as scene
from .renewal import Frame

SEED = 85421
ARCHIVE = base.ledger.ARCHIVE.with_name("continuous_monitor.json.gz")
PIN = "17b11fd75855747bc4e406540ce5bb4a870a52f5b8913c663c518445422b72ba"
RULES = ("direct", "always", "prior", "fixed", "actual")
ARMS = RULES + tuple(f"{r}_retry" for r in RULES[1:])


def streams(visual, tracks, seed):
    programs, goals, hidden = zip(*scene.commands(seed=seed), strict=True)
    tables = affordance.unpack(visual["results"]["local"]["band"]["bits"])
    extra = scene.side_tracks(tracks["four"], seed=seed)
    for mean in scene.MEANS:
        worlds = [
            scene.generate(i, mean, hidden[2 * i], seed=seed)
            for i in range(len(tables))
        ]
        sides = base.pair_cameras(extra, worlds, tables)
        for clock in ("one", "four"):
            cameras = base.pair_cameras(tracks[clock], worlds, tables)
            yield f"{mean}/{clock}", cameras, sides, programs, goals


def frames(camera):
    for s, t in zip(camera.sources[1:], camera.ready, strict=True):
        yield Frame(int(s), int(t), tuple(map(int, camera.read(int(s)))))


def outcome(world, goal, first, action, at):
    if not world.mask(at) & (1 << (goal - 1)):
        return "empty"
    if goal != action:
        return "wrong"
    return "timely" if first is not None and at - first <= 30000 else "correct"


def evaluate(cameras, sides, programs, goals, items):
    proposals = {tuple(item[:2]): item for item in items}
    if len(proposals) != len(items):
        raise ValueError("multiple proposals for one window")
    totals = {name: Counter() for name in ARMS}
    records = []
    for i, (camera, side, program, targets) in enumerate(
        zip(cameras, sides, programs, goals, strict=True)
    ):
        events = tuple(memory.merged([*frames(camera), *frames(side)]))
        commands = sorted(program)
        for start, goal in targets.items():
            stop = next((t for t in commands if t > start), scene.HORIZON_US)
            item = proposals.pop((i, start), None)
            for c in totals.values():
                c["windows"] += 1
            if item is None:
                for c in totals.values():
                    c["missing"] += 1
                continue
            _, _, now, source, a = item
            if not start <= source <= now < stop or not 1 <= a <= 4:
                raise ValueError("invalid source")
            initial = now + memory.LAG
            if initial >= stop:
                for c in totals.values():
                    c["cancel"] += 1
                continue
            check = memory.inspect(events, commands, item, stop)
            blocked = tuple(mode for mode in RULES if memory.hold(check, a, mode))
            # One shared counterfactual per candidate. Never condition entry on its outcome.
            again = memory.retry(events, item, stop) if blocked else None
            records.append([i, start, check, blocked, again])
            first = camera.scene.first(start, stop, goal)
            original = outcome(camera.scene, goal, first, a, initial)
            for arm, counts in totals.items():
                if check is not None:
                    counts["covered"] += 1
                rule = arm.removesuffix("_retry")
                at = initial
                if rule in blocked:
                    counts["held"] += 1
                    counts["held_" + original] += 1
                    if not arm.endswith("_retry"):
                        counts["abstained"] += 1
                        continue
                    result, at = again
                    if result != "retry":
                        counts[result] += 1
                        continue
                    if not initial < at <= initial + 30000 or at >= stop:
                        raise ValueError("late retry")
                    counts["retried"] += 1
                    counts["extra_us"] += at - initial
                final = outcome(camera.scene, goal, first, a, at)
                if at > initial:
                    counts["retry_" + final] += 1
                counts["correct" if final == "timely" else final] += 1
                counts["timely"] += int(final == "timely")
    if proposals:
        raise ValueError("unknown resume")
    for row in totals.values():
        if (
            sum(
                row[k]
                for k in (
                    "missing",
                    "cancel",
                    "abstained",
                    "second_veto",
                    "timeout",
                    "correct",
                    "empty",
                    "wrong",
                )
            )
            != row["windows"]
        ):
            raise ValueError("nonexclusive outcomes")
    return {k: dict(v) for k, v in totals.items()}, records


def combined(groups):
    totals = {arm: Counter() for arm in ARMS}
    for group in groups.values():
        if group["totals"].keys() != totals.keys():
            raise ValueError("missing or unknown arm")
        for arm, row in group["totals"].items():
            totals[arm].update(row)
    return totals


def gate(totals):
    def utility(row):
        return row["correct"] - 4 * (row["wrong"] + row["empty"])

    a, b = totals["direct"], totals["actual_retry"]
    primary = (
        100 * b["correct"] >= 99 * a["correct"]
        and b["timely"] >= a["timely"]
        and b["wrong"] + b["empty"] < a["wrong"] + a["empty"]
        and utility(b) > utility(a)
    )
    better = all(
        utility(b) > utility(totals[name]) for name in ("fixed_retry", "prior_retry")
    )
    return {"primary": primary, "beats_controls": better}


def run(saved=None, refit=False):
    if sha256(ARCHIVE.read_bytes()).hexdigest() != PIN:
        raise ValueError("wrong monitor archive")
    torch.set_num_threads(1)
    baseline = act.load(ARCHIVE)
    report = {"schema": 1, "seed": SEED, "parent": PIN, "runs": []}
    for index, ((seed, visual, _, tracks), previous) in enumerate(
        zip(deadlines.experiments(), baseline["runs"], strict=True)
    ):
        if seed != previous["seed"]:
            raise ValueError("wrong training seed")
        net = None
        if saved is None or refit:
            net = evidence.policy.fit(seed, True)
            for key, cams, _, programs, _ in streams(visual, tracks, scene.SEED):
                packed = scene.pack(cams, programs)
                if (
                    renew_latency.predict(packed, net, None)[1]
                    != previous["groups"][key]["actions"]
                ):
                    raise ValueError("frozen GRU changed")
        groups = {}
        for key, cams, sides, programs, goals in streams(visual, tracks, SEED):
            packed = scene.pack(cams, programs)
            codes = (
                None
                if net is not None
                else saved["runs"][index]["groups"][key]["actions"]
            )
            actions, raw = renew_latency.predict(packed, net, codes)
            items = age_confirm.candidates(*packed, actions, "direct")
            totals, records = evaluate(cams, sides, programs, goals, items)
            original, _ = base.evaluate(cams, sides, programs, goals, items)
            for m in (
                "windows",
                "missing",
                "cancel",
                "correct",
                "timely",
                "empty",
                "wrong",
            ):
                if original["direct"].get(m, 0) != totals["direct"].get(m, 0):
                    raise ValueError("direct dispatch changed")
            groups[key] = {
                "actions": raw,
                "items": items,
                "totals": totals,
                "checks": records,
            }
        report["runs"].append(
            {"seed": seed, "groups": groups, "gate": gate(combined(groups))}
        )
    if saved is not None and act.encode(saved) != act.encode(report):
        raise ValueError("absence replay mismatch")
    return report


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    target = cli.add_mutually_exclusive_group(required=True)
    target.add_argument("--verify", type=Path)
    target.add_argument("--output", type=Path)
    cli.add_argument("--refit", action="store_true")
    args = cli.parse_args()
    result = run(act.load(args.verify) if args.verify else None, args.refit)
    if args.output:
        act.save(args.output, result)
    for trial in result["runs"]:
        for arm, row in combined(trial["groups"]).items():
            print(trial["seed"], arm, dict(row))
        print(trial["gate"])


if __name__ == "__main__":
    main()
