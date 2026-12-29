"""Offline paired evaluation of a veto-only visual monitor on independent clocks."""

import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path

import torch

from . import activation as act
from . import affordance, age_confirm, deadlines, evidence, renew_latency
from . import continuous_scene as scene
from . import risk_accounting as ledger
from . import risk_replay as old

ARMS = ("direct", "queue", "side", "post", "reserve", "immediate", "late")
LAG = 8000


def monitor(arm, camera, side, now, source, action):
    """Only the selected object's predicted bit can veto. Never retry or retarget."""
    due = now + LAG
    if arm == "direct":
        return None
    if arm in ("immediate", "late"):
        # Hypothetical independent capture, same assumed 2 ms processing time.
        draw = now if arm == "immediate" else due - 2000
        candidate = draw, draw + 2000, side.read(draw)
    elif arm in ("queue", "side", "post", "reserve"):
        stream = camera if arm == "queue" else side
        candidate = stream.at(due - (2000 if arm == "reserve" else 0))
    else:
        raise ValueError("unregistered intervention")
    if candidate is None:
        return None
    draw, ready, bits = candidate
    if not draw <= ready <= due:
        raise ValueError("unavailable observation")
    if draw <= source or (arm == "post" and draw <= now):
        return None
    return [draw, ready, bool(bits[action - 1])]


def evaluate(cameras, sides, programs, goals, items):
    """Count every resume. Commands cancel first, even if target identity repeats."""
    by_window = {(i, start): (now, source, a) for i, start, now, source, a in items}
    if len(by_window) != len(items):
        raise ValueError("duplicate proposal")
    totals = {arm: Counter() for arm in ARMS}
    checks = []
    for i, (camera, side, program, requested) in enumerate(
        zip(cameras, sides, programs, goals, strict=True)
    ):
        commands = sorted(program)
        for start, target in requested.items():
            stop = next((t for t in commands if t > start), scene.HORIZON_US)
            first = camera.scene.first(start, stop, target)
            proposal = by_window.pop((i, start), None)
            for row in totals.values():
                row["windows"] += 1
                row["opportunities"] += int(first is not None)
            if proposal is None:
                for row in totals.values():
                    row["missing"] += 1
                continue
            now, source, a = proposal
            if not start <= source <= now < stop or not 1 <= a <= 4:
                raise ValueError("proposal outside resume")
            current = camera.at(now)
            if current is None or current[0] != source or not current[2][a - 1]:
                raise ValueError("missing camera support")
            due = now + LAG
            if due >= stop:
                for row in totals.values():
                    row["cancel"] += 1
                continue
            decisions = {
                arm: monitor(arm, camera, side, now, source, a) for arm in ARMS
            }
            checks.append([i, start, *decisions.values()])
            # Only the offline scorer sees the requested identity and outcome.
            present = camera.scene.mask(due) & (1 << (target - 1))
            correct = bool(present and a == target)
            timely = correct and first is not None and due - first <= 30000
            for arm, obs in decisions.items():
                row = totals[arm]
                if obs is not None:
                    row["covered"] += 1
                    draw, ready, allowed = obs
                    if ready <= now:
                        timing = "ready_by_proposal"
                    elif draw < now:
                        timing = "in_flight"
                    else:
                        timing = "at_proposal" if draw == now else "later"
                    row[timing] += 1
                    if not allowed:
                        kind = "veto_correct" if correct else "veto_error"
                        row[kind] += 1
                        row[f"{timing}_{kind}"] += 1
                        row["veto_timely"] += int(timely)
                        continue
                if correct:
                    row["correct"] += 1
                    row["timely"] += int(timely)
                else:
                    row["wrong" if present else "empty"] += 1
    if by_window:
        raise ValueError("unknown window")
    for row in totals.values():
        if (
            sum(
                row[k]
                for k in (
                    "missing",
                    "cancel",
                    "correct",
                    "wrong",
                    "empty",
                    "veto_correct",
                    "veto_error",
                )
            )
            != row["windows"]
        ):
            raise ValueError("lost window")
        if row["correct"] + row["veto_correct"] != totals["direct"]["correct"]:
            raise ValueError("unpaired veto")
        baseline = totals["direct"]
        if (
            row["timely"] + row["veto_timely"] != baseline["timely"]
            or row["wrong"] + row["empty"] + row["veto_error"]
            != baseline["wrong"] + baseline["empty"]
        ):
            raise ValueError("veto changed underlying action")
    return {arm: dict(row) for arm, row in totals.items()}, checks


def combined(groups):
    totals = {arm: Counter() for arm in ARMS}
    for group in groups.values():
        for arm, row in group["totals"].items():
            totals[arm].update(row)
    return totals


def gate(totals):
    def errors(row):
        return row["empty"] + row["wrong"]

    a, b = totals["direct"], totals["side"]
    return (
        100 * b["correct"] >= 99 * a["correct"]
        and b["timely"] >= a["timely"]
        and errors(b) < errors(a)
        and b["correct"] - 4 * errors(b) > a["correct"] - 4 * errors(a)
    )


def pair_cameras(schedule, worlds, tables):
    return [
        scene.Camera(schedule[i % len(schedule)], world, tables[i])
        for i, world in enumerate(worlds)
        for _ in range(2)
    ]


def run(saved=None, refit=False):
    if sha256(ledger.ARCHIVE.read_bytes()).hexdigest() != ledger.PIN:
        raise ValueError("wrong baseline")
    previous = act.load(ledger.ARCHIVE)
    torch.set_num_threads(1)
    programs, goals, hidden = zip(*scene.commands(), strict=True)
    report = {"schema": 1, "parent": ledger.PIN, "arms": list(ARMS), "runs": []}
    for index, ((seed, visual, _, tracks), baseline) in enumerate(
        zip(deadlines.experiments(), previous["runs"], strict=True)
    ):
        if seed != baseline["seed"]:
            raise ValueError("wrong training seed")
        net = None
        if saved is None or refit:
            net = evidence.policy.fit(seed, True)
            for key, _, _, packed in old.streams(old.histories(), visual, tracks):
                if (
                    renew_latency.predict(packed, net, None)[1]
                    != baseline["groups"][key]["actions"]
                ):
                    raise ValueError("previous policy actions differ")
        tables = affordance.unpack(visual["results"]["local"]["band"]["bits"])
        extra = scene.side_tracks(tracks["four"])
        groups = {}
        for mean in scene.MEANS:
            worlds = [
                scene.generate(pair, mean, hidden[2 * pair])
                for pair in range(len(tables))
            ]

            sides = pair_cameras(extra, worlds, tables)
            for clock in ("one", "four"):
                key = f"{mean}/{clock}"
                cameras = pair_cameras(tracks[clock], worlds, tables)
                packed = scene.pack(cameras, programs)
                codes = (
                    saved["runs"][index]["groups"][key]["actions"]
                    if net is None
                    else None
                )
                actions, raw = renew_latency.predict(packed, net, codes)
                items = age_confirm.candidates(*packed, actions, "direct")
                totals, checks = evaluate(cameras, sides, programs, goals, items)
                groups[key] = {
                    "actions": raw,
                    "items": items,
                    "checks": checks,
                    "totals": totals,
                }
        report["runs"].append(
            {"seed": seed, "groups": groups, "pass": gate(combined(groups))}
        )
    report["pass"] = all(t["pass"] for t in report["runs"])
    if saved is not None and act.encode(saved) != act.encode(report):
        raise ValueError("monitor replay mismatch")
    return report


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    group = cli.add_mutually_exclusive_group(required=True)
    group.add_argument("--output", type=Path)
    group.add_argument("--verify", type=Path)
    cli.add_argument("--refit", action="store_true")
    args = cli.parse_args()
    result = run(act.load(args.verify) if args.verify else None, args.refit)
    if args.output:
        act.save(args.output, result)
    for trial in result["runs"]:
        for arm, counts in combined(trial["groups"]).items():
            print(trial["seed"], arm, dict(counts))
    print("gate", result["pass"])


if __name__ == "__main__":
    main()
