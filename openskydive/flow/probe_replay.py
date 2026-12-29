"""Paired offline study of an on-demand target message versus faster delivery."""

import argparse
from collections import Counter
from functools import partial
from hashlib import sha256
from pathlib import Path

import torch

from . import absence_memory as mem
from . import absence_replay as parent
from . import activation as act
from . import age_confirm, deadlines, evidence, renew_latency
from . import continuous_scene as scene
from . import target_probe as probe

ARCHIVE = parent.ARCHIVE.with_name("absence_replay.json.gz")
PIN = "0c8044ef28b4186047fadcb11759b650e3399d031b7a3c01770f9e69a06ee1ba"
SEED = 85457
ARMS = ("direct", "native", "early", "ask", "both")
GOOD = ("correct", "timely")
TERMS = ("missing", "cancel", "timeout", "second_veto", "correct", "empty", "wrong")


def clocks(tracks, clock, seed):
    main = probe.accelerate(tracks[clock])
    side = probe.accelerate(scene.side_tracks(tracks["four"], seed=seed))
    return main, side


def stream(camera, side):
    return tuple(mem.merged([*parent.frames(camera), *parent.frames(side)]))


def read_bit(camera, draw, action):
    return bool(camera.read(draw)[action - 1])


def count(row, decision, original, final, due):
    """Correct includes timely outcomes, including held and retried subsets."""
    row["windows"] += 1
    row["correct" if final in GOOD else final] += 1
    row["timely"] += int(final == "timely")
    if decision is None:
        return
    row["requests"] += len(decision.requests)
    if original == "cancel":
        if final != "cancel":
            raise ValueError("revived cancelled command")
        return
    if not decision.check[2]:
        row["held"] += 1
        row["held_" + ("correct" if original in GOOD else original)] += 1
    if decision.kind == "retry":
        if not 0 < decision.at - due <= 30000:
            raise ValueError("retry outside budget")
        row["retried"] += 1
        row["extra_us"] += decision.at - due
        row["retry_" + ("correct" if final in GOOD else final)] += 1
    row["lost"] += int(original in GOOD and final not in GOOD)
    row["saved"] += int(original in ("wrong", "empty") and final in GOOD)
    row["spoiled"] += int(original in GOOD and final in ("empty", "wrong"))


def evaluate(cameras, sides, programs, goals, items, schedules):
    proposals = {tuple(item[:2]): item for item in items}
    if len(proposals) != len(items):
        raise ValueError("duplicate proposal")
    totals = {arm: Counter() for arm in ARMS}
    records = []
    main, side_clock = schedules
    for i, (cam, side, program, targets) in enumerate(
        zip(cameras, sides, programs, goals, strict=True)
    ):
        pair = i // 2
        native = stream(cam, side)
        early = stream(
            scene.Camera(main[pair % len(main)], cam.scene, cam.table),
            scene.Camera(side_clock[pair], cam.scene, cam.table),
        )
        commands = sorted(program)
        for start, goal in targets.items():
            stop = next((t for t in commands if t > start), scene.HORIZON_US)
            item = proposals.pop((i, start), None)
            if item is None:
                for row in totals.values():
                    count(row, None, "missing", "missing", None)
                continue
            _, _, now, source, a = item
            if cam.at(now)[0] != source or not read_bit(cam, source, a):
                raise ValueError("proposal lacks primary support")
            due = now + mem.LAG
            decisions = {
                arm: probe.decide(
                    early if arm in ("early", "both") else native,
                    item,
                    stop,
                    partial(read_bit, cam) if arm in ("ask", "both") else None,
                )
                for arm in ARMS[1:]
            }
            # The request generator never receives the desired identity or outcome.
            first = cam.scene.first(start, stop, goal)
            original = (
                parent.outcome(cam.scene, goal, first, a, due)
                if due < stop
                else "cancel"
            )
            count(totals["direct"], None, original, original, due)
            record = [i, start, original]
            for arm, d in decisions.items():
                final = d.kind
                if d.at is not None:
                    if not due <= d.at < stop:
                        raise ValueError("dispatch outside command")
                    final = parent.outcome(cam.scene, goal, first, a, d.at)
                count(totals[arm], d, original, final, due)
                record.append([d, final])
            records.append(record)
    if proposals:
        raise ValueError("unmatched proposal")
    for row in totals.values():
        if (
            sum(row[t] for t in TERMS) != row["windows"]
            or row["correct"]
            != totals["direct"]["correct"] + row["saved"] - row["lost"]
        ):
            raise ValueError("inconsistent paired outcomes")
    return {k: dict(v) for k, v in totals.items()}, records


def combined(groups):
    totals = {arm: Counter() for arm in ARMS}
    for g in groups.values():
        if g["totals"].keys() != totals.keys():
            raise ValueError("mismatched arms")
        for arm, row in g["totals"].items():
            totals[arm].update(row)
    return totals


def utility(row):
    return row["correct"] - 4 * (row["empty"] + row["wrong"])


def gate(totals):
    a, b = totals["direct"], totals["ask"]
    return {
        "primary": (
            100 * b["correct"] >= 99 * a["correct"]
            and b["timely"] >= a["timely"]
            and b["empty"] + b["wrong"] < a["empty"] + a["wrong"]
            and utility(b) > utility(a)
        ),
        "beats_controls": all(
            utility(b) > utility(totals[x]) for x in ("native", "early")
        ),
    }


def validate_previous(visual, tracks, net, old):
    """Replay the old GRU and both controls before changing the world seed."""
    for key, cams, sides, programs, goals in parent.streams(
        visual, tracks, parent.SEED
    ):
        group = old["groups"][key]
        packed = scene.pack(cams, programs)
        codes = group["actions"]
        actions, raw = renew_latency.predict(
            packed, net, None if net is not None else codes
        )
        items = age_confirm.candidates(*packed, actions, "direct")
        if raw != codes or items != group["items"]:
            raise ValueError("parent action mismatch")
        clock = key.split("/")[1]
        totals, records = evaluate(
            cams, sides, programs, goals, items, clocks(tracks, clock, parent.SEED)
        )
        checks = {(i, t): (c, h, r) for i, t, c, h, r in group["checks"]}
        proposals = {(i, t): (now, source) for i, t, now, source, _ in items}
        for i, t, original, (d, _), *_ in records:
            if original == "cancel":
                continue
            check, held, retry = checks.pop((i, t))
            now, source = proposals[i, t]
            expected = retry if "always" in held else ["dispatch", now + mem.LAG]
            stamp = check[0][:2] if check else [source, now]
            if (
                [d.kind, d.at] != expected
                or list(d.check[:2]) != stamp
                or (not d.check[2]) != ("always" in held)
            ):
                raise ValueError("parent decision mismatch")
        if checks:
            raise ValueError("unmatched parent checks")
        for new, previous in (("direct", "direct"), ("native", "always_retry")):
            previous_row = group["totals"][previous]
            for k in (*TERMS, "timely", "windows", "retried", "extra_us", "held"):
                if totals[new].get(k, 0) != previous_row.get(k, 0):
                    raise ValueError("control mismatch")
            for prefix in ("held_", "retry_"):
                for result in ("correct", "empty", "wrong"):
                    field = prefix + result
                    expected_count = previous_row.get(field, 0)
                    if result == "correct":
                        expected_count += previous_row.get(prefix + "timely", 0)
                    if totals[new].get(field, 0) != expected_count:
                        raise ValueError("parent subgroup mismatch")


def run(saved=None, refit=False):
    if sha256(ARCHIVE.read_bytes()).hexdigest() != PIN:
        raise ValueError("parent archive changed")
    torch.set_num_threads(1)
    trials = act.load(ARCHIVE)["runs"]
    report = {"schema": 1, "seed": SEED, "parent": PIN, "arms": list(ARMS), "runs": []}
    for n, ((seed, visual, _, tracks), old) in enumerate(
        zip(deadlines.experiments(), trials, strict=True)
    ):
        if seed != old["seed"]:
            raise ValueError("seed mismatch")
        net = evidence.policy.fit(seed, True) if saved is None or refit else None
        validate_previous(visual, tracks, net, old)
        groups = {}
        for key, cams, sides, programs, goals in parent.streams(visual, tracks, SEED):
            packed = scene.pack(cams, programs)
            codes = (
                None if net is not None else saved["runs"][n]["groups"][key]["actions"]
            )
            actions, raw = renew_latency.predict(packed, net, codes)
            items = age_confirm.candidates(*packed, actions, "direct")
            clock = key.split("/")[1]
            totals, records = evaluate(
                cams, sides, programs, goals, items, clocks(tracks, clock, SEED)
            )
            groups[key] = {
                "actions": raw,
                "items": items,
                "totals": totals,
                "records": records,
            }
        report["runs"].append(
            {"seed": seed, "groups": groups, "gate": gate(combined(groups))}
        )
    if saved is not None and act.encode(saved) != act.encode(report):
        raise ValueError("probe replay mismatch")
    return report


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    target = cli.add_mutually_exclusive_group(required=True)
    target.add_argument("--verify", type=Path)
    target.add_argument("--output", type=Path)
    cli.add_argument("--refit", action="store_true")
    args = cli.parse_args()
    report = run(act.load(args.verify) if args.verify else None, args.refit)
    if args.output:
        act.save(args.output, report)
    for trial in report["runs"]:
        print(trial["seed"], trial["gate"])
        for arm, row in combined(trial["groups"]).items():
            print(arm, utility(row), dict(row))


if __name__ == "__main__":
    main()
