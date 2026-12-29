"""Post hoc delivery sensitivity with one frozen, paired proposal stream."""

import argparse
from collections import Counter
from functools import partial
from hashlib import sha256
from pathlib import Path
from random import Random
from statistics import mean

from . import activation as act
from . import age_confirm, deadlines, renew_latency
from . import continuous_scene as scene
from . import probe_replay as study
from . import target_probe as probe

ARCHIVE = study.ARCHIVE.with_name("probe_replay.json.gz")
PIN = "e78bdc8f01fd07039c5a12a6c44df648ce5351e4b5b4d481c730ac4b9b2b1f3a"
REPEATS = 16
FIXED = (4000,) * 4
SLOW = (16000,) * 4


def plans(pair, start):
    """Pair service times across clocks, speeds, target variants and offsets."""
    yield "native", None, FIXED
    yield "ask", 2000, FIXED
    yield "edge", 2000, (4001, 4000, 4000, 4000)
    yield "now", 0, FIXED
    yield "slow", 2000, SLOW
    yield "slow_now", 0, SLOW
    for rep in range(REPEATS):
        rng = Random(f"service:{study.SEED}:{pair}:{start}:{rep}")
        delays = tuple(rng.randint(2000, 6000) for _ in range(4))
        yield f"jitter_{rep}", 2000, delays
        yield f"jitter_now_{rep}", 0, delays


def equal_trials():
    if sha256(ARCHIVE.read_bytes()).hexdigest() != PIN:
        raise ValueError("wrong probe archive")
    prior = act.load(ARCHIVE)
    if prior["seed"] != study.SEED or prior["arms"] != list(study.ARMS):
        raise ValueError("wrong protocol")
    groups = prior["runs"][0]["groups"]
    trials = list(deadlines.experiments())
    for (seed, visual, _, _), old in zip(trials, prior["runs"], strict=True):
        if seed != old["seed"] or groups != old["groups"]:
            raise ValueError("non-identical archived trials")
        bits = visual["results"]["local"]["band"]["bits"]
        if bits != trials[0][1]["results"]["local"]["band"]["bits"]:
            raise ValueError("different local predictions")
    return groups, trials[0][1], trials[0][-1]


def group_replay(cameras, sides, programs, goals, group):
    packed = scene.pack(cameras, programs)
    actions, _ = renew_latency.predict(packed, None, group["actions"])
    items = age_confirm.candidates(*packed, actions, "direct")
    if items != group["items"]:
        raise ValueError("frozen proposals changed")
    proposals = {tuple(item[:2]): item for item in items}
    records = {tuple(row[:2]): row for row in group["records"]}
    if len(records) != len(items) or len(proposals) != len(items):
        raise ValueError("duplicate or missing proposal")
    totals = {key: Counter() for key, _, _ in plans(0, 0)}
    hashes = {key: sha256() for key in totals}
    direct = Counter()
    for i, (cam, side, commands, targets) in enumerate(
        zip(cameras, sides, programs, goals, strict=True)
    ):
        events = study.stream(cam, side)
        read = partial(study.read_bit, cam)
        for start, goal in targets.items():
            item = proposals.pop((i, start), None)
            if item is None:
                for row in (direct, *totals.values()):
                    study.count(row, None, "missing", "missing", None)
                continue
            stop = min((t for t in commands if t > start), default=scene.HORIZON_US)
            _, _, now, _, a = item
            due = now + probe.LAG
            # Decisions consume only delivered predictions. Outcome scoring follows.
            evaluated = {
                key: (
                    probe.decide(events, item, stop)
                    if offset is None
                    else probe.decide(
                        events, item, stop, read, first=offset, delays=delays
                    )
                )
                for key, offset, delays in plans(i // 2, start)
            }
            first = cam.scene.first(start, stop, goal)
            original = (
                study.parent.outcome(cam.scene, goal, first, a, due)
                if due < stop
                else "cancel"
            )
            study.count(direct, None, original, original, due)
            archived = records.pop((i, start))
            if original != archived[2]:
                raise ValueError("direct mismatch")
            for key, d in evaluated.items():
                final = d.kind
                if d.at is not None:
                    if not due <= d.at < stop:
                        raise ValueError("invalid issue")
                    final = study.parent.outcome(cam.scene, goal, first, a, d.at)
                if key in ("native", "ask"):
                    old = archived[2 + study.ARMS.index(key)]
                    if act.encode([d, final]) != act.encode(old):
                        raise ValueError("control changed")
                if (
                    key in ("edge", "slow", "slow_now")
                    and d.check != evaluated["native"].check
                ):
                    raise ValueError("late response affected first check")
                row = totals[key]
                study.count(row, d, original, final, due)
                hashes[key].update(act.encode([i, start, d, final]))
                if key == "native" or original == "cancel":
                    continue
                native = evaluated["native"].check
                row["first_used"] += int(d.check[0] == d.requests[0])
                row["flips"] += int(native[2] != d.check[2])
    if proposals or records or dict(direct) != group["totals"]["direct"]:
        raise ValueError("unmatched control")
    for row in totals.values():
        if (
            row["windows"] != direct["windows"]
            or sum(row[k] for k in study.TERMS) != row["windows"]
            or row["correct"] != direct["correct"] + row["saved"] - row["lost"]
        ):
            raise ValueError("inconsistent outcomes")
    return {
        "direct": dict(direct),
        "totals": {k: dict(v) for k, v in totals.items()},
        "decision_sha256": {k: h.hexdigest() for k, h in hashes.items()},
    }


def combined(report):
    rows = {name: Counter() for name, _, _ in plans(0, 0)}
    rows["direct"] = Counter()
    for group in report["groups"].values():
        if set(group["totals"]) != rows.keys() - {"direct"}:
            raise ValueError("arm mismatch")
        rows["direct"].update(group["direct"])
        for name, arm in group["totals"].items():
            rows[name].update(arm)
    return rows


def run():
    frozen, visual, tracks = equal_trials()
    groups = {}
    for key, cams, sides, programs, goals in study.parent.streams(
        visual, tracks, study.SEED
    ):
        groups[key] = group_replay(cams, sides, programs, goals, frozen[key])
    if groups.keys() != frozen.keys():
        raise ValueError("missing group")
    return {"schema": 1, "parent": PIN, "repeats": REPEATS, "groups": groups}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    output = cli.add_mutually_exclusive_group(required=True)
    output.add_argument("--verify", type=Path)
    output.add_argument("--output", type=Path)
    args = cli.parse_args()
    result = run()
    if args.verify:
        if act.encode(act.load(args.verify)) != act.encode(result):
            raise ValueError("service replay mismatch")
    else:
        act.save(args.output, result)
    rows = combined(result)
    for name, row in rows.items():
        if not name.startswith("jitter"):
            print(name, study.utility(row), dict(row))
    for name in ("jitter", "jitter_now"):
        cases = [rows[f"{name}_{j}"] for j in range(REPEATS)]
        for k in (
            "first_used",
            "held",
            "correct",
            "timely",
            "empty",
            "saved",
            "lost",
            "utility",
        ):
            values = [study.utility(row) if k == "utility" else row[k] for row in cases]
            print(name, k, min(values), mean(values), max(values))


if __name__ == "__main__":
    main()
