"""One additional response on a frozen stream. All times are microseconds."""

import argparse
import gzip
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

from . import activation as act
from . import deadlines, delivery
from .deadline_score import STEP_US, _windows, score

BASE = act.ARCHIVE.with_name("activation.json.gz")
PARENT = "f67797d459b66a29f99acb535e6b056faeb140893c4af2159bfa710b73ccabd6"
BUDGET = 30000
# Windows start at the first eligible arrival, not the resume command.
EXTRA = {
    "first": 0,
    "next16": 16000,
    "next32": 32000,
    "next": None,
    "post16": 16000,
    "post32": 32000,
    "post": None,
    "all": None,
}
REDUCTIONS = (0, 4000, 8000, 12000, 16000)


def propose(data, times, sources, actions, mode):
    """Gate frozen actions without access to the world labels or future events."""
    limit = EXTRA[mode]
    stats = Counter()
    proposals = []
    for i, clock in enumerate(times.tolist()):
        start = first = prior = None
        for j, now in enumerate(clock):
            if now < 0:
                break
            obs = data[i, j]
            if obs[8:].any():
                start = now if obs[11] else None
                first = prior = None
            source = int(sources[i, j])
            if start is None or source < start:
                continue
            if first is None:
                first = now
                stats["initial"] += 1
            else:
                if limit is not None and now - first > limit:
                    start = None
                    continue
                if source <= prior or (mode.startswith("post") and source < first):
                    continue
                stats["extra"] += 1
                stats["drawn_before_initial_delivery"] += int(source < first)
            prior = source
            action = int(actions[i, j])
            if action and obs[action - 1]:
                proposals.append([i, start, now, source, action])
                start = None
            elif mode == "first" or (mode != "all" and now != first):
                start = None
    return proposals, dict(stats)


def ceiling(x, y, tracks, cut, *, floor=0):
    """Timing-only necessary conditions. No GRU decisions or policy predictions.

    Give an oracle access to any delivered frame, including out-of-order ones.
    Subtract cut from its delay, flooring the result at floor. Count each
    window once. Dispatch is immediate on receipt plus a fixed actuator lag.
    """
    if type(floor) is not int or floor < 0:
        raise ValueError("invalid latency floor")
    c = Counter()
    for (i, _), (end, first) in _windows(x, y).items():
        if first is None:
            continue
        c["opportunities"] += 1
        track = tracks[(i // 2) % len(tracks)]
        candidates = []
        for source, arrival in track:
            due = max(source + floor, arrival - cut) + act.LAG
            if source >= first and due < end and due <= first + BUDGET:
                candidates.append((source, due))
        if not candidates:
            c["no_delivery"] += 1
        elif not any(
            y[i, s // STEP_US] and y[i, s // STEP_US] == y[i, d // STEP_US]
            for s, d in candidates
        ):
            c["no_joint_visibility"] += 1
        else:
            c["feasible"] += 1
    return dict(c)


def trial(x, y, packed, full, baseline):
    results = {}
    for name in EXTRA:
        items, stats = propose(*packed, full, name)
        results[name] = {
            "proposals": items,
            "reads": stats,
            "arrival": score(x, y, items, 0),
            "dispatch": score(x, y, items, act.LAG),
        }
    if (
        results["all"]["proposals"] != baseline["proposals"]
        or results["all"]["dispatch"] != baseline["scores"]
    ):
        raise ValueError("continuous baseline changed")
    return results


def run():
    raw = BASE.read_bytes()
    if sha256(raw).hexdigest() != PARENT:
        raise ValueError("wrong activation archive")
    saved = json.loads(gzip.decompress(raw))
    if saved["prior"] != act.PARENT:
        raise ValueError("wrong source")
    report = {"parent": PARENT, "schema": 1, "bounds": {}, "runs": []}
    for (seed, visual, _, schedules), record in zip(
        deadlines.experiments(), saved["runs"], strict=True
    ):
        if record["seed"] != seed:
            raise ValueError("wrong seed")
        groups = {}
        for world, x, y in delivery.worlds():
            obs = delivery.visual(x, visual)
            for name, tracks in schedules.items():
                key = f"{world}/{name}"
                old = record["groups"][key]
                packed = act.build(obs, tracks, "arrival")
                actions, _ = act.validate_codes(*packed, old["steps"])
                groups[key] = trial(
                    x, y, packed, actions["full"], old["metrics"]["full"]
                )
                if not report["runs"]:
                    report["bounds"][key] = {
                        str(cut): ceiling(x, y, tracks, cut) for cut in REDUCTIONS
                    }
        report["runs"].append({"seed": seed, "groups": groups})
    return report


def totals(groups):
    for mode in EXTRA:
        counts = Counter()
        for row in groups.values():
            counts.update(row[mode]["reads"])
            for measure in ("arrival", "dispatch"):
                counts.update(
                    {
                        measure + "_" + k: v
                        for k, v in row[mode][measure].items()
                        if type(v) is int
                    }
                )
        yield mode, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    dest = parser.add_mutually_exclusive_group(required=True)
    dest.add_argument("--output", type=Path)
    dest.add_argument("--verify", type=Path)
    args = parser.parse_args()
    result = run()
    if args.output:
        act.save(args.output, result)
    elif gzip.decompress(args.verify.read_bytes()) != act.encode(result):
        raise ValueError("renewal archive changed")
    print(
        "seed mode extra drawn_before_initial_delivery "
        "[correct false wrong cancelled no_proposal within30] for arrival then dispatch"
    )
    for rec in result["runs"]:
        for mode, c in totals(rec["groups"]):
            print(
                rec["seed"],
                mode,
                c["extra"],
                c["drawn_before_initial_delivery"],
                *(
                    c[m + "_" + k]
                    for m in ("arrival", "dispatch")
                    for k in (
                        "correct",
                        "false_actions",
                        "wrong_target",
                        "cancelled",
                        "no_proposal",
                        "within_30ms",
                    )
                ),
            )
    for cut in REDUCTIONS:
        print(
            "cut",
            cut,
            sum((Counter(g[str(cut)]) for g in result["bounds"].values()), Counter()),
        )


if __name__ == "__main__":
    main()
