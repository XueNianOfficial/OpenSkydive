"""Offline attribution of the archived direct arm. No policy or retry replay.

Only the scorer inspects the terminal absence and undelivered source stamps.
An unsampled interval has no draw in the two recorded timing streams.
"""

import gzip
import json
from collections import Counter
from hashlib import sha256

from . import affordance, delivery_trace
from . import continuous_scene as scene
from .absence_memory import LAG, TAIL

SEED = 85421
ARCHIVE = "0c8044ef28b4186047fadcb11759b650e3399d031b7a3c01770f9e69a06ee1ba"
VISUAL = "67e2ba372be5d4d97cf1d901e2b79e9f1dd89ee704f661b88c90df6797f00a91"
KINDS = ("veto_empty", "late", "unsampled", "tail")


def _load(name, digest):
    data = (delivery_trace.DATA / name).read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"wrong archive: {name}")
    return json.loads(gzip.decompress(data))


def latest(track, cutoff):
    """Newest delivered source, breaking duplicate-source ties by first arrival."""
    return max(
        ((s, r) for s, r in track if r <= cutoff),
        key=lambda pair: (pair[0], -pair[1]),
        default=None,
    )


def onset(world, bit, source, due):
    """Last visible-to-absent transition, including blackout boundaries."""
    if not world.mask(source) & bit or world.mask(due) & bit:
        raise ValueError("expected visible proposal source and empty dispatch")
    changes = set(world.events)
    for start, end in world.hidden:
        changes.update((start, end))
    visible = True
    last = None
    for t in sorted(t for t in changes if source < t <= due):
        current = bool(world.mask(t) & bit)
        if visible and not current:
            last = t
        visible = current
    if last is None:
        raise ValueError("missing disappearance")
    return last


def classify(world, bit, source, due, track):
    """Partition empty issues, giving an actionable negative priority."""
    cutoff = due - TAIL
    stamp = latest(track, cutoff)
    if stamp is None or stamp[0] < source:
        raise ValueError("missing supporting observation")
    drawn = stamp[0]
    tau = onset(world, bit, source, due)
    if not world.mask(drawn) & bit:
        return "veto_empty", drawn < tau
    if tau > cutoff:
        return "tail", False
    if any(tau <= s <= cutoff < ready for s, ready in track):
        return "late", False
    return "unsampled", False


def _group(group, worlds, programs, goals, main, sides, tables):
    checks = {(i, start): check for i, start, check, *_ in group["checks"]}
    if len(checks) != len(group["checks"]):
        raise ValueError("duplicate check")
    fields = (
        *KINDS,
        "veto_reappeared",
        "veto_correct",
        "covered_empty",
        "empty",
        "correct",
        "covered",
        "cancel",
    )
    counts = Counter(dict.fromkeys(fields, 0))
    for i, start, now, source, action in group["items"]:
        pair = i // 2
        world = worlds[pair]
        primary = main[pair % 8]
        track = primary + sides[pair]
        stop = min((t for t in programs[i] if t > start), default=scene.HORIZON_US)
        if action != goals[i][start]:
            raise ValueError("wrong target identity")
        if not start <= source <= now < stop or latest(primary, now) != (source, now):
            raise ValueError("wrong proposal timing")
        due = now + LAG
        if due >= stop:
            counts["cancel"] += 1
            continue
        bit = 1 << (action - 1)
        if not world.mask(source) & bit:
            raise ValueError("false positive proposal")
        drawn, ready = latest(track, due - TAIL)
        check = checks.pop((i, start))
        newer = drawn > source
        visible = bool(world.mask(drawn) & bit)
        if newer != (check is not None):
            raise ValueError("coverage mismatch")
        if newer:
            s, r, bits = check[0]
            if (s, r) != (drawn, ready) or bits[action - 1] != visible:
                raise ValueError("check timing or selected bit mismatch")
        # Verify the selected prediction also for in-flight terminal draws.
        for stamp in {source, drawn} | {s for s, _ in track if drawn < s <= due - TAIL}:
            mask = world.mask(stamp)
            if any(
                table[pair, mask, action - 1] != bool(mask & bit) for table in tables
            ):
                raise ValueError("source recognition error")
        counts["covered"] += int(newer)
        if world.mask(due) & bit:
            counts["correct"] += 1
            counts["veto_correct"] += int(not visible)
        else:
            counts["empty"] += 1
            counts["covered_empty"] += int(newer)
            kind, reappeared = classify(world, bit, source, due, track)
            counts[kind] += 1
            counts["veto_reappeared"] += int(reappeared)
    if checks or sum(counts[k] for k in KINDS) != counts["empty"]:
        raise ValueError("incomplete partition")
    totals = group["totals"]
    for key in ("correct", "empty", "cancel", "covered"):
        if counts[key] != totals["direct"].get(key, 0):
            raise ValueError("direct count mismatch")
    for key in ("correct", "empty"):
        if counts[key] - counts["veto_" + key] != totals["always"].get(key, 0):
            raise ValueError("veto count mismatch")
    return dict(counts)


def run():
    result = _load("absence_replay.json.gz", ARCHIVE)
    runs = result["runs"]
    visual = _load("reconfirm.json.gz", VISUAL)["runs"]
    for trials in (runs, visual):
        if [r["seed"] for r in trials] != [5191, 5192, 5193]:
            raise ValueError("unexpected seeds")
    groups = runs[0]["groups"]
    if result["seed"] != SEED or any(r["groups"] != groups for r in runs[1:]):
        raise ValueError("non-equivalent replay")
    tables = [affordance.unpack(r["results"]["local"]["band"]["bits"]) for r in visual]
    programs, goals, hidden = zip(*scene.commands(seed=SEED), strict=True)
    tracks = delivery_trace.schedules()
    sides = scene.side_tracks(tracks["four"], seed=SEED)
    report = {}
    for mean in scene.MEANS:
        worlds = [
            scene.generate(i, mean, hidden[2 * i], seed=SEED) for i in range(len(sides))
        ]
        for clock in ("one", "four"):
            key = f"{mean}/{clock}"
            report[key] = _group(
                groups[key], worlds, programs, goals, tracks[clock], sides, tables
            )
    if report.keys() != groups.keys():
        raise ValueError("unexpected replay groups")
    return report


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
