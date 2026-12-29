"""Independent geometric oracle for the pending-action study on 31c6cb6.

Uses only the 28944cd protocol/generator and the historical instant design.
No project imports, model calls, screenshots, or input. The visible target at
one capture is derived from geometry without image recognition.
The archived records are read only after all predictions are made.
"""

import argparse
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import accumulate, combinations
from pathlib import Path
from random import Random

NAMES = "ABCD"
SCENES = (
    "steady",
    "absent",
    "move",
    "bounce",
    "disable",
    "blink",
    "hide",
    "return",
    "twin",
)
ARMS = {"lock8": 8, "lock4": 4, "lock2": 2, "lock0": 0, "refresh8": 8, "refresh2": 2}
OLD_DIGEST = "7e63ab26ac0844dfe57689126306f723b3781a11a7cbcf8473d5153a497fc2d7"


def check(ok, message):
    if not ok:
        raise ValueError(message)


@dataclass(frozen=True)
class Draw:
    seed: int
    centers: dict
    extra: tuple
    targets: tuple
    boundaries: tuple
    captures: tuple
    effects: tuple


def draw(split, cadence, index):
    old = split == "old"
    slow_cadence = cadence == "sparse"
    seed = (2712202600 if old else 2712530000) + 1000 * int(slow_cadence) + index
    geo = Random(seed)
    ax, ay = ((16, 19), (15, 128)) if old else ((24, 28), (12, 131))
    jitter = 5 if old else 4
    left = 54 if old else 64
    a = (geo.randint(*ax), geo.randint(*ay))
    sites = []
    for ordinal in range(20):
        i, j = divmod(ordinal, 4)
        x = left + i * 36 + geo.randint(-jitter, jitter)
        y = 18 + j * 36 + geo.randint(-jitter, jitter)
        sites.append((x, y))
    locations = [a, *geo.sample(sites, 4)]
    extra = locations.pop()
    # All five possible sites must admit a separate 19x19 raster with
    # non-touching borders, so geometry suffices for unique detections.
    points = locations + [extra]
    check(all(9 <= x <= 230 and 9 <= y <= 134 for x, y in points), "clipped tile")
    for (x, y), (u, v) in combinations(points, 2):
        check(max(abs(x - u), abs(y - v)) >= 20, "tile neighborhoods touch")
    rng = Random(seed + 10000)
    root, pushed, revision, interrupt = rng.sample(NAMES, 4)
    stack = [root, pushed]
    stack[-1] = revision
    stack.append(interrupt)
    restored = []
    for _ in range(2):
        stack.pop()
        restored.append(stack[-1])
    rng = Random(seed + 20000)
    lengths = [rng.randint(64, 96) for _ in range(4)]
    lengths += [rng.randint(64, 96) if old else rng.randint(18, 62) for _ in range(2)]
    bounds = tuple(accumulate(lengths))[-3:]
    steps = (8, 12, 16) if slow_cadence else (4, 6, 8)
    now = rng.randrange(steps[0])
    phase = rng.randrange(3)
    captures = []
    while now < bounds[-1]:
        fast = rng.randint(5, 9) if old else rng.randint(3, 12)
        slow = rng.randint(15, 27) if len(captures) % 3 == phase else None
        captures.append((now, fast, slow))
        now += rng.choice(steps)
    rng = Random(seed + 30000)
    effects = tuple((rng.randint(4, 22), rng.randint(3, 11)) for _ in range(2))
    return Draw(
        seed,
        dict(zip(NAMES, locations, strict=True)),
        extra,
        tuple(restored),
        bounds,
        tuple(captures),
        effects,
    )


def callbacks(case, loss):
    # Keep the original source identifiers, including the holes. Both channels
    # disappear when an entire capture is lost. Slow reads affect row numbers.
    lost = set()
    if loss:
        for origin in case.boundaries[:2]:
            lost.add(next(i for i, c in enumerate(case.captures) if c[0] >= origin))
    check(len(lost) == loss * 2, "invalid lost source count")
    events = []
    for source, (capture, fast, slow) in enumerate(case.captures):
        if source in lost:
            continue
        for kind, elapsed in enumerate((fast, slow)):
            if elapsed is not None and capture + elapsed < case.boundaries[-1]:
                events.append((capture + elapsed, source, kind, capture))
    return sorted(events), sorted(lost)


def position(case, scene, slot, elapsed, *, visible):
    """Position seen in the pixels, or legal at scoring time. Half-open effects."""
    goal = case.targets[slot]
    nominal = case.centers[goal]
    if scene == "absent":
        return None
    onset, width = case.effects[slot]
    if elapsed < onset:
        return nominal
    if scene in ("bounce", "blink", "return") and elapsed >= onset + width:
        return nominal
    if scene in ("move", "bounce"):
        return case.extra
    if scene == "steady" or (scene == "twin" and visible):
        return nominal
    return None


def annotate(when, source, capture, row, point, goal):
    return {
        "row": row,
        "source": source,
        "capture_ms": capture,
        "arrival_ms": when,
        "hit": None if point is None else [goal, *point],
    }


def window_inputs(case, slot, scene, events):
    origin, boundary = case.boundaries[slot : slot + 2]
    returned = []
    # Declarative prefix maximum. Any later arrival from an older capture is
    # ineligible, even if the dominating capture contained no matching target.
    admissible = [
        (arrive - origin, source, start - origin, row)
        for row, (arrive, source, kind, start) in enumerate(events)
        if kind == 0 and origin <= start <= arrive < boundary
    ]
    for ordinal, (when, source, capture, row) in enumerate(admissible):
        if any(e[1] > source for e in admissible[:ordinal]):
            continue
        check(0 <= when - capture <= 32, "unexpected fast delay")
        point = position(case, scene, slot, capture, visible=True)
        returned.append(annotate(when, source, capture, row, point, case.targets[slot]))
    return returned


def pick(reads, arm, stop_ms):
    # This function gets no scoring state, world coordinates or hidden labels.
    first = next((p for p in reads if p["hit"] is not None), None)
    if first is None:
        return None, None, None, "none"
    due = first["arrival_ms"] + ARMS[arm]
    if due >= stop_ms:
        return first, due, None, "preempt"
    selected = first
    if arm.startswith("refresh"):
        selected = max(
            (p for p in reads if p["arrival_ms"] <= due), key=lambda p: p["source"]
        )
    return first, due, selected, "abstain" if selected["hit"] is None else "send"


def score_window(split, cadence, index, case, scene, loss, events, dropped, slot):
    pop, stop = case.boundaries[slot : slot + 2]
    goal = case.targets[slot]
    reads = window_inputs(case, slot, scene, events)
    choices = {arm: pick(reads, arm, stop - pop) for arm in ARMS}
    initial = choices["lock8"][0]

    def correct(hit, elapsed):
        xy = position(case, scene, slot, elapsed, visible=False)
        return xy is not None and hit == [goal, *xy]

    row = {
        "split": split,
        "cadence": cadence,
        "index": index,
        "scene": scene,
        "loss": loss,
        "slot": slot,
        "pop": pop,
        "stop": stop,
        "goal": goal,
        "seed": case.seed,
        "dropped": dropped,
        "initial": None,
        "arms": {},
        "accepted_fast": reads,
    }
    if initial is not None:
        first = initial["arrival_ms"]
        row["initial"] = {
            "row": initial["row"],
            "source": initial["source"],
            "capture_ms": initial["capture_ms"],
            "hit": initial["hit"],
            "first_ms": first,
            "first": "right" if correct(initial["hit"], first) else "wrong",
            "source_right": correct(initial["hit"], initial["capture_ms"]),
        }
    for arm, (first, due, selected, state) in choices.items():
        check(first == initial, "first choice diverged")
        decision = {
            key: selected[key] if selected is not None else None
            for key in ("row", "source", "capture_ms", "arrival_ms", "hit")
        }
        dispatched = state == "send"
        if dispatched:
            state = "right" if correct(selected["hit"], due) else "wrong"
        decision.update(
            outcome=state,
            timely=state == "right" and due < 30,
            scheduled_ms=due,
            dispatch_ms=due if dispatched else None,
        )
        row["arms"][arm] = decision
    return row


def windows():
    output = []
    seen = set()
    for split in ("old", "new"):
        for cadence in ("dense", "sparse"):
            for index in range(64):
                case = draw(split, cadence, index)
                layout = tuple(case.centers.values())
                check(layout not in seen, "duplicate layout")
                seen.add(layout)
                links = [callbacks(case, loss) for loss in range(2)]
                visible = {}
                for scene in SCENES:
                    for loss, (events, dropped) in enumerate(links):
                        for slot in (0, 1):
                            row = score_window(
                                split,
                                cadence,
                                index,
                                case,
                                scene,
                                loss,
                                events,
                                dropped,
                                slot,
                            )
                            if scene == "steady":
                                visible[loss, slot] = row["accepted_fast"]
                            if scene == "twin":
                                check(
                                    visible[loss, slot] == row["accepted_fast"],
                                    "hidden state leaked into observations",
                                )
                            output.append(row)
    check(len(output) == 9216, "incomplete episode panel")
    return output


def compare_old(rows, path):
    raw = gzip.decompress(path.read_bytes())
    check(hashlib.sha256(raw).hexdigest() == OLD_DIGEST, "unknown old reference")
    old = json.loads(raw)
    index = {}
    for episode in old["episodes"]:
        check(len(episode["windows"]) == 2, "old return count")
        for slot, item in enumerate(episode["windows"]):
            key = tuple(episode[k] for k in ("cadence", "index", "scene", "loss")) + (
                slot,
            )
            check(key not in index, "old duplicate")
            index[key] = item
    check(len(index) == 4608, "old window count")
    for row in rows:
        if row["split"] != "old":
            continue
        key = tuple(row[k] for k in ("cadence", "index", "scene", "loss", "slot"))
        item = index.pop(key)
        lock = row["arms"]["lock8"]
        expected = {"instant": lock["outcome"], "first": "none"}
        if row["initial"] is not None:
            expected.update(row["initial"])
            expected["scheduled_ms"] = lock["scheduled_ms"]
        actual = {k: v for k, v in item.items() if k not in ("followup", "veto")}
        check(
            json.dumps(expected, sort_keys=True) == json.dumps(actual, sort_keys=True),
            f"old mismatch {key}: {expected} vs {actual}",
        )
    check(not index, "unmatched rows")


def summarize(rows):
    by_cell = defaultdict(list)
    for row in rows:
        by_cell[
            row["split"],
            row["cadence"],
            row["loss"],
            "twin" if row["scene"] == "twin" else "visible",
        ].append(row)
    cells = []
    for (split, cadence, loss, subset), group in by_cell.items():
        check(len(group) == (128 if subset == "twin" else 1024), "bad cell")
        record = {
            "split": split,
            "cadence": cadence,
            "loss": loss,
            "subset": subset,
            "windows": len(group),
            "arms": {},
        }
        for arm in ARMS:
            counts = Counter()
            damaged = defaultdict(set)
            for row in group:
                x = row["arms"]["lock8"]
                y = row["arms"][arm]
                counts[y["outcome"]] += 1
                counts["timely"] += int(y["timely"])
                for field, label in (
                    ("outcome", "right"),
                    ("outcome", "wrong"),
                    ("timely", True),
                ):
                    metric = label if field == "outcome" else field
                    before, after = x[field] == label, y[field] == label
                    if before != after:
                        change = ("gained_" if after else "lost_") + metric
                        counts[change] += 1
                        damaged[change].add(row["index"])
            names = (
                "right",
                "wrong",
                "none",
                "abstain",
                "preempt",
                "timely",
                "gained_right",
                "lost_right",
                "gained_wrong",
                "lost_wrong",
                "gained_timely",
                "lost_timely",
            )
            stats = {k: counts[k] for k in names}
            stats["layouts"] = {k: len(damaged[k]) for k in names[6:]}
            if split == "new" and subset == "visible" and arm in ("lock2", "refresh8"):
                ref = record["arms"]["lock8"]
                stats["eligible"] = (
                    ref["wrong"] > 0
                    and 10 * stats["wrong"] <= 9 * ref["wrong"]
                    and 100 * stats["lost_right"] <= ref["right"]
                    and stats["gained_wrong"] == 0
                    and stats["lost_timely"] == 0
                )
            record["arms"][arm] = stats
        cells.append(record)
    return cells


def canonical(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)


def compare_windows(predictions, observations):
    """Compare complete slots, including the negative source of an abstention."""
    check(len(observations) == len(predictions), "incorrect window count")
    index = {}
    fields = ("split", "cadence", "index", "scene", "loss", "slot")
    for obs in observations:
        key = tuple(obs[k] for k in fields)
        check(key not in index, "duplicate recorded window")
        index[key] = obs
    for prediction in predictions:
        key = tuple(prediction[k] for k in fields)
        check(key in index, f"missing window {key}")
        expected = {
            k: prediction[k] for k in (*fields, "goal", "pop", "stop", "initial")
        }
        expected["arms"] = {
            name: {k: v for k, v in decision.items() if k != "row"}
            for name, decision in prediction["arms"].items()
        }
        obs = index.pop(key)
        check(canonical(expected) == canonical(obs), f"action mismatch {key}")
    check(not index, "extra observed window")


def compare_cells(cells, summary):
    """Check counts, paired damage to distinct layouts and primary decisions."""
    rename = {"gained_wrong": "new_wrong", "lost_wrong": "prevented_wrong"}
    eligible = defaultdict(list)
    for record in cells:
        key = f"{record['split']}/{record['cadence']}/{record['loss']}"
        if record["subset"] == "twin":
            key += "/twin"
        for arm, expected in record["arms"].items():
            raw = summary["table"][key][arm]
            counts = {k: v for k, v in raw.items() if k not in ("layouts", "paired")}
            counts.update(raw["paired"])
            target = {
                rename.get(k, k): v
                for k, v in expected.items()
                if k not in ("layouts", "eligible")
            }
            target["n"] = record["windows"]
            check(
                canonical(counts) == canonical(target), f"summary mismatch {key}/{arm}"
            )
            harmed = {
                rename.get(k, k): expected["layouts"][k]
                for k in ("gained_wrong", "lost_right", "lost_timely")
            }
            check(
                canonical(raw["layouts"]) == canonical(harmed),
                f"layout mismatch {key}/{arm}",
            )
            if "eligible" in expected:
                eligible[arm].append(expected["eligible"])
                check(
                    all(summary["checks"][key][arm].values()) is expected["eligible"],
                    f"gate mismatch {key}/{arm}",
                )
    check(
        set(eligible) == {"lock2", "refresh8"}
        and all(len(seq) == 4 for seq in eligible.values()),
        "incomplete primary panel",
    )
    check(
        canonical(summary["passed"])
        == canonical({a: all(v) for a, v in eligible.items()}),
        "overall verdict mismatch",
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--baseline", type=Path, default=Path("research/flow/instant_veto.json.gz")
    )
    cli.add_argument(
        "--verify", type=Path, default=Path("research/flow/dispatch_study.json.gz")
    )
    args = cli.parse_args()
    predictions = windows()
    cells = summarize(predictions)
    compare_old(predictions, args.baseline)
    raw = gzip.decompress(args.verify.read_bytes())
    data = json.loads(raw)
    check(canonical(data).encode("ascii") == raw, "noncanonical archive")
    check(
        data["format"] == "openskydive.flow.dispatch.v1"
        and data["prior"] == OLD_DIGEST,
        "different reference or schema",
    )
    compare_windows(predictions, data["windows"])
    compare_cells(cells, data["summary"])
    print(
        "Verified",
        len(predictions),
        "windows,",
        len(predictions) * len(ARMS),
        "actions and",
        len(cells) * len(ARMS),
        "arm summaries",
    )
    print("Uncompressed SHA-256", hashlib.sha256(raw).hexdigest())


if __name__ == "__main__":
    main()
