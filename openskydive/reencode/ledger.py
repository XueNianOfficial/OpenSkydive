"""Independently reconstruct the online decisions and cost from captured evidence.

Do not call the experimental policy's branch function here. Keep physical
supersession, predictive repetition and actual additional calls distinct.
"""

import re
from bisect import bisect_right
from hashlib import sha256

import cv2
import numpy as np

from ..duplex.device_overlap_audit import typed_equal
from ..overlap.disclosure import fields
from ..paired.evidence import require
from ..paired.exposure import stamp_ns
from ..relay import HEIGHT, WIDTH
from ..transient.consumption_audit import route
from .plan import ARMS


def image_keys(trials):
    images = {c["rgb"] for r in trials for c in r["captures"]}
    points = set()
    for r in trials:
        for o in r["readings"]:
            if o["reason"] != "cache":
                _, xy = route(o)
                if xy is not None:
                    points.add(tuple(xy))
    return sorted(images), sorted(points)


def key(xy):
    return f"{xy[0]},{xy[1]}"


def region_hashes(trials, folder):
    """Record exact equality of the previous model's route patch, not the oracle ROI."""
    images, points = image_keys(trials)
    crops = {}
    for name in images:
        require(re.fullmatch("[a-f0-9]{64}", name), "invalid image key")
        bgr = cv2.imread(str(folder / "images" / (name + ".png")), cv2.IMREAD_COLOR)
        require(
            bgr is not None and bgr.shape == (HEIGHT, WIDTH, 3),
            "missing or resized image",
        )
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        require(sha256(rgb).hexdigest() == name, "unexpected RGB bytes")
        store = crops[name] = {}
        for x, y in points:
            patch = np.ascontiguousarray(rgb[y - 8 : y + 9, x - 8 : x + 9])
            require(patch.shape == (17, 17, 3), "truncated target patch")
            store[key((x, y))] = sha256(patch).hexdigest()
    return crops


def verify_regions(trials, regions):
    images, points = image_keys(trials)
    fields(regions, images)
    for group in regions.values():
        fields(group, map(key, points))
        require(
            all(
                type(v) is str and re.fullmatch("[0-9a-f]{64}", v)
                for v in group.values()
            ),
            "invalid target patch hash",
        )


def moved(before, previous):
    """Use only the previous two actual noncache predictions for the active goal."""
    if (
        before is None
        or previous is None
        or previous["reason"] != "target_roi"
        or not previous["busy_at_entry"]
        or previous["goal_at_entry"] != "A"
        or previous["version_at_entry"] != 1
    ):
        return None
    a, x = route(before)
    b, y = route(previous)
    return [x, y] if a == b == "open" and x != y else None


def changed(previous, frame, frames, regions, *, only_open=False):
    if previous is None:
        return False
    kind, xy = route(previous)
    if xy is None or (only_open and kind != "open"):
        return False
    prior = frames[previous["seq"]]["rgb"]
    return regions[prior][key(xy)] != regions[frame["rgb"]][key(xy)]


def check_reason(row, previous, reading, frames, regions):
    frame = frames[reading["seq"]]
    if previous is None:
        require(reading["reason"] == "normal", "first encoding changed")
        return
    source = frames[previous["seq"]]
    if reading["reason"] == "cache":
        require(
            not changed(previous, frame, frames, regions)
            or reading["goal_at_entry"] is None,
            "cached an observed target change",
        )
        return
    if stamp_ns(row["demands"][0][0]) <= stamp_ns(reading["start"]) and changed(
        previous, frame, frames, regions
    ):
        expected = "target_roi"
    else:
        age = stamp_ns(frame["start"]) - stamp_ns(source["start"])
        expected = (
            "watchdog"
            if age >= 100_000_000 and source["rgb"] != frame["rgb"]
            else "normal"
        )
    require(reading["reason"] == expected, "unexplained model-region trigger")


def check_pace(gate, reading, expected):
    pace = gate["pace"]
    if reading["reason"] == "cache":
        require(pace is None and expected in ("stock", "shadow"), "cache bypass lost")
        return False
    fields(pace, ("start", "end", "skip", "waited"))
    skip = expected in ("repeat", "reserve")
    require(
        stamp_ns(reading["entry"])
        <= stamp_ns(pace["start"])
        <= stamp_ns(pace["end"])
        <= stamp_ns(reading["start"])
        and pace["skip"] is skip
        and type(pace["waited"]) is bool
        and (
            not skip
            or (
                not pace["waited"]
                and reading["seq"] == reading["entry_seq"]
                and reading["reason"]
                == ("normal" if expected == "repeat" else "target_roi")
            )
        ),
        "unexplained priority clock or scheduling branch",
    )
    return pace["waited"]


def check_entries(row, regions):
    """Prove every opportunity, including denied, shadow and replaced entries."""
    data, arm = row["reencode"], row["arm"]
    fields(data, ("arm", "schema", "entries"))
    require(
        data["schema"] == "openskydive.bounded_reencode.v1"
        and arm == data["arm"]
        and arm in ARMS
        and row["mode"] == "priority"
        and row["role"] == "C"
        and type(data["entries"]) is list,
        "unannounced intervention",
    )
    frames = {f["seq"]: f for f in row["captures"]}
    returns = [stamp_ns(f["end"]) for f in frames.values()]
    start, stop = (stamp_ns(row["subscription"][k]) for k in ("start", "stop"))
    last = previous = anchor = None
    used = waits = 0
    prior_at = 0
    events = []
    for gate, reading, pub in zip(
        data["entries"], row["readings"], row["publications"], strict=True
    ):
        begin, at = stamp_ns(gate["begin"]), stamp_ns(gate["at"])
        entry, result = reading["entry_seq"], reading["seq"]
        current = frames[entry]
        latest = bisect_right(returns, at)
        require(
            prior_at <= begin <= at <= stamp_ns(reading["entry"]) <= stop
            and 0 < entry <= latest
            and returns[entry - 1] <= begin
            and bisect_right(returns, begin) == latest,
            "entry outside available capture or preceding publication",
        )
        live = (
            last is not None
            and start <= at <= stop
            and reading["busy_at_entry"]
            and reading["version_at_entry"] == 1
            and reading["goal_at_entry"] == "A"
            and entry == latest
        )
        adjacent = last is not None and events[-1]["returned"] == last["seq"]
        move = moved(previous, last) if adjacent else None
        same = (
            move is not None
            and entry == last["seq"] + 1
            and current["rgb"] == frames[last["seq"]]["rgb"]
        )
        roi = anchor is not None and changed(
            last, current, frames, regions, only_open=True
        )
        gap = at - stamp_ns(last["end"]) if last else None
        first_gap = at - stamp_ns(anchor["end"]) if anchor else None
        expected = "stock"
        if live and gap >= 5_000_000:
            if same and used < 8:
                used += 1
                expected = (
                    "shadow" if arm == "A" else "paced" if arm == "S" else "repeat"
                )
            elif arm == "R" and roi and first_gap >= 25_000_000:
                expected = "reserve"
        rebuilt = {
            "begin": gate["begin"],
            "at": gate["at"],
            "entry_seq": entry,
            "latest": latest,
            "source": last["seq"] if last else None,
            "move": move,
            "active": live,
            "adjacent_match": same,
            "anchor": anchor["seq"] if anchor else None,
            "roi": roi,
            "gap_ns": gap,
            "original_gap_ns": first_gap,
            "branch": expected,
            "used": used,
            "pace": gate["pace"],
            "returned": result,
        }
        require(typed_equal(gate, rebuilt), "inconsistent guard, budget or source")
        check_reason(row, last, reading, frames, regions)
        waits += int(check_pace(gate, reading, expected))
        if reading["reason"] != "cache":
            require(
                result == bisect_right(returns, stamp_ns(reading["start"])),
                "Reader missed the most recent returned frame",
            )
        if last and current["rgb"] == frames[last["seq"]]["rgb"]:
            require(
                (reading["reason"] == "cache") == (expected in ("shadow", "stock")),
                "unregistered identical-frame encode or missing repeat",
            )
        kind = expected
        if expected == "paced":
            kind = (
                "entry"
                if result == entry
                else "replacement_same"
                if frames[result]["rgb"] == current["rgb"]
                else "replacement_changed"
            )
        if expected == "reserve":
            kind = "early" if gap < 25_000_000 else "already_due"
        events.append(
            {
                "returned": result,
                "branch": expected,
                "outcome": kind,
                "repeat": expected == "repeat" or kind in ("entry", "replacement_same"),
                "waiting": bool(gate["pace"] and gate["pace"]["waited"]),
                "inspection_ns": stamp_ns(reading["entry"]) - begin,
                "pacing_ns": (
                    stamp_ns(gate["pace"]["end"]) - stamp_ns(gate["pace"]["start"])
                    if gate["pace"]
                    else None
                ),
                "in_flight": stamp_ns(current["start"])
                <= prior_at
                < stamp_ns(current["end"]),
            }
        )
        if reading["reason"] != "cache":
            anchor = last if expected == "repeat" else None
            previous, last = last, reading
        prior_at = stamp_ns(pub.get("published_at", pub.get("terminal_at")))
    require(waits == row["producer"]["paced_waits"], "unexplained wait count")
    return events
