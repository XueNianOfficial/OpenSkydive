"""Separate strictly post-change evidence from pixels in a crossing capture."""

import argparse
import math
import re
from collections import Counter

import cv2
import numpy as np

from ..relay import STRIDE, WIDTH
from ..relay.evaluate import percentiles
from .audit import require, verify_observations
from .evidence import load, run_path, write
from .publication_audit import (
    PUBLICATION_SCHEMA,
    published_before,
    verify_publications,
    verify_reading_entries,
)
from .pulse import COMMAND, materials, pulse_order, summary
from .record import verify_rgb


def matching(reading, center):
    row, col = divmod(reading["cells"][0], WIDTH // STRIDE)
    x, y = center
    return (
        reading["scores"][0] >= 0.5
        and max(
            abs(col * STRIDE + STRIDE // 2 - x), abs(row * STRIDE + STRIDE // 2 - y)
        )
        <= STRIDE // 2
    )


def _verify_passive_lifetime(row, decode):
    """Only the native pulse v2 schedule has these observation boundaries."""
    # observe() does one get(0), sets a priority target and never dispatches
    # actions or requests a generation change. Other producers can go stale.
    require(
        all(p["generation"] == p["fresh_generation"] == 0 for p in row["publications"]),
        "unexpected generation change in passive pulse",
    )
    # The first goal starts the stimulus sequence. The task is joined before
    # observed_ms, even when decoding outlasts the final visible window.
    start, end = decode["start"], decode["end"]
    first = decode["published"][0][0]
    require(
        len(row["decoding"]) == 1
        and all(type(t) in (int, float) and math.isfinite(t) for t in (start, end, first))
        and 0 <= start <= end <= row["observed_ms"]
        and start <= first <= row["windows"][0]["begin"],
        "passive decode outside stimulus or observation lifetime",
    )


def recheck(row, states):
    """Return a second, descriptive endpoint. Never use it to authorize an action."""
    records = []
    verify_observations(row)
    publications = verify_publications(row)
    # Legacy no-audit paths can still validate native entry IDs if supplied.
    if publications is None:
        verify_reading_entries(row)
    v2 = row.get("publication_schema") == PUBLICATION_SCHEMA
    if v2 or "observed_ms" in row:
        observed = row.get("observed_ms")
        require(type(observed) in (int, float) and math.isfinite(observed) and observed >= 0,
                "missing/invalid observation measurement cutoff")
        require(all(type(w["until"]) in (int, float) and 0 <= w["until"] <= observed
                    for w in row["windows"]), "window exceeds observation measurement cutoff")
    require(row["goal"] == "A" and not row["language_error"], "wrong Qwen target")
    decode = row["decoding"][0]
    require(
        decode["published"][0][1] == "A" and row["command"] == COMMAND,
        "unbound pulse target",
    )
    require(len(row["windows"]) == 8, "missing change")
    if v2:
        _verify_passive_lifetime(row, decode)
    frames = {f["seq"]: f for f in row["captures"]}
    for i, w in enumerate(row["windows"]):
        left, right = w["ack"], w["until"]
        target = w["state"]
        require(target == 1 - i % 2 and w["begin"] <= left < right, "invalid swap")
        require(
            i == 0 or w["begin"] == row["windows"][i - 1]["until"],
            "discontinuous window",
        )
        require(
            w["busy"] == (decode["start"] <= left and right <= decode["end"]),
            "incorrect busy flag",
        )
        if row.get("timer") == "wall":
            require(
                right - left >= row["duration_ms"] - 0.001, "stimulus returned early"
            )
        center = row["expected_centers"][target]
        # Pixel-matched captures may have started before acknowledgement.
        # The actual returned screenshot must finish in the visibility window.
        visible = {
            seq
            for seq, f in frames.items()
            if left <= f["end"] < right and states[f["rgb"]] == target
        }
        strict = {seq for seq in visible if frames[seq]["start"] >= left}
        encoded = [
            o
            for o in row["readings"]
            if o["reason"] != "cache" and o["source"] in visible
        ]
        good = [o for o in encoded if o["end"] < right and matching(o, center)]
        valid = [o for o in good if o["source"] in strict]
        require(w["captured"] == sorted(strict), "capture identity mismatch")
        require(
            w["encoded"] == [o["seq"] for o in encoded if o["source"] in strict],
            "encode mismatch",
        )
        require(
            w["matched"] == (valid[0]["seq"] if valid else None),
            "incorrect strict verdict",
        )
        strict_outputs = [o for o in encoded if o["source"] in strict]
        reason = None
        if not valid:
            if not strict:
                reason = "no_capture"
            elif not strict_outputs:
                reason = "not_encoded"
            elif all(o["end"] >= right for o in strict_outputs):
                reason = "late"
            else:
                reason = "wrong_prediction"
        require(w["miss"] == reason, "incorrect miss classification")
        require(
            w["latency_ms"] == (round(valid[0]["end"] - left, 3) if valid else None),
            "incorrect change latency",
        )
        event = {
            "run": row["run"],
            "index": i,
            "duration": round(right - left, 3),
            "strict": w["matched"],
            "visible": good[0]["seq"] if good else None,
            "crossing_only": bool(good and not valid),
            "busy": w["busy"],
            "strict_miss": w["miss"],
        }
        if publications is not None:
            event["strict_published"] = published_before(valid, publications, right)
            event["visible_published"] = published_before(good, publications, right)
        records.append(event)
    return records


def verify_pulse_design(manifest):
    require(manifest["suite"] == "passive-pulse", "expected a passive pulse recording")
    order = manifest["order"]
    require(type(order) is list and order, "empty pulse design")
    enabled = order[0].get("publication_audit", False)
    require(
        type(enabled) is bool
        and all(type(item.get("publication_audit", False)) is bool for item in order)
        and order == pulse_order(
            order[0].get("timer"), publication_audit=enabled,
            publication_schema=order[0].get("publication_schema")
        ),
        "incomplete, mixed or reordered pulse suite",
    )
    return order


def verify_publication_design_row(row, item):
    for key in ("publication_audit", "publication_schema"):
        require(
            (key in row) == (key in item)
            and type(row.get(key)) is type(item.get(key))
            and row.get(key) == item.get(key),
            "publication evidence differs from manifest",
        )


def read_pulses(folder):
    order = verify_pulse_design(load(folder / "manifest.json"))
    require(
        {item["run"] for item in order} == {p.stem for p in folder.glob("p*-*.json")},
        "partial or mixed pulse run",
    )
    rows, details = [], []
    cache = {}
    for item in order:
        require(re.fullmatch(r"p\d+-(paced|priority)", item["run"]), "bad run id")
        row = load(folder / (item["run"] + ".json"))
        require(all(row[k] == v for k, v in item.items()), "wrong pulse record")
        verify_publication_design_row(row, item)
        centers, _, tile, templates = materials(row["seed"])
        require([list(c) for c in centers] == row["expected_centers"], "wrong stimulus")
        states = {}
        for key in {f["rgb"] for f in row["captures"]}:
            require(re.fullmatch("[0-9a-f]{64}", key), "bad RGB fingerprint")
            if key not in cache:
                file = folder / "images" / (key + ".png")
                verify_rgb(file, key)
                cache[key] = cv2.cvtColor(cv2.imread(str(file)), cv2.COLOR_BGR2RGB)
            states[key] = int(
                np.argmin(
                    [cv2.norm(cache[key][tile], t, cv2.NORM_L1) for t in templates]
                )
            )
        details.extend(recheck(row, states))
        rows.append(row)
    report = per_arm(rows, details)
    keys = summary(rows).keys()
    require(
        load(folder / "pulse.json")
        == {label: {k: entry[k] for k in keys} for label, entry in report.items()},
        "pulse summary mismatch",
    )
    return rows, {"summary": report, "events": details}


def per_arm(rows, details):
    data = {}
    for label in ("paced-40", "paced-75", "priority-40", "priority-75"):
        selected = [r for r in rows if f"{r['mode']}-{r['duration_ms']}" == label]
        ids = {r["run"] for r in selected}
        entries = [e for e in details if e["run"] in ids]
        data[label] = {
            **summary(selected),
            "actual_window_ms": percentiles([e["duration"] for e in entries]),
            "pixel_ready": sum(e["visible"] is not None for e in entries),
            "crossing_only": sum(e["crossing_only"] for e in entries),
            "busy_visible": sum(
                e["visible"] is not None and e["busy"] for e in entries
            ),
            "strict_misses_excluding_crossing": dict(
                Counter(e["strict_miss"] for e in entries if not e["visible"])
            ),
        }
        if any("strict_published" in e for e in entries):
            require(
                all("strict_published" in e and "visible_published" in e for e in entries),
                "mixed publication evidence",
            )
            data[label]["strict_published"] = sum(e["strict_published"] is not None for e in entries)
            data[label]["visible_published"] = sum(e["visible_published"] is not None for e in entries)
        if any(r.get("publication_schema") == PUBLICATION_SCHEMA for r in selected):
            require(all(r.get("publication_schema") == PUBLICATION_SCHEMA for r in selected),
                    "mixed publication disposition schemas")
            dispositions = [p for r in selected for p in r["publications"]]
            terminal = [p for p in dispositions if p["status"] == "terminal_unpublished"]
            data[label]["reading_dispositions"] = {
                "published": len(dispositions) - len(terminal),
                "terminal_unpublished": len(terminal),
                "terminal_reasons": dict(Counter(p["terminal_reason"] for p in terminal)),
            }
    return data


def archived_pulses(rows):
    """Use the strict windows to identify repeated image hashes without the PNGs.

    This recomputes timing, location and crossing counts. The pixel labels
    themselves are independently checked only by read_pulses on the original PNGs.
    """
    states = {}
    for row in rows:
        images = {f["seq"]: f["rgb"] for f in row["captures"]}
        for w in row["windows"]:
            for seq in w["captured"]:
                require(
                    states.setdefault(images[seq], w["state"]) == w["state"],
                    "conflicting image labels",
                )
    details = [event for row in rows for event in recheck(row, states)]
    return {"summary": per_arm(rows, details), "events": details}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("id")
    folder = run_path(p.parse_args().id)
    _, result = read_pulses(folder)
    path = folder / "windows.json"
    if path.exists():
        require(load(path) == result, "recorded window summary changed")
    else:
        write(path, result)
    for key, data in result["summary"].items():
        print(key, data["actual_window_ms"], data["detected"], data["pixel_ready"])
