"""Replay coordinate change and 32 ms renewal on actual subscriber callbacks."""

import argparse
import gzip
import hashlib
import io
import json
from collections import Counter
from decimal import Decimal

from . import change_returns as synthetic
from . import source_pairs as pairs
from .change_filter import MODES, PERIOD_NS, selected
from .source_pairs import LABELS, LIMIT, PINS, canonical, check

ARCHIVE = pairs.RESEARCH / "pulse_change.json.gz"
THIN = {"whole": None, "thin0": 0, "thin1": 1, "thin2": 2}


def thin(stream, phase):
    """Delete a subset of already delivered evidence. Do not fill gaps."""
    check(
        phase is None or (type(phase) is int and phase in range(3)),
        "unknown thinning phase",
    )
    ordinal = 0
    dropped = set()
    for at, read in stream:
        if read.kind == "open" and not read.cached:
            if ordinal % 3 == phase:
                dropped.add(read.source)
            ordinal += 1
        if read.source not in dropped:
            yield at, read


def decisions(stream):
    """Replay each deletion phase against the same materialized subscription."""
    # An iterable may be a one-shot subscriber log. Only the offline controls
    # need multiple passes. Each selected() call still runs left to right.
    stream = tuple(stream)
    panels = {}
    for name, phase in THIN.items():
        samples = list(thin(stream, phase))
        remaining = {r.seq for _, r in samples}
        keep = {mode: list(selected(iter(samples), mode)) for mode in MODES}
        direct = [r.seq for _, r in samples if r.kind == "open" and not r.cached]
        check(keep["direct"] == direct, "lost direct evidence")
        for mode, ids in keep.items():
            check(
                ids == sorted(set(ids)) and set(ids) <= set(direct),
                f"invalid {mode} stream",
            )
        panels[name] = {
            "removed": [r.seq for _, r in stream if r.seq not in remaining],
            "kept": keep,
        }
    return panels


def first(window, ids):
    for event in window["events"]:
        if event["seq"] in ids:
            return [event["seq"], event["label"], event["at"] - window["ack"]]
    return [None, "absent", None]


def request(name, row, meta):
    # Obtain frame clocks, score labels and intervention windows only after
    # every online decision has been made for all deletion controls.
    stream = [
        (pairs.ns(w["decision"]["at"]), pairs.project(w))
        for w in row["subscription"]["wakes"]
    ]
    panels = decisions(stream)
    original, observed = pairs.replay(name, row, meta)
    check(tuple(r for _, r in stream) == tuple(observed), "different C stream")
    for which, panel in panels.items():
        chosen = {k: set(v) for k, v in panel["kept"].items()}
        panel["windows"] = []
        for w in original["windows"]:
            result = {k: first(w, ids) for k, ids in chosen.items()}
            if which == "whole":
                check(
                    result["direct"][0] == w["first"]["single"],
                    "different single first",
                )
            panel["windows"].append(result)
    return {**{k: original[k] for k in ("run", "seed", "group")}, "panels": panels}


def load(name):
    raw = (pairs.RESEARCH / "transient" / (name + ".jsonl.gz")).read_bytes()
    check(hashlib.sha256(raw).hexdigest() == PINS[name], "unexpected public input")
    with gzip.GzipFile(fileobj=io.BytesIO(raw)) as f:
        meta = json.loads(next(f), parse_float=Decimal)
        for line in f:
            row = json.loads(line, parse_float=Decimal)
            if row["role"] == "C":
                yield request(name, row, meta)


def timely(first_result):
    _, label, delta = first_result
    return label == "strict" and 0 <= delta < LIMIT


def metrics(windows):
    result = {}
    reference = [w["direct"] for w in windows]
    for mode in MODES:
        trials = [w[mode] for w in windows]
        counts = Counter(v[1] for v in trials)
        check(
            sum(counts.values()) == len(windows) and set(counts) <= set(LABELS),
            "unexpected label",
        )
        transitions = Counter()
        strict_lost = strict_gained = timely_lost = timely_gained = new_absent = 0
        for a, b in zip(reference, trials, strict=True):
            transitions[a[1] + "->" + b[1]] += 1
            strict_lost += a[1] == "strict" and b[1] != "strict"
            strict_gained += a[1] != "strict" and b[1] == "strict"
            timely_lost += timely(a) and not timely(b)
            timely_gained += not timely(a) and timely(b)
            new_absent += a[1] != "absent" and b[1] == "absent"
        result[mode] = {
            **{k: counts[k] for k in LABELS},
            "timely": sum(map(timely, trials)),
            "strict_lost": strict_lost,
            "strict_gained": strict_gained,
            "timely_lost": timely_lost,
            "timely_gained": timely_gained,
            "new_absent": new_absent,
            "from_direct": dict(transitions),
            "gate": not (counts["wrong"] or strict_lost or timely_lost or new_absent),
        }
    return result


def summary(runs):
    report = {}
    for which in THIN:
        panels = [row["panels"][which] for row in runs]
        windows = [w for p in panels for w in p["windows"]]
        check(len(windows) == 8 * len(runs), "incomplete windows")
        report[which] = {
            "requests": len(runs),
            "windows": len(windows),
            "removed": sum(len(p["removed"]) for p in panels),
            "retained": {m: sum(len(p["kept"][m]) for p in panels) for m in MODES},
            "first": metrics(windows),
        }
    return report


def study():
    runs = [row for name in PINS for row in load(name)]
    check(len(runs) == len({r["run"] for r in runs}) == 120, "incomplete C requests")
    groups = {
        key: summary([r for r in runs if r["group"] == key])
        for key in sorted({r["group"] for r in runs})
    }
    layouts = {
        str(key): summary([r for r in runs if r["seed"] == key])
        for key in sorted({r["seed"] for r in runs})
    }
    check(len(groups) == 12 and len(layouts) == 3, "unexpected historical split")
    cases = synthetic.panel()
    controls = {}
    for row in cases:
        group = "/".join(
            (
                row["split"],
                row["scene"],
                "lost" if row["loss"] else "whole",
                "visible" if row["visible"] else "silent",
            )
        )
        controls.setdefault(group, []).append(row["first"])
    check(
        len(controls) == 24 and all(len(ws) == 32 for ws in controls.values()),
        "incomplete synthetic returns",
    )
    controls = {key: metrics(ws) for key, ws in controls.items()}
    return {
        "schema": "openskydive.pulse-change.v1",
        "raw_sha256": PINS,
        "clock": "integer_ns",
        "refresh_ns": PERIOD_NS,
        "post_hoc": True,
        "input_authorized": False,
        "default_changed": False,
        "total": summary(runs),
        "groups": groups,
        "layouts": layouts,
        "public_gate": {
            m: all(
                panel["first"][m]["gate"]
                for g in groups.values()
                for panel in g.values()
            )
            for m in MODES
        },
        "synthetic_groups": controls,
        "runs": runs,
        "synthetic": cases,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--create", action="store_true", help="write the frozen record exclusively"
    )
    args = parser.parse_args()
    result = study()
    raw = canonical(result)
    if args.create:
        with ARCHIVE.open("xb") as f:
            f.write(gzip.compress(raw, compresslevel=6, mtime=0))
    check(gzip.decompress(ARCHIVE.read_bytes()) == raw, "change replay mismatch")
    print("Uncompressed SHA-256", hashlib.sha256(raw).hexdigest())
    print("Public gates", result["public_gate"])


if __name__ == "__main__":
    main()
