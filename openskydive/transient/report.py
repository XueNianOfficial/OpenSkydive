"""Publication deadlines, exposure matching and source identities for passive pulses."""

import argparse
import json
from collections import Counter

from ..duplex.device_overlap_audit import typed_equal
from ..paired.archive import ARCHIVE, archived, gather
from ..paired.evidence import digest, identify, load, require, run_path, write
from ..paired.exposure import MAX_GAP_NS, pairs, stamp_ns
from ..paired.exposure import endpoints as tally
from ..paired.pulse_audit import recheck
from ..relay.evaluate import percentiles
from .pixels import check_images
from .review import PROTOCOL, check_schedule, counts, endpoints, images_by_state

LABELS = ("strict", "strict_published", "visible", "visible_published")
PINS = {
    ".jsonl.gz": "94176e5028b1d3eccbc260552c6cdc100ee7df0e657beb22994afb0875fc7fdf",
    ".json": "8c2dee583421a3060996cb41345a3ab878026189cba4b60c16a47313467830bd",
    "-publication.json": "ff4e3085db11c665433c5c24b15ebe4ef1148aa0327c45771f76a23fc1926f7b",
}


def timing(values):
    data = [n for n in values if n is not None]
    return {
        "n": len(data),
        "under_30_ms": sum(n < 30_000_000 for n in data),
        "p50_p95_ms": percentiles([n / 1e6 for n in data]),
    }


def performance(rows, events):
    r = [v for row in rows for v in row["readings"] if v["reason"] != "cache"]
    observations = [
        (o, p)
        for row in rows
        for o, p in zip(row["readings"], row["publications"], strict=True)
        if p["status"] == "published"
    ]
    fresh = [(o, p) for o, p in observations if o["reason"] != "cache"]
    q = [row["decoding"][0] for row in rows]
    return {
        "windows": len(events),
        "busy": sum(e["busy"] for e in events),
        "captures_to_finish": timing(
            [stamp_ns(o["end"]) - stamp_ns(o["source_start"]) for o in r]
        ),
        "reader_host": timing([stamp_ns(o["end"]) - stamp_ns(o["start"]) for o in r]),
        "reader_cuda": timing(
            [stamp_ns(e["cuda_ms"]) for row in rows for e in row["timings"]["reader"]]
        ),
        "qwen_first_goal": timing(
            [stamp_ns(x["published"][0][0]) - stamp_ns(x["start"]) for x in q]
        ),
        "qwen_full": timing([stamp_ns(x["end"]) - stamp_ns(x["start"]) for x in q]),
        "fresh_finish_to_publish": timing(
            [stamp_ns(p["published_at"]) - stamp_ns(o["end"]) for o, p in fresh]
        ),
        "source_to_fresh_publish": timing(
            [
                stamp_ns(p["published_at"]) - stamp_ns(o["source_start"])
                for o, p in fresh
            ]
        ),
        "entry_to_start": timing(
            [stamp_ns(o["start"]) - stamp_ns(o["entry"]) for o in r]
        ),
        "strict": sum(e["strict"] is not None for e in events),
        "visible": sum(e["visible"] is not None for e in events),
        **{
            kind + "_published": timing([e[kind + "_publish_ns"] for e in events])
            for kind in ("strict", "visible")
        },
        **{
            kind + "_publish_miss": dict(
                Counter(
                    e[kind + "_publish_miss"]
                    for e in events
                    if e[kind + "_publish_miss"]
                )
            )
            for kind in ("strict", "visible")
        },
        "exposure_p50_p95_ms": percentiles([e["exposure_ns"] / 1e6 for e in events]),
    }


def describe(group):
    return {
        "pairs": len(group),
        "both_busy": sum(p["both_busy"] for p in group),
        "maximum_absolute_gap_ns": max((abs(p["gap_ns"]) for p in group), default=None),
        **{key: tally(group, key) for key in LABELS},
        "by_seed": {
            str(seed): tally(
                [p for p in group if p["seed"] == seed], "strict_published"
            )
            for seed in sorted({p["seed"] for p in group})
        },
    }


def paired(m, rows, events):
    lookup = {(e["run"], e["index"]): e for e in events}
    items = list(pairs(m, rows, events))
    for item in items:
        sides = [lookup[(run, item["index"])] for run in item["runs"]]
        for side, span in zip(sides, item["exposure_ns"], strict=True):
            require(side["exposure_ns"] == span, "exposure changed")
        for key in LABELS:
            item[key] = [side[key] is not None for side in sides]
        require(item.pop("pixel") == item["visible"], "crossing count")
    result = {}
    for duration in [40, 75]:
        full = [p for p in items if p["nominal_ms"] == duration]
        require(len(full) == 48, "missing pairs")
        result[str(duration)] = {
            "all": describe(full),
            "matched": describe([p for p in full if p["included"]]),
            "excluded": describe([p for p in full if not p["included"]]),
        }
    return result, items


def analyze(meta, rows, prior, pixels):
    trials = check_schedule(meta, rows)
    images_by_state(trials, pixels)
    events = []
    uncertain = []
    known = {}
    for r in trials:
        sites = pixels[str(r["seed"])]
        states = {}
        for c in r["captures"]:
            key = c["rgb"]
            if sites[key]["state"] is None:
                uncertain.append([r["run"], c["seq"]])
            # Preserve the legacy one-site, closest-template label even if
            # the independent two-site rule cannot establish high confidence.
            normal, swapped = sites[key]["site_l1_sums"][0]
            states[key] = int(swapped < normal)
            require(
                known.setdefault(key, states[key]) == states[key], "image changed state"
            )
        baseline = recheck(r, states)
        rebuilt = endpoints(r, {k: {"state": v} for k, v in states.items()})
        for a, b in zip(baseline, rebuilt, strict=True):
            require(
                all(typed_equal(a[k], b[k]) for k in (*LABELS, "run", "index")),
                "published window changed",
            )
            if r["run"] != "warm-pulse":
                events.append({**a, **b})
    require(
        typed_equal(
            prior["events"],
            [
                {k: e[k] for k in a}
                for a, e in zip(prior["events"], events, strict=True)
            ],
        ),
        "native score mismatch",
    )
    stats = {}
    for arm in ("paced", "priority"):
        for ms in (40, 75):
            label = f"{arm}-{ms}"
            subset = [
                row for row in rows if row["mode"] == arm and row["duration_ms"] == ms
            ]
            runs = {r["run"] for r in subset}
            group = [e for e in events if e["run"] in runs]
            stats[label] = {**counts(subset), **performance(subset, group)}
            require(
                len(subset) == 6
                and len(group) == 48
                and all(
                    stats[label][key]["n"] == prior["summary"][label][key]
                    for key in ("strict_published", "visible_published")
                ),
                "mismatched arm",
            )
    groups, items = paired(meta["manifest"], rows, events)
    return {
        "protocol": PROTOCOL,
        "schema": "openskydive.passive-publication-study.v1",
        "orientation": ["paced", "priority"],
        "maximum_gap_ns": MAX_GAP_NS,
        "formal": counts(rows),
        "warmup": counts(meta["warmup_trials"]),
        "per_arm": stats,
        "pairs": groups,
        "two_site_inconclusive": uncertain,
        "pixels": pixels,
        "windows": items,
        "events": events,
    }


def check_local(name):
    folder = run_path(name)
    exit_status = load(run_path("trace-raw-" + name) / "exit.json")
    require(
        exit_status["exit"] == 0
        and type(exit_status["exit"]) is int
        and exit_status["sole_admitted_device"] is True
        and exit_status["physical_uuid_pinned"] is True,
        "failed or unscoped process",
    )
    paths = [
        "manifest",
        "warmup",
        "warm-pulse",
        "pulse",
        *(r["run"] for r in load(folder / "manifest.json")["order"]),
    ]
    require(
        exit_status["files"]
        == {p + ".json": digest(folder / (p + ".json")) for p in paths},
        "original file identity changed",
    )
    meta, rows, result = gather(folder)
    require(
        all(typed_equal(meta["manifest"][key], v) for key, v in identify().items()),
        "local model, weights, packages or released audit changed",
    )
    return meta, rows, result


def report(name, *, local=False, create=False):
    run_path(name)
    path = ARCHIVE / (name + "-publication.json")
    raw = ARCHIVE / (name + ".jsonl.gz")
    if name == "pulse03":
        require(
            all(
                digest(ARCHIVE / (name + suffix)) == pin
                for suffix, pin in PINS.items()
                if not (create and suffix == "-publication.json")
            ),
            "changed pulse03 evidence",
        )
    meta, rows, prior = archived(name)
    if create or local:
        require(
            typed_equal(list(check_local(name)), [meta, rows, prior]),
            "private and public logs differ",
        )
        pixels = check_images(meta["warmup_trials"] + rows, run_path(name))
    else:
        pixels = load(path)["pixels"]
    result = {"archive_sha256": digest(raw), **analyze(meta, rows, prior, pixels)}
    if create:
        write(path, result)
        if name == "pulse03":
            require(
                digest(path) == PINS["-publication.json"],
                "original publication report differs",
            )
    require(typed_equal(result, load(path)), "publication report changed")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name")
    p.add_argument(
        "--local",
        action="store_true",
        help="Also verify the original PNGs, logs and process receipt",
    )
    p.add_argument(
        "--create",
        action="store_true",
        help="Create new report from original files with exclusive write",
    )
    a = p.parse_args()
    result = report(a.name, local=a.local, create=a.create)
    print(
        json.dumps(
            {
                "counts": result["formal"],
                "ambiguous": len(result["two_site_inconclusive"]),
                "strict_published": {
                    ms: g["all"]["strict_published"]
                    for ms, g in result["pairs"].items()
                },
            },
            ensure_ascii=False,
            indent=2,
        )
    )
