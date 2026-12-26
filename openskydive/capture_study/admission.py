"""Verify the unscored snap attempts, including every cold gate transition.

Public rows contain only relative nanoseconds and two threshold comparisons.
Keep all other board values and the traceback on the original host.
"""

import argparse
import gzip
import json
from collections import Counter
from decimal import Decimal
from itertools import pairwise

from ..duplex.device_overlap_audit import typed_equal
from ..overlap.disclosure import strict_json
from ..overlap.proof import private
from ..paired import ROOT
from ..paired.evidence import digest, require, run_path
from ..transient.consumption_archive import numbers, stamp

BASE = ROOT / "research/capture"
RECEIPTS = {
    "snap01": "b35dc734ac8602ecf2114acad1b98010d088a6d179dd127770b934f814c76798",
    "snap02": "b49996f6eb723fb1546b588d9b0cd27a8957df50c2b943f20badaa9bb7206b3b",
    "snap03": "c7f68e3230c42ce237aeddb412706e3cb69d077ab59bc38c3fc8fe40af8bd4ac",
}
PROJECTIONS = {
    "admission.jsonl.gz": "22f6b02f850b081039c28549ec3643d20d662eb630dbc082d3f7066253fc767c",
    "snap03.admission.jsonl.gz": "33739415cc8a79e5e068a33729252c7bbb7cce1867c576a1ef9b92d1ae3e1cdf",
}
SECOND = 1_000_000_000


def project(samples):
    result = []
    for row in samples:
        require(
            type(row) is list and len(row) == 6 and numbers(row) and row[1] <= 100,
            "invalid original sample",
        )
        t = Decimal(str(row[0])) * SECOND
        require(t == int(t), "relative precision lost")
        result.append([int(t), row[1] > 15, row[3] < 20480])
    return result


def summarize(samples):
    """First threshold crossing in the samples, not a claim about the polling clock.

    A gap over three seconds also disqualifies the sample ending that gap.
    The original launch record independently identifies the admitted poll.
    """
    require(type(samples) is list and len(samples) >= 2, "missing samples")
    counts = Counter()
    first = admitted = None
    best = 0
    endpoints = None
    previous = None
    for i, row in enumerate(samples, 1):
        require(type(row) is list and len(row) == 3, "unexpected public sample")
        t, busy, short = row
        require(
            type(t) is int
            and t >= 0
            and (previous is None or t > previous)
            and type(busy) is type(short) is bool,
            "incorrect board time or threshold",
        )
        counts[busy, short] += 1
        if busy or short or (previous is not None and t - previous > 3 * SECOND):
            first = None
        else:
            if first is None:
                first = i
            span = t - samples[first - 1][0]
            if endpoints is None or span > best:
                best, endpoints = span, [first, i]
            if admitted is None and span >= 30 * SECOND and t < 180 * SECOND:
                admitted = i
        previous = t
    return {
        "within_limits": counts[False, False],
        "high_load_only": counts[True, False],
        "low_free_only": counts[False, True],
        "high_load_and_low_free": counts[True, True],
        "longest_eligible_seconds": best / SECOND,
        "longest_eligible_inclusive_sample_range": endpoints,
        "maximum_gap_seconds": max(y[0] - x[0] for x, y in pairwise(samples)) / SECOND,
        "first_eligible": admitted,
    }


def originals(name, receipt):
    folder = run_path(name)
    logs = ROOT / "artifacts/agent2-publication-checks"
    outer = logs / (name + "-outer.json")
    output = logs / (name + "-parent.log")
    require(
        digest(outer) == receipt["outer_sha256"]
        and digest(output) == receipt["log_sha256"]
        and output.read_text(encoding="utf8")
        .splitlines()[-1]
        .endswith(receipt["error"])
        and {p.name: digest(p) for p in folder.iterdir()} == receipt["files"],
        "changed failure artifacts",
    )
    launch = private(outer)
    manifest = private(folder / "manifest.json")
    t = private(folder / "telemetry.json")
    require(
        manifest["name"] == name
        and manifest["scope"] == receipt["scope"]
        and manifest["revision"] == receipt["revision"] == launch["revision"]
        and launch["outer_status"] == receipt["outer_status"]
        and launch["stdout_sha"] == receipt["log_sha256"]
        and launch["start"] == receipt["start_utc"]
        and launch["end"] == receipt["end_utc"]
        and stamp(launch["start"])
        <= stamp(t["start"])
        < stamp(t["end"])
        <= stamp(launch["end"])
        < stamp(launch["stop"])
        and not t["checks"]
        and t.get("active_ms") is None,
        "unrecognized launch or measurement",
    )
    if name == "snap01":
        require(
            private(folder / "admitted.json")
            == {"time": receipt["admitted_utc"], "at": receipt["admitted_at"]},
            "cold receipt",
        )
        tail = t["samples"][
            receipt["admitted_at"] - receipt["valid_tail_samples"] : receipt[
                "admitted_at"
            ]
        ]
        require(
            min(s[3] for s in tail) == receipt["valid_tail_min_free_mib"]
            and max(s[1] for s in tail) == receipt["valid_tail_max_gpu_percent"],
            "cold tail",
        )
    else:
        require(
            (stamp(t["end"]) - stamp(t["start"])).total_seconds()
            == receipt["telemetry_seconds"]
            >= 180,
            "wrong timeout",
        )
    return project(t["samples"])


def verify(*, local=False):
    saved = []
    for filename, sha in PROJECTIONS.items():
        path = BASE / filename
        require(digest(path) == sha, "unrecognized admission projection")
        with gzip.open(path, "rb") as f:
            saved.extend(strict_json(line) for line in f)
    result = {}
    for (name, pin), rows in zip(RECEIPTS.items(), saved, strict=True):
        path = BASE / (name + ".failure.json")
        require(digest(path) == pin, "changed failure receipt")
        receipt = private(path)
        require(
            receipt["name"] == name
            and receipt["outer_status"] == 1
            and receipt["scored"] is False
            and receipt["captures"] == receipt["segments"] == receipt["windows"] == 0
            and len(rows) == receipt["samples"],
            "unscored attempt mismatch",
        )
        if local:
            require(
                typed_equal(originals(name, receipt), rows),
                "different telemetry projection",
            )
        stats = summarize(rows)
        if name == "snap01":
            require(
                stats["first_eligible"] == receipt["admitted_at"],
                "unexpected cold transition",
            )
            stats = summarize(rows[: receipt["admitted_at"]])
            start, end = stats["longest_eligible_inclusive_sample_range"]
            require(
                stats["first_eligible"] == end == receipt["admitted_at"]
                and end - start + 1 == receipt["valid_tail_samples"]
                and stats["longest_eligible_seconds"] == receipt["valid_tail_seconds"],
                "changed snap01 admission",
            )
        else:
            require(
                receipt["status"] == "cold_timeout"
                and receipt["admitted_utc"] is None
                and stats["first_eligible"] is None
                and all(
                    typed_equal(receipt[k], v)
                    for k, v in stats.items()
                    if k != "first_eligible"
                ),
                f"changed {name} admission",
            )
        result[name] = stats
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--local", action="store_true")
    print(json.dumps(verify(**vars(cli.parse_args())), indent=2))
