"""Supplement to the frozen history tables: where was the first strict source
when the first actual proposal completed? Keep all changes in the denominator.
"""

import argparse
import json
from collections import defaultdict

from ..duplex.device_overlap_audit import typed_equal
from ..paired import ROOT
from ..paired.evidence import digest, load, require
from ..paired.exposure import stamp_ns
from ..transient.proposal_order import classify
from .history import frozen, inside, pulse05, pulse06
from .timeline import LIMIT

STATES = ("returned", "in_flight", "same_start", "later")


def state(start, end, t):
    """A launch tie gets its own bucket. A return tie is already available."""
    require(0 <= start <= end and t >= 0, "invalid source clock")
    if start == t:
        return "same_start"
    if start > t:
        return "later"
    return "returned" if end <= t else "in_flight"


def trace(row, sites, window, event):
    a, b = (stamp_ns(window[k]) for k in ("ack", "until"))
    stream = inside(row["subscription"]["wakes"], a, b)
    proposals = [q for q in stream if q["decision"]["kind"] != "missing"]
    chosen = event["strict_downstream"]["consumed"]
    actual = next(
        (q for q in proposals if classify(row, window, q, sites) == "strict"), None
    )
    if chosen is None:
        require(actual is None, "omitted strict delivery")
        return {"first_present": bool(proposals), "status": None}
    require(proposals, "missing actual proposal")
    first = proposals[0]
    t = stamp_ns(first["decision"]["at"])
    strict = actual
    require(
        strict is not None
        and strict["seq"] == chosen["seq"]
        and chosen["source"] == strict["source"]
        and type(chosen["source"]) is int
        and 0 < chosen["source"] <= strict["seq"] <= len(row["captures"])
        and stamp_ns(strict["decision"]["at"]) - a == chosen["ns"]
        and t - a <= chosen["ns"],
        "first strict delivery differs from original",
    )
    source = row["captures"][chosen["source"] - 1]
    start, end = (stamp_ns(source[k]) for k in ("start", "end"))
    require(
        source["seq"] == chosen["source"] and a <= start <= end <= a + chosen["ns"] < b,
        "first strict source mismatch",
    )
    return {
        "first_present": True,
        "status": state(start, end, t),
        "timely": chosen["ns"] < LIMIT,
        "first_itself": first is strict,
    }


def totals(rows):
    def split(samples):
        return {
            "n": len(samples),
            "first_itself": sum(r["first_itself"] for r in samples),
            "returned_and_first": sum(
                r["first_itself"] and r["status"] == "returned" for r in samples
            ),
            **{s: sum(r["status"] == s for r in samples) for s in STATES},
        }

    strict = [r for r in rows if r["status"]]
    return {
        "windows": len(rows),
        "no_proposal": sum(not r["first_present"] for r in rows),
        "no_strict": len(rows) - len(strict),
        "first_strict": split(strict),
        "under_30_ms": split([r for r in strict if r["timely"]]),
    }


def analyze():
    cells = defaultdict(list)
    result = {}
    for batch, module in (("pulse05", pulse05), ("pulse06", pulse06)):
        raw, report = module.paths()
        meta, rows = frozen(raw, module.RAW_PIN)
        require(digest(report) == module.REPORT_PIN, "unrecognized historical results")
        events = load(report)["events"]
        group = []
        for row in rows:
            if row["role"] != "C":
                continue
            name = row["run"]
            key = f"{batch}-{row.get('arm', row['mode'])}-{row['duration_ms']}"
            sites = meta["pixels"][str(row["seed"])]
            for i, (w, e) in enumerate(zip(row["windows"], events[name], strict=True)):
                require(e["run"] == name and e["index"] == i, "unpaired window")
                sample = trace(row, sites, w, e)
                group.append(sample)
                cells[key].append(sample)
        result[batch] = totals(group)
    return {
        "post_hoc": True,
        "combined": totals([x for v in cells.values() for x in v]),
        "studies": result,
        "groups": {k: totals(v) for k, v in sorted(cells.items())},
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    report = analyze()
    if args.verify:
        saved = load(ROOT / "research/capture/attribution.json")
        require(typed_equal(report, saved), "first source attribution mismatch")
        print(json.dumps(report["combined"], indent=2))
    else:
        print(json.dumps(report, indent=2))
