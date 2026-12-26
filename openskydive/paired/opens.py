"""Separate navigation dispatch from page changes, retries, and receipt checks."""

import argparse

from .archive import ARCHIVE, archived
from .audit import latency
from .evidence import load, require, write


def actions(rows):
    early = []
    early_open = []
    records = []
    for row in rows:
        ends = {q["version"]: q["end"] for q in row["decoding"]}
        opens = []
        risks = []
        for i, a in enumerate(row["actions"]):
            at = row["boundaries"][2 * i]["at"]
            if a["kind"] == "open":
                opens.append((a["version"], at))
            if at < ends[a["version"]]:
                risks.append(a["kind"])
        if risks:
            early.append(row["run"])
        if "open" in risks:
            early_open.append(row["run"])
        requests = row["requests"]
        new = next(
            (at - requests[-1]["submitted_at"] for v, at in opens if v > 1), None
        )
        records.append((opens[0][1] if opens else None, new))
    return {
        "trials": len(rows),
        "first_open_ms": latency(pair[0] for pair in records),
        "revision_to_first_open_ms": latency(pair[1] for pair in records),
        "dispatch_during_own_decode": len(early),
        "open_during_own_decode": len(early_open),
        "only_non_open_before_end": sorted(set(early) - set(early_open)),
    }


def report(name):
    _, rows, summary = archived(name)
    return {
        arm: actions([r for r in rows if r["mode"] == arm]) for arm in summary["arms"]
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ids", nargs="+")
    for name in p.parse_args().ids:
        result = report(name)
        path = ARCHIVE / f"{name}-opens.json"
        if path.exists():
            require(load(path) == result, "open statistics changed")
        else:
            write(path, result)
        for arm, v in result.items():
            print(
                name,
                arm,
                v["first_open_ms"],
                "early",
                v["open_during_own_decode"],
                "/",
                v["dispatch_during_own_decode"],
            )
