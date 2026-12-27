"""Check every route01 row and table using independent lookups and Decimal clocks.

No imports from the producing code. The only project dependency is lookup.py.
This program never creates or updates an archive.
"""

import argparse
import gzip
import json
from collections import Counter
from decimal import Decimal
from hashlib import sha256
from io import BytesIO
from pathlib import Path

from .lookup import RULES, equal, insist, reconstruct

RESEARCH = Path(__file__).resolve().parents[2] / "research"
ONLINE = RESEARCH / "online"
SOURCES = {
    "reader-page": "8ab7abd53565174033b478ae4c2422c1576959c2ffe452b0ffc9788ae4dd9cd7",
    "capture-demand": "c4e84e32489c4279901f507d13cfbcbd2f1276eb1d96c318d7b173080e0f445a",
}
PROTOCOL = {
    "CHECK_ROUTING_PROTOCOL.md": "a56226e6157bcf2eef84d5f522c0ed8a17d4bdccd4f5143676c8ba7e4274728b",
    "CHECK_ROUTING_PROTOCOL.en.md": "64fd1c2884fa17694fd177eff55643d90ac7a77fe7449de69ddf4d48e4fea086",
}
CATEGORIES = ("check", "risk", "idle", "read", "early", "closed", "tie")
TYPES = ("open", "page", "save")


def elapsed(values):
    times = list(values)
    samples = sorted(Decimal(t) / 1_000_000 for t in times if t is not None)
    insist(not samples or samples[0] >= 0, "negative elapsed time")

    def quantile(p):
        if not samples:
            return None
        z = (len(samples) - 1) * Decimal(p)
        left = int(z)
        base = samples[left]
        if z == left:
            return base
        return base + (z - left) * (samples[left + 1] - base)

    return {
        "n": len(times),
        "measured": len(samples),
        "under_30_ms": sum(t < 30 for t in samples),
        "p50_ms": quantile("0.50"),
        "p95_ms": quantile("0.95"),
    }


def inventory(pairs):
    result = Counter(flag for _, frame in pairs for flag in frame["flags"])
    flags = (
        "forward cache no_observation changed published live discarded rejected "
        "check_source initial_source source changed_source"
    )
    counts = {key: result[key] for key in flags.split()}
    counts["n"] = len(pairs)
    for kind, field, other in (
        ("source", "source_call", "later"),
        ("rejection", "rejected_by", "other"),
    ):
        links = [(m["call"], f[field]) for m, f in pairs if f[field] is not None]
        insist(all(a is None or a <= b for a, b in links), "use before mark")
        counts["unassigned_" + kind] = sum(a is None for a, _ in links)
        counts["same_" + kind] = sum(a == b for a, b in links)
        counts[other + "_" + kind] = sum(a is not None and a < b for a, b in links)
    changed = [f for _, f in pairs if "changed" in f["flags"]]
    counts["changed_unencoded"] = sum(f["entry"] is None for f in changed)
    counts["changed_unread"] = sum(f["source_call"] is None for f in changed)
    return counts


def by_stage(rows):
    items = [(row, f) for row in rows for f in row["frames"]]
    captures = [(f["T"], f) for _, f in items]
    entries = [(f["E"], f) for _, f in items if f["E"]]
    # Start at the final ID and follow its actual incoming entry.
    finals = [
        (s["frames"][f["entry"] - 1]["E"], f)
        for s, f in items
        if f["entry"] is not None
    ]
    equal(len(entries), len(finals), "one output per entry")
    cohorts = {"T": captures, "E": entries, "final": finals}
    groups = {
        key: {
            c: inventory([(m, f) for m, f in pairs if m["category"] == c])
            for c in CATEGORIES
        }
        for key, pairs in cohorts.items()
    }
    swapped = {
        "entry": inventory([(m, f) for m, f in entries if f["encoded"] != f["seq"]]),
        "final": inventory([(m, f) for m, f in finals if f["entry"] != f["seq"]]),
    }
    conditions = {}
    for rule in RULES:
        stage, mode = rule.split("/")
        accepted = ["risk"] if mode == "risk" else ["check", "risk"]
        conditions[rule] = inventory(
            [(m, f) for m, f in cohorts[stage] if m["category"] in accepted]
        )
    return {
        "classes": groups,
        "conditions": conditions,
        "replaced": swapped,
        "total": inventory(captures),
    }


def blocked(rows):
    separated = []
    for row in rows:
        for i in range(len(row["calls"])):
            series = [r for r in row["rejects"] if r["call"] == i]
            if series:
                separated.append(series)
    items = [r for series in separated for r in series]
    equal(sum(len(s["rejects"]) for s in rows), len(items), "refusals")
    conditions = {}
    for rule in RULES:
        per_read = [[r["outcome"][rule] == "hit" for r in group] for group in separated]
        hits = sum(sum(v) for v in per_read)
        conditions[rule] = {
            "outcomes": dict(Counter(r["outcome"][rule] for r in items)),
            "hits": hits,
            "misses": len(items) - hits,
            "calls_with_hit": sum(map(any, per_read)),
            "calls_all_hit": sum(map(all, per_read)),
            "mark_to_rejection": elapsed(r["mark_to_rejection"][rule] for r in items),
        }

    def compare(x, y):
        if x is None:
            return "missing"
        return ("earlier", "equal", "later")[1 + (x > y) - (x < y)]

    joint = {}
    for name in ("all", "risk"):
        keys = ("T/" + name, "E/" + name)
        joint[name] = dict(
            Counter(":".join(r["outcome"][k] for k in keys) for r in items)
        )
    return {
        "n": len(items),
        "calls": len(separated),
        "multiple": sum(len(x) >= 2 for x in separated),
        "conditions": conditions,
        "joint": joint,
        "next": {
            k: dict(Counter(compare(r[k], r["at"]) for r in items))
            for k in ("next_start", "next_end")
        },
        "to_read": elapsed(r["to_read"] for r in items),
    }


def checks(pairs):
    cases = [x for _, x in pairs]
    linked = [r for s, c in pairs for r in s["rejects"] if r["call"] == c["call"]]
    result = {
        "n": len(cases),
        "before_entry": sum(bool(x["available_before"]) for x in cases),
        "at_entry": sum(bool(x["at_entry"]) for x in cases),
        "later_during_call": sum(x["later_during_call"] for x in cases),
        "later_missing": sum(x["first_later"] is None for x in cases),
        "later_after_exit": sum(
            x["first_later"] is not None and not x["later_during_call"] for x in cases
        ),
        "first_supplied": sum(x["source"] == x["first"] for x in cases),
        "later_supplied": sum(x["source"] == x["first_later"] for x in cases),
        "first_live_supplied": sum(x["source"] == x["first_live"] for x in cases),
        "skipped": sum(x["source"] - x["first"] for x in cases),
        "skipping": sum(x["source"] != x["first"] for x in cases),
        "publication_before_entry": sum(
            x["publication"] < s["calls"][x["call"]]["start"] for s, x in pairs
        ),
        "with_rejection": sum(len(x["rejections"]) != 0 for x in cases),
        "rejections": len(linked),
        "hits": {k: sum(r["outcome"][k] == "hit" for r in linked) for k in RULES},
        "entry_to_read": elapsed(
            s["calls"][x["call"]]["end"] - s["calls"][x["call"]]["start"]
            for s, x in pairs
        ),
        "rejection_to_read": elapsed(r["to_read"] for r in linked),
    }
    for label, field in (
        ("first_frame", "first"),
        ("first_later_frame", "first_later"),
        ("read_frame", "source"),
    ):
        frames = [s["frames"][c[field] - 1] for s, c in pairs if c[field] is not None]
        result[label] = inventory([(f["T"], f) for f in frames])
    result["skipped_frames"] = inventory(
        [
            (f["T"], f)
            for s, c in pairs
            for f in s["frames"]
            if c["first"] <= f["seq"] < c["source"]
        ]
    )
    result["candidates"] = {}
    for rule in RULES:
        hits = []
        pending = 0
        for s, check in pairs:
            rd = s["calls"][check["call"]]
            # Recover active ownership from the interval, independently of the
            # marker's call number and the list of IDs attached to this check.
            selected = [
                (f[rule[0]], f)
                for f in s["frames"]
                if f[rule[0]]
                and rd["start"] < f[rule[0]]["at"] < rd["end"]
                and f[rule[0]]["category"]
                in (("risk", "check") if rule.endswith("/all") else ("risk",))
            ]
            equal(
                [f["seq"] for _, f in selected], check["marked"][rule], "pending images"
            )
            hits.extend(selected)
            pending += bool(selected)
        result["candidates"][rule] = {**inventory(hits), "calls": pending}
    return result


def actions(rows, kind):
    cases = [(s, a) for s in rows for a in s["actions"] if a["kind"] == kind]
    times = {}
    for start in ("sent", "issue"):
        for stop in ("read", "verdict", "publication"):
            k = f"{start}_to_{stop}"
            times[k] = elapsed(a["times"][k] for _, a in cases)
    reads = [(s, j, c) for s, a in cases for j, c in enumerate(a["checks"])]
    return {
        "n": len(cases),
        "without_check": sum(len(a["checks"]) == 0 for _, a in cases),
        "times": times,
        "initial": checks([(s, c) for s, j, c in reads if j == 0]),
        "after_wait": checks([(s, c) for s, j, c in reads if j > 0]),
    }


def navigations(rows):
    times = {
        name: []
        for name in (
            "to_capture_start",
            "to_capture_end",
            "to_prediction",
            "to_publication",
            "to_read",
            "first_issue",
            "to_open_issue",
            "to_open_return",
            "accept",
            "to_first_proposal",
            "to_ready",
            "to_end",
            "revision_to_first_issue",
            "revision_to_accept",
        )
    }
    kinds = {"none": 0, "revision": 0, "displacement": 0}
    for s in rows:
        for q in s["queries"]:
            kinds[q["reread"]] += 1
            read = s["calls"][q["call"]]
            source = s["frames"][read["seq"] - 1]
            first, opened = (
                s["actions"][k] for k in (q["actions"][0], q["actions"][-1])
            )
            accept = opened["checks"][-1]["at"]
            for k, stamp in (
                ("to_capture_start", source["start"]),
                ("to_capture_end", source["T"]["at"]),
                ("to_prediction", source["observation"]["end"]),
                ("to_publication", source["observation"]["published_at"]),
                ("to_read", read["end"]),
                ("first_issue", first["issue"]),
                ("to_open_issue", opened["issue"]),
                ("to_open_return", opened["sent"]),
                ("accept", accept),
                ("to_first_proposal", q["first_proposal"]),
                ("to_ready", q["ready"]),
                ("to_end", q["end"]),
            ):
                times[k].append(stamp - q["start"])
            if q["reread"] == "revision":
                times["revision_to_first_issue"].append(first["issue"] - q["revision"])
                times["revision_to_accept"].append(accept - q["revision"])
    return {"rereads": kinds, **{k: elapsed(v) for k, v in times.items()}}


def table(rows):
    return {
        "sessions": len(rows),
        **by_stage(rows),
        "rejections": blocked(rows),
        "actions": {k: actions(rows, k) for k in TYPES},
        "queries": navigations(rows),
    }


def aggregate(rows):
    tables, main = {}, {}
    for arm, n in (("H", 354), ("P4", 365)):
        selected = [r for r in rows if r["arm"] == arm]
        group = {"all": table(selected)}
        for name, keys in (
            ("wave", (1, 2)),
            ("session", (0, 1)),
            ("layout", range(416332, 416338)),
        ):
            group[name] = {
                str(k): table([s for s in selected if s[name] == k]) for k in keys
            }
        tables[arm] = group
        counts = group["all"]
        original = counts["total"]
        equal(n, original["rejected"], "reject denominator")
        equal(1307 if arm == "H" else 1310, original["check_source"], "checks")
        equal(528, original["initial_source"], "initial reads")
        equal(0, counts["queries"]["accept"]["under_30_ms"], "timely acceptance")
        equal(
            135 if arm == "H" else 156, counts["queries"]["first_issue"]["under_30_ms"]
        )
        equal(
            {"none": 480, "revision": 24, "displacement": 24},
            counts["queries"]["rereads"],
        )
        # Independent pins from CAPTURE_DEMAND_TABLES, table 9, on the original clocks.
        for name, h, p4 in (
            (
                "to_capture_start",
                ("4.5654", "15.895955", 527),
                ("8.25005", "12.08402", 525),
            ),
            (
                "to_capture_end",
                ("19.20265", "31.03271", 495),
                ("24.0033", "29.747105", 508),
            ),
            (
                "to_prediction",
                ("30.38005", "42.17435", 223),
                ("30.14575", "36.27742", 242),
            ),
            (
                "to_publication",
                ("30.40595", "42.19924", 217),
                ("30.1663", "36.308315", 240),
            ),
            ("to_read", ("30.432", "42.223965", 211), ("30.1886", "36.346365", 237)),
            (
                "first_issue",
                ("31.1472", "72.31287", 135),
                ("30.8957", "68.234145", 156),
            ),
            ("accept", ("94.29025", "176.19127", 0), ("88.42775", "169.73454", 0)),
            (
                "to_first_proposal",
                ("30.81945", "42.599945", 164),
                ("30.56275", "36.91479", 192),
            ),
            ("to_ready", ("31.1014", "72.25425", 139), ("30.86305", "68.181575", 158)),
            (
                "to_open_issue",
                ("36.4641", "107.39997", 81),
                ("35.2508", "108.123945", 96),
            ),
            (
                "to_open_return",
                ("57.79475", "135.27561", 0),
                ("58.4711", "140.541375", 0),
            ),
            ("to_end", ("94.2961", "176.20059", 0), ("88.437", "169.74144", 0)),
            (
                "revision_to_first_issue",
                ("31.18525", "39.000795", 8),
                ("30.58185", "36.6892", 8),
            ),
            (
                "revision_to_accept",
                ("79.915", "149.32922", 0),
                ("80.13615", "121.48906", 0),
            ),
        ):
            a, b, early = h if arm == "H" else p4
            number = 24 if name.startswith("revision_") else 528
            equal(
                {
                    "n": number,
                    "measured": number,
                    "p50_ms": Decimal(a),
                    "p95_ms": Decimal(b),
                    "under_30_ms": early,
                },
                counts["queries"][name],
                arm + "." + name,
            )
        outcomes = counts["rejections"]["conditions"]["E/risk"]["outcomes"]
        main[arm] = {
            "marks": counts["classes"]["E"]["risk"]["n"],
            "hits": outcomes.get("hit", 0),
            "cross_call": outcomes.get("different_call", 0),
            "rejections": n,
            "passes": outcomes == {"hit": n},
        }
    return {
        "arms": tables,
        "primary": main,
        "consider_separate_design": main["H"]["passes"] and main["P4"]["passes"],
    }


def records(path, pin=None):
    data = path.read_bytes()
    if pin is not None:
        equal(pin, sha256(data).hexdigest(), path.name)
    with gzip.open(BytesIO(data), "rb") as stream:
        for line in stream:
            yield json.loads(line, parse_float=Decimal)


def originals():
    streams = [records(ONLINE / f"{k}.jsonl.gz", v) for k, v in SOURCES.items()]
    page, demand = streams
    equal("openskydive.reader_page.v1", next(page)["format"])
    header = next(demand)
    equal("openskydive.capture_demand.v1", header["format"])
    equal(SOURCES["reader-page"], header["source_sha256"])
    for i in range(24):
        batch = next(page)
        name = f"rpage{i + 1:02d}"
        j = min(i, 23 - i)
        arm = "H" if j in (0, 3, 5, 6, 8, 11) else "P4"
        manifest = batch["meta"]["manifest"]
        pin = manifest["reader_partition"]
        wave, offset = i // 12 + 1, 17 + j // 2
        equal(
            [name, arm, wave, offset],
            [pin["batch"], pin["arm"], pin["wave"], manifest["offset"]],
        )
        equal(name, batch["name"])
        equal(0, batch["process"]["exit"]["status"])
        for side in (0, 1):
            old, raw = next(demand), next(page)
            run = f"s{offset * 2 + (offset + side) % 2:03d}"
            identity = {
                "batch": name,
                "wave": wave,
                "session": side,
                "layout": 416315 + offset,
                "arm": arm,
                "run": run,
            }
            equal(identity, {k: old[k] for k in identity}, "identity")
            equal(run, raw["run"])
            equal(identity["layout"], raw["schedule"]["seed"])
            equal(manifest["order"][side], raw["schedule"])
            equal(22, len(raw["queries"]))
            yield identity, raw, old
        next(page)  # Original CPU reference block; no numerical model replay here.
    for stream in streams:
        insist(next(stream, None) is None, "unexpected trailing rows")


def verify(path):
    for name, digest in PROTOCOL.items():
        equal(digest, sha256((RESEARCH / name).read_bytes()).hexdigest(), name)
    actual = records(path)
    head = next(actual)
    rows = []
    for (identity, raw, old), item in zip(originals(), actual, strict=True):
        key = f"{identity['batch']}/{identity['run']}"
        try:
            row = reconstruct(identity, raw, old)
            equal(row, item, key)
        except Exception as exc:
            raise ValueError(f"{key}: {exc}") from exc
        rows.append(row)
    totals = [
        len(rows),
        sum(len(s["frames"]) for s in rows),
        sum("forward" in f["flags"] for s in rows for f in s["frames"]),
        sum(len(s["calls"]) for s in rows),
        sum(len(s["rejects"]) for s in rows),
        sum(len(a["checks"]) for s in rows for a in s["actions"]),
        sum(len(s["queries"]) for s in rows),
    ]
    equal([48, 13875, 11647, 4921, 719, 2617, 1056], totals, "denominators")
    equal(
        {
            "format": "openskydive.check_routing.v1",
            "clock": "original_session_ns",
            "page_sha256": SOURCES["reader-page"],
            "demand_sha256": SOURCES["capture-demand"],
            "upstream": "bd1917488875601b5cb7cb8591e82340c0d2e282",
            "protocol": "198dda51126779d119c0a46ce33f9b10f73179f9",
            "docs": PROTOCOL,
            "primary_condition": "E/risk",
            "conditions": list(RULES),
            **aggregate(rows),
        },
        head,
        "report",
    )
    print("checked totals", totals)
    print(
        "48 sessions, 22 strata, all markers, associations and Decimal clocks checked"
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "path", type=Path, nargs="?", default=ONLINE / "check-routing.jsonl.gz"
    )
    verify(cli.parse_args().path)
