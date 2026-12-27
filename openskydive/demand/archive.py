"""Recompute the demand analysis from one pinned public archive, using only Python."""

import argparse
import gzip
import json
from decimal import Decimal
from hashlib import sha256
from io import BytesIO
from pathlib import Path

from . import evidence, queries, summary, timeline
from .timeline import ns, require

ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "research/online/reader-page.jsonl.gz"
OUTPUT = ROOT / "research/online/capture-demand.jsonl.gz"
ORIGINAL = "7f50eb9832deb067872645bfc5d7372cb3ab0be2"
ARCHIVE = "8ab7abd53565174033b478ae4c2422c1576959c2ffe452b0ffc9788ae4dd9cd7"
PROTOCOL = "aad0b73ce327b54d72e277f3b7f1c125292061b3"
DOCS = {
    "CAPTURE_DEMAND_PROTOCOL.md": "26f6ca72158747b18468664175df02cd3f842ee746382d3c483513cc84510a1d",
    "CAPTURE_DEMAND_PROTOCOL.en.md": "17c263f69c43ad9fbcf087889426724ec7397baefec230a7f898b0d9cec1ad32",
}
FORMAT = "openskydive.capture_demand.v1"
# P50, P95 and strict <30 ms counts, in the units and order of READER_PAGE.
# No rounding is needed: original marks on this host are multiples of 100 ns.
ORIGINAL_CLOCKS = {
    "wait": ((4.5654, 15.895955, 527), (8.25005, 12.08402, 525)),
    "query_to_capture_end": ((19.20265, 31.03271, 495), (24.0033, 29.747105, 508)),
    "query_to_prediction": ((30.38005, 42.17435, 223), (30.14575, 36.27742, 242)),
    "query_to_publication": ((30.40595, 42.19924, 217), (30.1663, 36.308315, 240)),
    "query_to_read": ((30.432, 42.223965, 211), (30.1886, 36.346365, 237)),
    "query_to_proposal": ((30.81945, 42.599945, 164), (30.56275, 36.91479, 192)),
    "query_to_ready": ((31.1014, 72.25425, 139), (30.86305, 68.181575, 158)),
    "query_to_first_issue": ((31.1472, 72.31287, 135), (30.8957, 68.234145, 156)),
    "query_to_open_issue": ((36.4641, 107.39997, 81), (35.2508, 108.123945, 96)),
    "query_to_open_return": ((57.79475, 135.27561, 0), (58.4711, 140.541375, 0)),
    "query_to_accept": ((94.29025, 176.19127, 0), (88.42775, 169.73454, 0)),
    "query_to_end": ((94.2961, 176.20059, 0), (88.437, 169.74144, 0)),
    "revision_to_first_issue": ((31.18525, 39.000795, 8), (30.58185, 36.6892, 8)),
    "revision_to_accept": ((79.915, 149.32922, 0), (80.13615, 121.48906, 0)),
}


def source_check():
    for name, expected in DOCS.items():
        text = (ROOT / "research" / name).read_bytes()
        require(sha256(text).hexdigest() == expected, f"changed protocol: {name}")


def design():
    first = []
    for offset in range(17, 23):
        arms = ("H", "P4") if offset in (17, 20, 21) else ("P4", "H")
        first.extend((offset, arm) for arm in arms)
    for i, (offset, arm) in enumerate([*first, *reversed(first)]):
        yield f"rpage{i + 1:02d}", 1 + i // 12, offset, arm


def read(path=INPUT):
    """Verify the file before decompressing; never open the old collection folders."""
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == ARCHIVE, "different compressed Reader page file")
    with gzip.GzipFile(fileobj=BytesIO(raw)) as source:

        def record():
            return json.loads(next(source), parse_float=Decimal)

        head = record()
        require(
            head["format"] == "openskydive.reader_page.v1" and len(head["waves"]) == 2,
            "wrong Reader page header",
        )
        for name, wave, off, arm in design():
            batch = record()
            manifest = batch["meta"]["manifest"]
            treatment = manifest["reader_partition"]
            require(
                batch["name"] == treatment["batch"] == name
                and treatment["arm"] == arm
                and treatment["wave"] == wave
                and manifest["offset"] == off
                and len(manifest["order"]) == 2
                and manifest["pairs"] == 1
                and manifest["close_in_reader"] is False
                and manifest["comparison"] is True
                and type(batch["process"]["exit"]["status"]) is int
                and batch["process"]["exit"]["status"] == 0,
                f"unbound Reader batch: {name}",
            )
            for side, schedule in enumerate(manifest["order"]):
                row = record()
                run = f"s{2 * off + ((off + side) % 2):03d}"
                require(
                    row["run"] == schedule["run"] == run
                    and row["schedule"] == schedule
                    and schedule["seed"] == 416315 + off
                    and row["mode"] == "paced"
                    and len(row["queries"]) == 22
                    and len(schedule["jobs"]) == 11,
                    f"wrong session: {name}/{run}",
                )
                identity = {
                    "batch": name,
                    "wave": wave,
                    "layout": schedule["seed"],
                    "session": side,
                    "run": run,
                    "arm": arm,
                }
                yield identity, row
            record()  # The old numerical reference was verified at release.
        require(not source.read(1), "trailing Reader page records")


def analyze(identity, row):
    # Freeze every mark before inspecting source assignments or navigation outcomes.
    fixed = timeline.windows(row)
    sites = evidence.roles(row)
    obs, spans = evidence.observations(row)
    flags = evidence.flags(row, sites, obs, spans)
    windows = fixed["windows"]
    coverage = {
        k: summary.by_session(window, flags, sites) for k, window in windows.items()
    }
    for h in timeline.HORIZONS:
        main, superset = (windows[m + str(h)] for m in timeline.MODES)
        require(
            all(superset["marks"].get(i) == v for i, v in main["marks"].items())
            and main["covered_by"].keys() <= superset["covered_by"].keys()
            and main["union_ns"] <= superset["union_ns"],
            "mode nesting violated",
        )
    for mode in timeline.MODES:
        small, medium, large = (windows[mode + str(h)] for h in timeline.HORIZONS)
        require(
            small["marks"].keys() == medium["marks"].keys() == large["marks"].keys()
            and small["covered_by"].keys()
            <= medium["covered_by"].keys()
            <= large["covered_by"].keys()
            and small["union_ns"] <= medium["union_ns"] <= large["union_ns"],
            "duration nesting violated",
        )
    aligned = list(queries.align(row, windows, obs, spans))
    require(
        all(
            not q["flags"][small]["match"] or q["flags"][large]["match"]
            for q in aligned
            for small, large in (
                ("V8", "V12"),
                ("V12", "V16"),
                ("G8", "G12"),
                ("G12", "G16"),
                ("V8", "G8"),
                ("V12", "G12"),
                ("V16", "G16"),
            )
        ),
        "query match nesting violated",
    )
    return {
        **identity,
        "frames": [
            {
                "seq": f["seq"],
                "start": ns(f["start"]),
                "end": ns(f["end"]),
                "rgb": f["rgb"],
                "flags": [k for k, v in flags[f["seq"]].items() if v],
                "observation": observation(obs.get(f["seq"]), spans.get(f["seq"])),
            }
            for f in row["captures"]
        ],
        "total": evidence.counts(flags, flags),
        "calls": [
            {
                **{k: r[k] for k in ("seq", "source", "min_seq")},
                **{k: ns(r[k]) for k in ("start", "end", "after", "boundary")},
            }
            for r in row["reads"]
        ],
        "sites": sites,
        "actions": [
            {"kind": a["kind"], "issue": ns(a["issue"]), "sent": ns(a["sent"])}
            for a in row["actions"]
        ],
        "closing": ns(row["producer_end"]["closing_at"]),
        **fixed,
        "coverage": coverage,
        "queries": aligned,
    }


def observation(obs, span):
    if obs is None:
        return None
    return {
        **{k: obs[k] for k in ("source", "generation", "reason")},
        "signal_generation": obs.get("signal_generation"),
        "published_at": ns(obs["published_at"]) if "published_at" in obs else None,
        "start": ns(obs["start"]),
        "end": ns(obs["end"]),
        "reader": [ns(span["start"]), ns(span["end"])] if span else None,
    }


def baseline(stats):
    """Require agreement with previously published totals before reporting anything."""
    expected = {
        "frames": (7203, 6672),
        "published": (7178, 6648),
        "forward": (5967, 5680),
        "cache": (1211, 968),
        "no_observation": (25, 24),
        "delivered": (2459, 2462),
        "source": (2459, 2462),
        "check_source": (1307, 1310),
        "initial_source": (528, 528),
        "discarded": (0, 0),
        "live": (7178 - 3500, 6648 - 3185),
    }
    errors = []
    for j, arm in enumerate(summary.ARMS):
        record = stats["arms"][arm]
        for k, values in expected.items():
            if (actual := record["frames"][k]) != values[j]:
                errors.append((arm, k, actual, values[j]))
        total = record["queries"]["all"]
        for name, prior in ORIGINAL_CLOCKS.items():
            values = total["times"][name]
            actual = (
                values["p50_ms"],
                values["p95_ms"],
                values["under_30_ms"],
            )
            count = 24 if name.startswith("revision") else 528
            if values["measured"] != count or actual != prior[j]:
                errors.append((arm, name, values, prior[j]))
        comparisons = {
            "queries": (total["n"], 528),
            "original_correct": (total["correct"], 528),
            "original_first": (total["timely"], (135, 156)[j]),
            "cross": (total["cross"], (523, 527)[j]),
            "skipped": (total["skipped"], 0),
            "rejects": (record["rejects"], (354, 365)[j]),
            "calls": (sum(record["calls"].values()), (2459, 2462)[j]),
            "session_count": (record["sessions"], 24),
            "first_resume": (record["queries"]["resume"]["timely"], (77, 117)[j]),
            "first_switch": (record["queries"]["switch"]["timely"], (58, 39)[j]),
            "previous_median": (
                total["times"]["previous_return_to_query"]["p50_ms"],
                (11.956, 6.99315)[j],
            ),
            "read_roles": (
                record["calls"],
                {
                    "check": (1307, 1310)[j],
                    "displacement": 24,
                    "draft": 240,
                    "foreground": 264,
                    "initialization": 72,
                    "query": 528,
                    "revision": 24,
                },
            ),
        }
        for key, (actual, want) in comparisons.items():
            if actual != want:
                errors.append((arm, key, actual, want))
    prior = {"both": 47, "H_only": 88, "P4_only": 109, "neither": 284}
    if stats["paired"]["all"]["timely"] != prior:
        errors.append(("paired", "timely", stats["paired"]["all"]["timely"], prior))
    require(
        not errors,
        f"original checks disagree (arm, metric, observed, expected): {errors}",
    )


def study():
    source_check()
    rows = []
    for identity, raw in read():
        try:
            rows.append(analyze(identity, raw))
        except Exception as exc:
            raise ValueError(f"failed on {identity}: {exc}") from exc
    stats = summary.study(rows)
    baseline(stats)
    return {
        "format": FORMAT,
        "original": ORIGINAL,
        "source_sha256": ARCHIVE,
        "protocol": PROTOCOL,
        "docs": DOCS,
        "primary": summary.PRIMARY,
        "clock": "original_session_ns",
        **stats,
    }, rows


def encoded(record):
    return (
        json.dumps(
            record,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf8")
        + b"\n"
    )


def contents(head, rows):
    return b"".join(encoded(r) for r in (head, *rows))


def write_new(path, data):
    with (
        path.open("xb") as dest,
        gzip.GzipFile(fileobj=dest, filename="", mode="wb", mtime=0) as compressed,
    ):
        compressed.write(data)


def verify(path, data):
    require(gzip.decompress(path.read_bytes()) == data, "demand archive changed")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    options = cli.add_mutually_exclusive_group()
    options.add_argument("--output", type=Path, help="write an exclusive new archive")
    options.add_argument("--verify", type=Path, help="check an existing archive")
    args = cli.parse_args()
    report, rows = study()
    data = contents(report, rows)
    if args.output:
        write_new(args.output, data)
    verify(args.output or args.verify or OUTPUT, data)
    print("input", ARCHIVE)
    print("uncompressed", sha256(data).hexdigest(), len(data), "bytes")
    print("sessions", len(rows), "pairs", report["paired"]["all"]["n"])
    for arm, group in report["arms"].items():
        for label in summary.VARIANTS:
            matched = group["queries"]["all"][label]["match"]
            cov = group["coverage"][label]
            print(arm, label, matched, "matched", cov["marks"], "marks", cov["covered"])
    print("primary", report["paired"]["all"][summary.PRIMARY])


if __name__ == "__main__":
    main()
