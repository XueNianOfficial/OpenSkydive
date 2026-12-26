"""Count recorded graph API rows independently of attributed child kernels.

Keep this optional second pass separate from the frozen SQLite importer. A
runtime and a driver row are distinct API records, even if they describe one
hardware launch. Lack of an attributable child does not establish record loss.
"""

import argparse
import json
import sqlite3
from collections import Counter
from contextlib import closing

from ..duplex import nsys_overlap as bridge
from ..paired.evidence import require, run_path
from .proof import snapshot


def _successful(db, tables, strings, capture, lo, hi):
    """Include rows missing a correlation ID: they cannot join to a child."""
    require({bridge.RUNTIME, bridge.DRIVER} & tables, "missing CUDA API tables")
    fields = ("start", "end", "globalTid", "correlationId", "nameId", "returnValue")
    for table in (bridge.RUNTIME, bridge.DRIVER):
        if table not in tables:
            continue
        for start, end, tid, corr, key, result in bridge.rows(
            db, tables, table, fields
        ):
            if bridge.serialized_process(tid) != capture["global_pid"]:
                continue
            require(type(key) is int and key in strings, "unknown target API name")
            if not bridge.GRAPH_LAUNCH.fullmatch(strings[key]):
                continue
            require(bridge.interval(start, end), "unbounded graph launch API")
            if end <= lo or hi <= start:
                continue
            require(lo <= start < end <= hi, "graph launch API crosses the window")
            require(type(result) is int, "unknown graph launch API result")
            if result == 0:
                yield corr


def launch_census(raw, meta, *, replay_grids=False):
    """Run the existing importer first. Return only aggregate diagnostic counts."""
    report = bridge.audit_sqlite(raw, meta, replay_grids=replay_grids)
    capture = meta["capture"]
    with closing(sqlite3.connect(":memory:")) as db:
        db.deserialize(raw)
        db.execute("PRAGMA trusted_schema=OFF")
        db.execute("PRAGMA query_only=ON")
        tables = bridge.tables(db)
        strings = bridge.text_strings(db, tables)
        windows, stages, malformed = bridge.nvtx_ranges(db, tables, capture, strings)
        require(len(windows) == 1 and not malformed, "invalid NVTX inventory")
        lo, hi = windows[0]
        by_corr = bridge.api_records(db, tables, capture, strings)
        apis = list(_successful(db, tables, strings, capture, lo, hi))
        children = set()
        attributed = set()
        fields = (
            "start",
            "end",
            "globalPid",
            "deviceId",
            "correlationId",
            "graphNodeId",
        )
        for a, b, pid, device, corr, node in bridge.rows(
            db, tables, bridge.KERNEL, fields
        ):
            if (
                not node
                or not bridge.interval(a, b)
                or b <= lo
                or hi <= a
                or bridge.scope_of(pid, device, capture) != "included"
                or type(corr) is not int
                or corr <= 0
            ):
                continue
            children.add(corr)
            role, _ = bridge.stage_for(capture, by_corr, stages, corr, node, a, lo, hi)
            if role is not None:
                attributed.add(corr)
        unmatched = Counter()
        for corr in apis:
            if type(corr) is not int or corr <= 0:
                unmatched["missing_correlation"] += 1
            elif len(by_corr[corr]) != 1:
                unmatched["ambiguous_correlation"] += 1
            elif corr not in children:
                unmatched["no_valid_child_in_scope"] += 1
            elif corr not in attributed:
                unmatched["unattributed_children"] += 1
        require(
            len(apis) == len(attributed) + unmatched.total(),
            "API and child counts disagree",
        )
        if replay_grids:
            identity = report["record_counts"]["replay_grid_identity"]
            require(
                identity["successful_replays"] == len(attributed),
                "attributed launch count differs from replay identity",
            )
    return {
        "successful_graph_api_rows": len(apis),
        "graph_launches_with_attributed_children": len(attributed),
        "successful_graph_api_rows_without_attributed_children": unmatched.total(),
        "unmatched_by_reason": dict(sorted(unmatched.items())),
    }


def local_study():
    """Recheck both historical snapshots against independent input pins."""
    from .study import DATABASE, REVIEW, check_study

    _, _, saved, _ = check_study()
    result = {}
    for name, pin in REVIEW.items():
        base = run_path("trace-raw-" + name)
        review = (base / "review.json").read_bytes()
        require(bridge.sha256(review) == pin, "review digest")
        meta = bridge.load(review.decode("utf-8-sig"))
        raw = snapshot(base / "report.sqlite")
        require(bridge.sha256(raw) == DATABASE[name], "database digest")
        measured = launch_census(raw, meta, replay_grids=meta["mode"] == "graph")
        expected = saved["profiles"][name]["occupancy"]
        require(
            measured["graph_launches_with_attributed_children"]
            == expected["graph_launches_with_attributed_children"]
            == len(saved["invocations"][name]["graph_children_per_launch"]),
            "historical child count changed",
        )
        result[name] = measured
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--local",
        required=True,
        action="store_true",
        help="Use the two private SQLite snapshots",
    )
    p.parse_args()
    print(json.dumps(local_study(), indent=2))
