"""Coarse, non-identifying occupancy counts. Never infer time from CUDA events."""

import sqlite3
from collections import Counter
from contextlib import closing
from itertools import pairwise

from ..duplex import nsys_overlap as bridge
from ..paired.evidence import require

N_BINS = 32
ROLES = ("reader", "qwen", "unassigned")


def sweep(lo, hi, kernels):
    """Count exact union lengths and overlap using an independent endpoint sweep.

    A bin holds four durations, not a sequence of kernels. Unknown-role kernels
    can coincide with either known role and never contribute to their overlap.
    """
    require(hi - lo >= N_BINS, "expected a measurable profiler window")
    bounds = [lo + i * (hi - lo) // N_BINS for i in range(N_BINS + 1)]
    events = {b: Counter() for b in bounds}
    for a, b, role in kernels:
        require(lo <= a < b <= hi and role in ROLES, "invalid sweep interval")
        events.setdefault(a, Counter())[role] += 1
        events.setdefault(b, Counter())[role] -= 1
    active = Counter()
    bins = [[0, 0, 0, 0] for _ in range(N_BINS)]
    index = 0
    for a, b in pairwise(sorted(events)):
        if a == bounds[index + 1]:
            index += 1
        active.update(events[a])
        present = [active[k] > 0 for k in ROLES]
        for j, yes in enumerate((*present, present[0] and present[1])):
            if yes:
                bins[index][j] += b - a
    return bins


def check_bins(bins, result):
    width = result["window_duration_ns"]
    require(type(width) is int and width >= N_BINS and len(bins) == N_BINS, "bin count")
    for i, row in enumerate(bins):
        span = ((i + 1) * width // N_BINS) - (i * width // N_BINS)
        require(
            len(row) == 4 and all(type(x) is int and 0 <= x <= span for x in row),
            "invalid kernel duration",
        )
        r, q, _, both = row
        require(max(0, r + q - span) <= both <= min(r, q), "impossible intersection")
    r, q, unknown, both = map(sum, zip(*bins, strict=True))
    observed = both if r and q else None
    require(
        r == result["reader_union_ns"]
        and q == result["qwen_union_ns"]
        and observed == result["observed_attributed_intersection_ns"]
        and bool(unknown) == bool(result["unattributed_in_scope_records"]),
        "kernel sweep differs from SQLite importer",
    )


def census(raw, capture, result):
    """Reuse the exact API attribution rules and independently integrate their intervals."""
    with closing(sqlite3.connect(":memory:")) as db:
        db.deserialize(raw)
        db.execute("PRAGMA trusted_schema=OFF")
        db.execute("PRAGMA query_only=ON")
        tables = bridge.tables(db)
        strings = bridge.text_strings(db, tables)
        windows, stages, malformed = bridge.nvtx_ranges(db, tables, capture, strings)
        require(len(windows) == 1 and not malformed, "inconsistent marker inventory")
        lo, hi = windows[0]
        apis = bridge.api_records(db, tables, capture, strings)
        calls = Counter()
        failures = Counter()
        kernels = []
        graph_launches = set()
        fields = (
            "start",
            "end",
            "globalPid",
            "deviceId",
            "correlationId",
            "graphNodeId",
        )
        for a, b, pid, device, corr, node, graph in bridge.rows(
            db, tables, bridge.KERNEL, fields, ("graphId",)
        ):
            if (
                not bridge.interval(a, b)
                or bridge.scope_of(pid, device, capture) != "included"
                or b <= lo
                or a >= hi
            ):
                continue
            if graph and not node:
                role, reason = None, "missing_graph_node"
            else:
                role, reason = bridge.stage_for(
                    capture, apis, stages, corr, node, a, lo, hi
                )
            if reason is not None:
                failures[reason] += 1
                role = "unassigned"
            elif node:
                graph_launches.add(corr)
            require(role in ROLES, "unexpected third model")
            kernels.append((max(lo, a), min(hi, b), role))
            calls[role] += 1
        require(dict(failures) == result["unknown_attribution"], "attribution census")
        bins = sweep(lo, hi, kernels)
        check_bins(bins, result)
        return {
            "kernel_counts": {k: calls[k] for k in ROLES},
            "graph_launches_with_attributed_children": len(graph_launches),
            "bin_fields_ns": [*ROLES, "reader_and_qwen"],
            "bins": bins,
        }
