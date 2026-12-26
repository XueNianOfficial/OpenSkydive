"""Audit an existing Nsight Systems SQLite export on CPU; no capture or CUDA."""
from __future__ import annotations

import argparse
import json
import re
import sqlite3
from pathlib import Path

from .device_overlap_audit import (
    audit_kernels,
    integer,
    intersection,
    load,
    measurement_id,
    merge,
    require,
    safe_input_error,
    sha256,
    size,
)
from .nvtx_roles import STAGE_LABELS, WINDOW_LABEL

FORMAT = "openskydive.nsys-overlap.v1"
CLOCK = "nsys-export-ns"
MAX_SQLITE_BYTES = 256 * 1024 * 1024  # short, bounded trace only
THREAD_BITS = (1 << 24) - 1
KERNEL = "CUPTI_ACTIVITY_KIND_KERNEL"
GRAPH = "CUPTI_ACTIVITY_KIND_GRAPH_TRACE"
RUNTIME = "CUPTI_ACTIVITY_KIND_RUNTIME"
DRIVER = "CUPTI_ACTIVITY_KIND_DRIVER"
# Match known CUDA API names, not arbitrary strings containing "Launch".
DIRECT_LAUNCH = re.compile(
    r"(?:(?:cuda|cu|__cuda)LaunchKernel(?:ExC|Ex)?|(?:cuda|cu)LaunchCooperativeKernel)"
    r"(?:_pt(?:ds|sz))?(?:_v[0-9]+)?"
)
GRAPH_LAUNCH = re.compile(r"(?:cuda|cu)GraphLaunch(?:_pt(?:ds|sz))?(?:_v[0-9]+)?")


def serialized_process(tid):
    return integer(tid, "serialized thread ID", 1) & ~THREAD_BITS


def flags(value, label):
    require(value is None or type(value) is bool, label)
    return value


def manifest(m, raw):
    require(type(m) is dict and m.get("format") == FORMAT, "unsupported manifest format")
    require(m["db_sha256"] == sha256(raw), "SQLite digest mismatch")
    measurement_id(m.get("run"), "run")
    measurement_id(m.get("mode"), "mode")
    require(m["evidence_kind"] in ("synthetic_fixture", "nsys_sqlite_export"), "evidence_kind")
    c = m["capture"]
    require(type(c) is dict and c.get("clock") == CLOCK,
            "measurement window uses non-export timestamps")
    pid = integer(c["global_pid"], "serialized PID", 1)
    require(pid & THREAD_BITS == 0, "global_pid must be serialized, not OS PID")
    integer(c["device_id"], "process-local device ordinal")
    integer(c["nvtx_domain_id"], "NVTX domain ID")
    for k in ("complete", "concurrent_kernel_activity", "graph_node_level",
              "warmup_drained", "call_cap_hit", "diagnostics_reviewed", "time_alignment_verified",
              "homogeneous_graph_launch_roles_verified"):
        flags(c[k], k)
    if c["lost_records"] is not None:
        integer(c["lost_records"], "lost records")
    return c


def tables(db):
    return {row[0] for row in db.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND sql NOT LIKE 'CREATE VIRTUAL TABLE%'"
    )}


def rows(db, present, table, required, optional=()):
    require(table in present, "missing table: " + table)
    columns = {r[1] for r in db.execute(f'PRAGMA table_info("{table}")')}
    missing = set(required) - columns
    require(not missing, f"{table}: missing columns {sorted(missing)}")
    selection = [f'"{key}"' if key in columns else f'NULL AS "{key}"'
                 for key in (*required, *optional)]
    return db.execute(f'SELECT {",".join(selection)} FROM "{table}"')


def text_strings(db, present):
    result = {}
    for key, value in rows(db, present, "StringIds", ("id", "value")):
        integer(key, "string ID")
        require(type(value) is str and key not in result, "bad or duplicate string table row")
        result[key] = value
    return result


def name_for(value, key, strings):
    require(value is None or type(value) is str, "non-text label")
    if key is not None:
        integer(key, "string reference")
    resolved = strings.get(key)
    # A dangling reference must not silently become a different positive tag.
    if key is not None and resolved is None:
        return None
    if value is not None and resolved is not None and value != resolved:
        return None
    return value if value is not None else resolved


def interval(a, b):
    # A missing/zero pair is not idle; CUPTI may lack timing on a record.
    return type(a) is int and type(b) is int and 0 <= a < b


def nvtx_ranges(db, present, c, strings):
    markers, stage, malformed = [], {}, 0
    if "NVTX_EVENTS" not in present:
        return markers, stage, 0
    fields = ("start", "end", "globalTid", "eventType", "domainId", "text", "textId")
    for a, b, tid, kind, domain, text, tid_string, end_tid in rows(
            db, present, "NVTX_EVENTS", fields, ("endGlobalTid",)):
        label = name_for(text, tid_string, strings)
        candidate = (text in STAGE_LABELS or text == WINDOW_LABEL
                     or strings.get(tid_string) in (*STAGE_LABELS, WINDOW_LABEL))
        if type(tid) is not int or tid <= 0:
            # Cannot prove whether a recognized label lacking origin is unrelated.
            malformed += int(candidate)
            continue
        if serialized_process(tid) != c["global_pid"]:
            continue
        if type(domain) is not int:
            malformed += int(candidate)
            continue
        if domain != c["nvtx_domain_id"]:
            continue
        if label not in (*STAGE_LABELS, WINDOW_LABEL):
            # String contradiction/unresolved push-pop label: can't be trusted.
            if label is None and (candidate or kind == 59 and (text is not None or tid_string is not None)):
                malformed += 1
            continue
        # Supported signal is closed, same-thread NVTX push-pop (not a mark or
        # cross-thread start/end range). A malformed role marker is a coverage gap.
        if kind != 59 or not interval(a, b) or end_tid not in (None, tid):
            malformed += 1
            continue
        if label == WINDOW_LABEL:
            markers.append((a, b))
        else:
            stage.setdefault(tid, []).append((a, b, STAGE_LABELS[label]))
    return markers, stage, malformed


def api_records(db, present, c, strings):
    by_corr = {}
    for table in (RUNTIME, DRIVER):
        if table not in present:
            continue
        fields = ("start", "end", "globalTid", "correlationId", "nameId", "returnValue")
        for a, b, tid, corr, name, result in rows(db, present, table, fields):
            if type(tid) is not int or tid <= 0 or serialized_process(tid) != c["global_pid"]:
                continue
            if type(corr) is int and corr > 0:
                by_corr.setdefault(corr, []).append((a, b, tid, strings.get(name), result))
    return by_corr


def scope_of(pid, device, c):
    # CUDA ordinals are process-local. Compare process before the device ordinal.
    if type(pid) is not int or pid <= 0 or pid & THREAD_BITS:
        return "unknown"
    if pid != c["global_pid"]:
        return "excluded"
    if type(device) is not int or device < 0:
        return "unknown"
    return "included" if device == c["device_id"] else "excluded"


def stage_for(c, by_corr, stage, correlation, node, start, lo, hi):
    if type(correlation) is not int or correlation <= 0:
        return None, "missing_correlation"
    candidates = by_corr.get(correlation, ())
    if len(candidates) != 1:
        return None, "missing_api" if not candidates else "ambiguous_api"
    api_start, api_end, api_tid, name, result = candidates[0]
    if (not interval(api_start, api_end) or api_start > start or type(name) is not str
            or type(result) is not int or result != 0):
        return None, "invalid_api"
    # The measurement contract starts only after prior work is drained. A
    # retained kernel initiated outside this window contradicts that scope;
    # never infer its in-window role from a pre-window launch/marker.
    if not (lo <= api_start < api_end <= hi):
        return None, "api_outside_measurement_window"
    ranges = stage.get(api_tid, ())
    if any(a < api_end and api_start < b and not (a <= api_start and api_end <= b)
           for a, b, _ in ranges):
        return None, "partial_role_range"
    containing = [(a, b, role) for a, b, role in ranges if a <= api_start < b and api_end <= b]
    if any(not (lo <= a < b <= hi) for a, b, _ in containing):
        return None, "role_outside_measurement_window"
    matches = {role for _, _, role in containing}
    if len(matches) != 1:
        return None, "missing_role_range" if not matches else "ambiguous_role_range"
    role, graph_tag = matches.pop()
    if node not in (None, 0):
        # Creation correlation, nearest range, graph-wide duration or a graph
        # launch without explicit homogeneous-role attestation is insufficient.
        if (not graph_tag or not GRAPH_LAUNCH.fullmatch(name)
                or c["homogeneous_graph_launch_roles_verified"] is not True):
            return None, "graph_child_unattributed"
    elif graph_tag or not DIRECT_LAUNCH.fullmatch(name):
        return None, "non_kernel_launch_api"
    return role, None


def report(db, m, c, *, replay_grids=False):
    present = tables(db)
    strings = text_strings(db, present)
    windows, stage, malformed = nvtx_ranges(db, present, c, strings)
    require(len(windows) == 1, "need exactly one closed measurement window in the declared process/domain")
    lo, hi = windows[0]
    crossing_markers = sum(a < hi and lo < b and not (lo <= a < b <= hi)
                           for ranges in stage.values() for a, b, _ in ranges)
    issues = [key for missing, key in (
        (c["complete"] is not True, "capture_not_attested_complete"),
        (c["concurrent_kernel_activity"] is not True, "concurrent_kernel_activity_not_verified"),
        (c["graph_node_level"] is not True, "graph_node_level_not_verified"),
        (c["warmup_drained"] is not True, "warmup_not_verified"),
        (c["call_cap_hit"] is not False, "call_cap_not_ruled_out"),
        (c["diagnostics_reviewed"] is not True, "capture_diagnostics_not_reviewed"),
        (c["time_alignment_verified"] is not True, "export_time_alignment_not_verified"),
        (c["lost_records"] is None, "record_loss_unknown"),
        (c["lost_records"] not in (0, None), "lost_records"),
        (malformed > 0, "malformed_role_or_window_markers"),
        (crossing_markers > 0, "role_marker_crosses_measurement_window"),
        (not ({RUNTIME, DRIVER} & present), "missing_cuda_api_tables"),
    ) if missing]
    by_corr = api_records(db, present, c, strings)
    require(type(replay_grids) is bool, "invalid replay mode")
    replay = None
    extra = ()
    if replay_grids:
        from .nsys_replay import SIGNATURE, GridReplays

        # Post-hoc, optional interpretation of hardware graphs. Keep the
        # default identity check, and never emit a complete value in this mode.
        require(c["graph_node_level"] is True and
                c["homogeneous_graph_launch_roles_verified"] is True,
                "graph replay requires node-level and homogeneous launch evidence")
        issues.append("post_hoc_replay_grid_identity")
        extra = SIGNATURE
        replay = GridReplays(by_corr, strings)
    counts = {"scope_excluded": 0, "scope_unknown": 0, "outside_window": 0,
              "invalid_kernel_timestamps": 0, "graph_children": 0,
              "graph_level_intervals": 0, "kernel_table_missing": int(KERNEL not in present)}
    unknown = {}
    kernels, correlations = [], []
    seen_grids = set()
    pid, dev = c["global_pid"], str(c["device_id"])
    fields = ("start", "end", "globalPid", "deviceId", "contextId", "streamId",
              "correlationId", "graphNodeId")
    if KERNEL in present:
        for a, b, kp, kd, ctx, stream, corr, node, graph, grid, *signature in rows(
                db, present, KERNEL, fields, ("graphId", "gridId", *extra)):
            if interval(a, b) and (b <= lo or a >= hi):
                counts["outside_window"] += 1
                continue
            scope = scope_of(kp, kd, c)
            if scope != "included":
                counts["scope_" + scope] += 1
                continue
            if not interval(a, b):
                counts["invalid_kernel_timestamps"] += 1
                continue
            require(type(ctx) is int and ctx >= 0 and type(stream) is int and stream >= 0,
                    "missing/invalid execution context or stream")
            require(node is None or type(node) is int and node >= 0, "bad graph node ID")
            require(graph is None or type(graph) is int and graph >= 0, "bad graph ID")
            if grid is not None and replay is None:
                require(type(grid) is int, "bad grid ID")
                require((ctx, grid) not in seen_grids, "duplicate scoped grid ID")
                seen_grids.add((ctx, grid))
            counts["graph_children"] += int(node not in (None, 0))
            if graph not in (None, 0) and node in (None, 0):
                role, why = None, "missing_graph_node"
            else:
                role, why = stage_for(c, by_corr, stage, corr, node, a, lo, hi)
            if replay is not None:
                replay.observe(ctx, stream, corr, graph, node, grid, role, a, b, signature)
            # Resolve actual PID-scoped API correlation before converting to a
            # per-observation ID for the stricter generic census. Graph children
            # can legitimately share one actual launch correlation.
            ordinal = len(kernels) + 1
            if role is not None:
                correlations.append({"pid": pid, "context": str(ctx), "correlation": ordinal,
                                     "role": role})
            else:
                unknown[why] = unknown.get(why, 0) + 1
            kernels.append({"record_type": "kernel_execution", "pid": pid, "context": str(ctx),
                            "device": dev, "stream": str(stream), "id": str(ordinal),
                            "clock": CLOCK, "correlation": ordinal, "start_ns": a, "end_ns": b})
    if replay is not None:
        counts["replay_grid_identity"] = replay.finish()
    if GRAPH in present:
        for a, b, gp, gd in rows(db, present, GRAPH, ("start", "end", "globalPid", "deviceId")):
            if interval(a, b) and (b <= lo or a >= hi):
                continue
            if scope_of(gp, gd, c) != "excluded":
                # Graph envelopes can contain idle gaps; never count them as kernels.
                counts["graph_level_intervals"] += 1
    for key in ("scope_unknown", "invalid_kernel_timestamps", "graph_level_intervals",
                "kernel_table_missing"):
        if counts[key]:
            issues.append(key)
    doc = {"format": "openskydive.kernel-census.v1",
           "evidence_kind": "synthetic_fixture" if m["evidence_kind"] == "synthetic_fixture"
           else "normalized_profiler_export",
           "capture": {"device": dev, "clock": CLOCK, "start_ns": lo, "end_ns": hi,
                       "scope_pids": [pid], "complete": not issues,
                       "warmup_excluded": c["warmup_drained"] is True,
                       "call_cap_hit": c["call_cap_hit"] is not False,
                       "lost_records": c["lost_records"] or 0},
           "correlations": correlations, "kernels": kernels}
    # No usable in-scope rows can arise from a genuinely empty table or
    # failed collection; allow reporting the diagnostics, never a known zero.
    core = audit_kernels(doc, allow_empty=True)
    host = {"reader": [], "qwen": []}
    for ranges in stage.values():
        for a, b, (role, _) in ranges:
            if role in host and max(a, lo) < min(b, hi):
                host[role].append((max(a, lo), min(b, hi)))
    host_overlap = intersection(host["reader"], host["qwen"]) if all(host.values()) else None
    return {**core, "schema": FORMAT, "run": m["run"], "mode": m["mode"],
            "nsys_clock": CLOCK, "window_duration_ns": hi-lo,
            "import_conditions_missing": issues, "record_counts": counts,
            "unknown_attribution": unknown,
            "host_marker_reader_union_ns": size(merge(host["reader"])),
            "host_marker_qwen_union_ns": size(merge(host["qwen"])),
            "observed_host_marker_intersection_ns": host_overlap,
            "host_marker_intersection_ns": host_overlap if not issues and not unknown else None}


def audit_sqlite(raw, m, *, replay_grids=False):
    require(raw.startswith(b"SQLite format 3\x00"), "not a SQLite main database")
    require(len(raw) <= MAX_SQLITE_BYTES, "short trace exceeds snapshot byte limit")
    c = manifest(m, raw)
    require(hasattr(sqlite3.Connection, "deserialize"), "Python SQLite deserialize support required")
    db = sqlite3.connect(":memory:")
    try:
        # Decode exactly the reviewed, hashed input bytes; never attach a DB or
        # mutate the input file, open a sidecar, or execute an exported view.
        db.deserialize(raw)
        db.execute("PRAGMA trusted_schema=OFF")
        db.execute("PRAGMA query_only=ON")
        return report(db, m, c, replay_grids=replay_grids)
    finally:
        db.close()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("database", type=Path)
    p.add_argument("manifest", type=Path, help="Operator-verified capture metadata JSON")
    p.add_argument("--manifest-sha256", required=True, help="Independently pinned manifest digest")
    p.add_argument("--replay-grids", action="store_true",
                   help="Post-hoc partial census of synchronous replays with reused grid IDs")
    a = p.parse_args(argv)
    try:
        meta_raw = a.manifest.read_bytes()
        require(sha256(meta_raw) == a.manifest_sha256, "manifest digest mismatch")
        m = load(meta_raw.decode("utf-8-sig"))
        # A WAL can hold committed rows missing from the pinned main file.
        require(not any(Path(str(a.database) + suffix).exists() for suffix in ("-wal", "-journal", "-shm")),
                "use a closed, checkpointed SQLite export without sidecars")
        with a.database.open("rb") as f:
            raw = f.read(MAX_SQLITE_BYTES + 1)
        result = audit_sqlite(raw, m, replay_grids=a.replay_grids)
    except (OSError, ValueError, KeyError, TypeError, ArithmeticError, sqlite3.Error) as exc:
        reason = "SQLite export could not be decoded" if isinstance(exc, sqlite3.Error) else safe_input_error(exc)
        p.exit(2, "trace rejected: " + reason + "\n")
    print(json.dumps({"database_sha256": m["db_sha256"],
                      "manifest_sha256": a.manifest_sha256, **result}, sort_keys=True))


if __name__ == "__main__":
    main()
