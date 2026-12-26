"""Local-only inspection of a closed export; preserve unresolved coverage flags."""

import argparse
import json
import sqlite3
from collections import Counter
from contextlib import closing
from hashlib import sha256

from ..duplex import nsys_overlap as bridge
from ..duplex.nvtx_roles import STAGE_LABELS, WINDOW_LABEL
from ..paired.evidence import digest, load, require, run_path, write
from .archive import gather, verify_trial
from .bins import census
from .proof import snapshot


def check_markers(records, exported, mode, steps):
    """Compare actual per-thread closed ranges with the recorded raw backend calls."""
    require(
        type(records) is list
        and records
        and all(
            type(r) is list and len(r) == 3 and (r[1] is None or type(r[1]) is str)
            for r in records
        )
        and mode in ("native", "graph")
        and type(steps) is int
        and steps > 0,
        "missing or invalid NVTX backend calls",
    )
    pending, labels = {}, {}
    unreported = records[0][2] == -1
    for tid, label, depth in records:
        require(
            type(tid) is int
            and 0 < tid <= bridge.THREAD_BITS
            and type(depth) is int
            and (depth == -1 if unreported else depth >= 0),
            "inconsistent NVTX backend",
        )
        if label is not None:
            require(tid not in pending, "unexpected nested marker")
            pending[tid] = depth
            labels.setdefault(tid, []).append(label)
        else:
            require(pending.pop(tid, None) == depth, "missing or unbalanced marker")
    q = "openskydive.qwen"
    expected = [
        [WINDOW_LABEL],
        ["openskydive.reader"] * 16,
        [q] + ([q + ".graph", q] * steps if mode == "graph" else []),
    ]
    require(
        not pending
        and records[0][1] == WINDOW_LABEL
        and records[-1][:2] == [records[0][0], None]
        and sorted(labels.values()) == sorted(expected),
        "expected three distinct marker stacks",
    )
    observed = {}
    prior = {}
    for a, b, tid, label in sorted(exported):
        require(
            bridge.interval(a, b) and a >= prior.get(tid, 0),
            "open or nested exported marker",
        )
        observed.setdefault(tid, []).append(label)
        prior[tid] = b
    require(observed == labels, "thread markers differ from recorded backend calls")
    return {
        "threads": len(labels),
        "closed_ranges": len(records) // 2,
        "native_depth_reported": not unreported,
        "thread_order_matched": True,
    }


def closed_ranges(db, present, strings, coordinates):
    windows, stage, malformed = bridge.nvtx_ranges(db, present, coordinates, strings)
    require(
        len(windows) == 1 and not malformed, "expected one closed, valid marker window"
    )
    lo, hi = windows[0]
    markers = []
    for a, b, tid, domain, text, key in bridge.rows(
        db,
        present,
        "NVTX_EVENTS",
        ("start", "end", "globalTid", "domainId", "text", "textId"),
    ):
        label = bridge.name_for(text, key, strings)
        if label not in STAGE_LABELS and label != WINDOW_LABEL:
            continue
        require(
            domain == coordinates["nvtx_domain_id"]
            and bridge.serialized_process(tid) == coordinates["global_pid"]
            and lo <= a < b <= hi,
            "unscoped or incomplete marker",
        )
        markers.append((a, b, tid & bridge.THREAD_BITS, label))
    require(len(markers) == 1 + sum(map(len, stage.values())), "invalid marker count")
    return markers


_UNSPECIFIED = object()


def inspect(raw, proc, *, backend=_UNSPECIFIED, mode=None, steps=None):
    """Return private capture coordinates and non-identifying scope counts."""
    # Plain inspection is only an inventory. Any attempt to verify a collection
    # must check nonempty native records against the actual measurement window.
    verify = backend is not _UNSPECIFIED or mode is not None or steps is not None
    with closing(sqlite3.connect(":memory:")) as db:
        db.deserialize(raw)
        db.execute("PRAGMA trusted_schema=OFF")
        db.execute("PRAGMA query_only=ON")
        present = bridge.tables(db)
        strings = bridge.text_strings(db, present)
        labels = []
        counts = Counter()
        for tid, domain, text, key in bridge.rows(
            db, present, "NVTX_EVENTS", ("globalTid", "domainId", "text", "textId")
        ):
            label = bridge.name_for(text, key, strings)
            if label == WINDOW_LABEL:
                labels.append((bridge.serialized_process(tid), domain))
            if label in STAGE_LABELS or label == WINDOW_LABEL:
                counts[label] += 1
        require(len(labels) == 1, "expected one coordinator window")
        pid, domain = labels[0]
        require(
            type(domain) is int
            and domain >= 0
            and (pid >> 24) & bridge.THREAD_BITS == proc["pid"]
            and proc["device"] == 0,
            "window does not belong to launched worker process",
        )
        coordinates = {
            "global_pid": pid,
            "device_id": proc["device"],
            "nvtx_domain_id": domain,
        }
        scopes = Counter()
        context_streams = set()
        evidence = {}
        if verify:
            closed = closed_ranges(db, present, strings, coordinates)
            evidence["stack_check"] = check_markers(backend, closed, mode, steps)
            ((lo, hi),) = [(a, b) for a, b, _, label in closed if label == WINDOW_LABEL]
            require(
                any(
                    bridge.interval(a, b)
                    and a < hi
                    and lo < b
                    and bridge.scope_of(key, dev, coordinates) == "included"
                    for a, b, key, dev in bridge.rows(
                        db,
                        present,
                        bridge.KERNEL,
                        ("start", "end", "globalPid", "deviceId"),
                    )
                ),
                "missing in-window target kernels",
            )
        if bridge.KERNEL in present:
            for key, dev, ctx, stream in bridge.rows(
                db,
                present,
                bridge.KERNEL,
                ("globalPid", "deviceId", "contextId", "streamId"),
            ):
                scope = bridge.scope_of(key, dev, coordinates)
                scopes[scope] += 1
                if scope == "included":
                    context_streams.add((ctx, stream))
        return coordinates, {
            **evidence,
            "markers": dict(counts),
            "kernel_scopes": dict(scopes),
            "distinct_context_streams": len(context_streams),
            "tables": {
                k: k in present
                for k in (
                    bridge.KERNEL,
                    bridge.GRAPH,
                    bridge.RUNTIME,
                    bridge.DRIVER,
                    "NVTX_EVENTS",
                )
            },
        }


def inputs(name):
    path = run_path("trace-raw-" + name)
    trial = gather(name)
    mode = trial["startup"]["mode"]
    verify_trial(trial, mode, True)
    raw = snapshot(path / "report.sqlite")
    coordinates, counts = inspect(
        raw,
        load(path / "process.json"),
        backend=load(path / "nvtx.json"),
        mode=mode,
        steps=len(trial["rows"][-1]["qwen_cuda"]),
    )
    return path, trial, raw, coordinates, counts


def draft(name):
    """Leave all operator attestations blank until the diagnostics are reviewed."""
    path, trial, raw, coordinates, counts = inputs(name)
    manifest = {
        "format": bridge.FORMAT,
        "evidence_kind": "nsys_sqlite_export",
        "run": name,
        "mode": trial["startup"]["mode"],
        "db_sha256": sha256(raw).hexdigest(),
        "capture": {
            "clock": bridge.CLOCK,
            **coordinates,
            "warmup_drained": True,
            "complete": None,
            "concurrent_kernel_activity": None,
            "graph_node_level": None,
            "call_cap_hit": None,
            "lost_records": None,
            "diagnostics_reviewed": None,
            "time_alignment_verified": None,
            "homogeneous_graph_launch_roles_verified": None,
        },
    }
    write(path / "draft.json", manifest)
    return {"db_sha256": manifest["db_sha256"], **counts}


def diagnostics(raw, coordinates):
    """Review only selected metadata, never return private stream content or IDs."""
    with closing(sqlite3.connect(":memory:")) as db:
        db.deserialize(raw)
        db.execute("PRAGMA trusted_schema=OFF")
        db.execute("PRAGMA query_only=ON")
        present = bridge.tables(db)
        fields = {
            "CUDA_GRAPH_TRACE_OPTIONS:MODE": "Node",
            "CUDA_TRACE_SCOPE": "ProcessTree",
            "CUDA_SKIP_SOME_API_CALLS": "true",
            "DISABLE_TIME_SYNC": "false",
        }
        values = dict(bridge.rows(db, present, "META_DATA_CAPTURE", ("name", "value")))
        require(
            all(values.get(k) == v for k, v in fields.items()),
            "unexpected trace configuration",
        )
        pid = coordinates["global_pid"]
        records = [
            (severity, text)
            for origin, severity, text in bridge.rows(
                db, present, "DIAGNOSTIC_EVENT", ("globalPid", "severity", "text")
            )
            if origin == pid
        ]
        messages = [t for s, t in records if s >= 2]
        require(
            sorted(messages)
            == [
                "Not all CUDA events might have been collected.",
                "Not all NVTX events might have been collected.",
            ]
            and (1, "Hardware tracing used for CUDA tracing.") in records,
            "unexpected target diagnostics; requires separate review",
        )
        devices = list(
            bridge.rows(
                db, present, "TARGET_INFO_CUDA_DEVICE", ("cudaId", "pid", "uuid")
            )
        )
        require(
            len(devices) == 1
            and devices[0][0] == coordinates["device_id"]
            and devices[0][1] == ((pid >> 24) & bridge.THREAD_BITS)
            and devices[0][2],
            "target device mapping",
        )
        return devices[0][2], {
            "hardware_trace": True,
            "node_mode": True,
            "process_tree": True,
            "skip_some_cuda_apis": True,
            "time_sync_enabled": True,
            "possible_missing_cuda_events": True,
            "possible_missing_nvtx_events": True,
        }


def local_report(name, decision_hash):
    path, trial, raw, coordinates, counts = inputs(name)
    mode = trial["startup"]["mode"]
    expected = {
        WINDOW_LABEL: 1,
        "openskydive.reader": len(trial["rows"][-1]["reader"]),
        "openskydive.qwen": 1,
    }
    if mode == "graph":
        n = len(trial["rows"][-1]["qwen_cuda"])
        expected["openskydive.qwen"] += n
        expected["openskydive.qwen.graph"] = n
    require(
        counts["markers"] == expected, "capture markers do not cover all model calls"
    )
    decision = (path / "review.json").read_bytes()
    require(sha256(decision).hexdigest() == decision_hash, "operator manifest digest")
    m = bridge.load(decision.decode("utf-8-sig"))
    c = m["capture"]
    require(
        m["run"] == name
        and m["mode"] == mode
        and m["evidence_kind"] == "nsys_sqlite_export"
        and all(c[k] == v for k, v in coordinates.items())
        and c["warmup_drained"] is True,
        "review does not identify this measurement",
    )
    if mode == "graph":
        try:
            bridge.audit_sqlite(raw, m)
        except ValueError as e:
            require(str(e) == "duplicate scoped grid ID", "unexpected strict rejection")
        else:
            raise ValueError("graph replay diagnostic requires the original rejection")
        report = bridge.audit_sqlite(raw, m, replay_grids=True)
    else:
        report = bridge.audit_sqlite(raw, m)
    return {
        "db_sha256": m["db_sha256"],
        "manifest_sha256": decision_hash,
        "report_sha256": digest(path / "report.nsys-rep"),
        "original_rejection": "duplicate scoped grid ID" if mode == "graph" else None,
        "diagnostics": diagnostics(raw, coordinates)[1],
        "conditions": {
            k: c[k]
            for k in (
                "complete",
                "concurrent_kernel_activity",
                "graph_node_level",
                "warmup_drained",
                "call_cap_hit",
                "lost_records",
                "diagnostics_reviewed",
                "time_alignment_verified",
                "homogeneous_graph_launch_roles_verified",
            )
        },
        "inventory": counts,
        "result": report,
        "occupancy": census(raw, c, report),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("id")
    cmd = p.add_mutually_exclusive_group(required=True)
    cmd.add_argument(
        "--draft",
        action="store_true",
        help="Write private coordinates with unknown coverage",
    )
    cmd.add_argument("--review-sha256", help="Pinned digest of private review.json")
    a = p.parse_args()
    result = draft(a.id) if a.draft else local_report(a.id, a.review_sha256)
    print(json.dumps(result, indent=2))
