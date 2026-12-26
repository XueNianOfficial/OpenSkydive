"""Second, specific join for the two frozen Windows exports, by NVTX invocation.

The regular importer handles the general case. Here the reviewed files have a
single CUDA runtime table, direct NVTX text, nonoverlapping executions within
each role, and a single graph submission for each decoder graph marker. Reject
other layouts instead of imputing the graph work from staging operations.
"""

import sqlite3
from contextlib import closing
from itertools import chain, pairwise

from ..duplex import nsys_overlap as bridge
from ..paired.evidence import digest, load, require, run_path, write
from .archive import RESULTS
from .device import snapshot

RESULT = RESULTS / "overlap01-invocations.json"
PIN = "6929244060e115100c1558385110b6b88e3472a9748ca8eb712c26d2ada468f4"


def disjoint(groups):
    spans = sorted(chain.from_iterable(groups))
    require(
        all(a < b for a, b in spans) and all(x[1] <= y[0] for x, y in pairwise(spans)),
        "overlap within invocation family",
    )
    return spans


def shared(left, right):
    """Direct pairwise sum, only after proving each family is disjoint."""
    # Skip entire runs before a Reader launch; stop at the right edge.
    total = 0
    first = 0
    for a, b in left:
        while first < len(right) and right[first][1] <= a:
            first += 1
        for j in range(first, len(right)):
            start, end = right[j]
            if start >= b:
                break
            total += min(b, end) - max(a, start)
    return total


def by_invocation(db, c, row):
    tables = bridge.tables(db)
    require(
        bridge.DRIVER not in tables and bridge.GRAPH not in tables,
        "unexpected trace layout",
    )
    require(
        {bridge.KERNEL, bridge.RUNTIME, "NVTX_EVENTS", "StringIds"} <= tables,
        "unsupported tables",
    )
    pid = c["global_pid"]
    dev = c["device_id"]
    domain = c["nvtx_domain_id"]
    active = (pid, domain)
    windows = list(
        db.execute(
            """
        SELECT start,end FROM NVTX_EVENTS
        WHERE (globalTid & ~16777215)=? AND domainId=? AND text='openskydive.measure' AND eventType=59
    """,
            active,
        )
    )
    require(len(windows) == 1, "missing unique window")
    lo, hi = windows[0]
    require(bridge.interval(lo, hi), "invalid export window")
    api_count, unique = db.execute(
        """
        SELECT count(*),count(DISTINCT correlationId) FROM CUPTI_ACTIVITY_KIND_RUNTIME
        WHERE (globalTid & ~16777215)=?
    """,
        (pid,),
    ).fetchone()
    require(api_count == unique > 0, "runtime correlation is not unique")
    expected = set()
    for corr, name, start, end, status in db.execute(
        """
        SELECT r.correlationId, s.value, r.start, r.end, r.returnValue
        FROM CUPTI_ACTIVITY_KIND_RUNTIME r LEFT JOIN StringIds s ON s.id=r.nameId
        WHERE (r.globalTid & ~16777215)=?
        """,
        (pid,),
    ):
        require(type(name) is str, "unresolved runtime API")
        if "Launch" in name:
            require(
                (
                    bridge.GRAPH_LAUNCH.fullmatch(name)
                    or bridge.DIRECT_LAUNCH.fullmatch(name)
                )
                and lo <= start < end <= hi
                and status == 0
                and corr > 0,
                "unexpected, failed or unbounded launch",
            )
            expected.add(corr)
    rows = list(
        db.execute(
            """
        SELECT rowid,text,start,end,globalTid FROM NVTX_EVENTS
        WHERE (globalTid & ~16777215)=? AND domainId=? AND eventType=59
          AND text IN ('openskydive.reader','openskydive.qwen','openskydive.qwen.graph')
        ORDER BY start
    """,
            active,
        )
    )
    groups = {k: [] for k, *_ in rows}
    labels = {k: t for k, t, *_ in rows}
    threads = {
        t: {tid for _, label, _, _, tid in rows if label == t}
        for t in set(labels.values())
    }
    require(
        {"openskydive.reader", "openskydive.qwen"} <= threads.keys()
        and all(len(ids) == 1 for ids in threads.values())
        and len(set.union(*threads.values())) == 2,
        "unexpected issuing threads",
    )
    graph = row["mode"] == "graph"
    role = "openskydive.qwen"
    forward = role + ".graph"
    require(
        threads.get(forward) == (threads[role] if graph else None), "wrong graph thread"
    )
    assigned, direct = set(), set()
    for marker, kernel, a, b, api, corr, fn, node, graph_id in db.execute(
        """
        SELECT v.rowid,k.rowid,k.start,k.end,r.start,r.correlationId,s.value,k.graphNodeId,k.graphId
        FROM CUPTI_ACTIVITY_KIND_KERNEL k
        JOIN CUPTI_ACTIVITY_KIND_RUNTIME r ON k.correlationId=r.correlationId
          AND k.globalPid=(r.globalTid & ~16777215) AND r.returnValue=0
        JOIN StringIds s ON s.id=r.nameId
        JOIN NVTX_EVENTS v ON v.globalTid=r.globalTid
          AND v.start<=r.start AND r.start<r.end AND r.end<=v.end
        WHERE k.globalPid=? AND k.deviceId=? AND v.domainId=? AND v.eventType=59
          AND v.start>=? AND v.end<=?
    """,
        (pid, dev, domain, lo, hi),
    ):
        require(
            kernel not in assigned
            and marker in groups
            and lo <= api <= a < b <= hi
            and corr > 0,
            "unmatched, duplicate or unbounded kernel",
        )
        if labels[marker] == forward:
            require(
                node
                and node > 0
                and graph_id
                and graph_id > 0
                and bridge.GRAPH_LAUNCH.fullmatch(fn),
                "graph marker without child launch",
            )
        else:
            require(
                not node
                and not graph_id
                and bridge.DIRECT_LAUNCH.fullmatch(fn)
                and corr not in direct,
                "unexpected direct launch",
            )
            direct.add(corr)
        assigned.add(kernel)
        groups[marker].append((a, b, corr, node, graph_id))
    require(
        len(assigned)
        == db.execute("SELECT count(*) FROM CUPTI_ACTIVITY_KIND_KERNEL").fetchone()[0],
        "missing device executions",
    )

    def spans(k):
        return sorted((a, b) for a, b, *_ in groups[k])

    readers = [spans(k) for k in groups if labels[k] == "openskydive.reader"]
    ordinary = [spans(k) for k in groups if labels[k] == role]
    replay_ids = [k for k in groups if labels[k] == forward]
    submissions = []
    graph_ids = []
    if graph:
        require(
            len(replay_ids) == len(row["qwen"]["ids"]) >= 3, "missing graph invocations"
        )
        for k in replay_ids:
            runs = groups[k]
            require(
                len({x[2] for x in runs}) == len({x[4] for x in runs}) == 1
                and len({x[3] for x in runs}) == len(runs) > 0,
                "expected one unique correlated graph with distinct nodes per marker",
            )
            submissions.append(runs[0][2])
            graph_ids.append(runs[0][4])
        require(
            len(set(submissions)) == len(submissions)
            and graph_ids[0] != graph_ids[1]
            and len(set(graph_ids[1:])) == 1,
            "inconsistent concrete graph launches",
        )
    require(
        direct.isdisjoint(submissions) and direct.union(submissions) == expected,
        "launch without its own observed kernels",
    )
    child = [spans(k) for k in replay_ids]
    reader = disjoint(readers)
    language = disjoint([*ordinary, *child])
    require(
        len(readers) == len(row["reader"]) and all(readers), "missing Reader kernels"
    )
    return {
        "reader_kernels_per_call": list(map(len, readers)),
        "ordinary_qwen_kernels_per_range": list(map(len, ordinary)),
        "graph_children_per_launch": list(map(len, child)),
        "reader_shared_ns_per_call": [shared(r, language) for r in readers],
        "ordinary_qwen_shared_ns_per_range": [shared(reader, r) for r in ordinary],
        "graph_shared_ns_per_launch": [shared(reader, r) for r in child],
        "observed_graph_child_intersection_ns": shared(reader, disjoint(child))
        if graph
        else None,
        "observed_intersection_ns": shared(reader, language),
        "complete_intersection_ns": None,
    }


def check_segments(evidence, profile):
    r = profile["result"]
    graph = r["mode"] == "graph"
    counts = profile["occupancy"]["kernel_counts"]
    calls = evidence["reader_kernels_per_call"]
    ordinary = evidence["ordinary_qwen_kernels_per_range"]
    children = evidence["graph_children_per_launch"]
    reader_time = evidence["reader_shared_ns_per_call"]
    ordinary_time = evidence["ordinary_qwen_shared_ns_per_range"]
    child_time = evidence["graph_shared_ns_per_launch"]
    require(
        all(
            type(v) is int and v >= 0
            for group in (
                calls,
                ordinary,
                children,
                reader_time,
                ordinary_time,
                child_time,
            )
            for v in group
        )
        and len(calls) == len(reader_time) == 16
        and calls == [44] * 16
        and all(children)
        and len(ordinary) == len(ordinary_time) == (5 if graph else 1)
        and len(children)
        == len(child_time)
        == profile["occupancy"]["graph_launches_with_attributed_children"]
        and children == ([4080, 2705, 2705, 2705] if graph else [])
        and ordinary == ([2, 0, 0, 0, 0] if graph else [12620])
        and all(n or not t for n, t in zip(ordinary, ordinary_time, strict=True))
        and sum(calls) == counts["reader"]
        and sum(children) + sum(ordinary) == counts["qwen"]
        and sum(children) == r["record_counts"]["graph_children"]
        and sum(reader_time)
        == sum(ordinary_time) + sum(child_time)
        == evidence["observed_intersection_ns"]
        == r["observed_attributed_intersection_ns"]
        and evidence["observed_graph_child_intersection_ns"]
        == (sum(child_time) if graph else None)
        and evidence["complete_intersection_ns"] is r["kernel_intersection_ns"] is None,
        "invocation coverage or intersection mismatch",
    )


def invocations(data, saved, *, local=False, create=False):
    if local or create:
        actual = {}
        for run in data["runs"]:
            name = run["id"]
            if name not in saved["profiles"]:
                continue
            base = run_path("trace-raw-" + name)
            profile = saved["profiles"][name]
            require(
                digest(base / "review.json") == profile["manifest_sha256"],
                "unreviewed manifest",
            )
            meta = load(base / "review.json")
            raw = snapshot(base / "report.sqlite")
            c = bridge.manifest(meta, raw)
            with closing(sqlite3.connect(":memory:")) as db:
                db.deserialize(raw)
                db.execute("PRAGMA trusted_schema=OFF")
                db.execute("PRAGMA query_only=ON")
                actual[name] = by_invocation(db, c, run["rows"][-1])
                check_segments(actual[name], profile)
        if create:
            write(RESULT, actual)
    require(digest(RESULT) == PIN, "invocation report digest")
    result = load(RESULT)
    require(result.keys() == saved["profiles"].keys(), "unexpected invocation study")
    for name, entry in result.items():
        check_segments(entry, saved["profiles"][name])
    if local:
        require(actual == result, "private invocation census mismatch")
    return result
