"""Independent synthetic SQLite controls for a future opt-in replay-ID policy.

The public default must keep rejecting scoped grid reuse. No actual profiler
record, capture, CUDA, model, or peer identity implementation is used here.
"""
from dataclasses import dataclass
import sqlite3

import pytest

from openskydive.duplex.device_overlap_audit import sha256
from openskydive.duplex.nsys_overlap import CLOCK, FORMAT, audit_sqlite


PID = (1 << 56) | (777 << 24)
OTHER_PID = (2 << 56) | (777 << 24)
READER, QWEN, COORDINATOR = PID | 11, PID | 22, PID | 33
KERNEL = "CUPTI_ACTIVITY_KIND_KERNEL"
RUNTIME = "CUPTI_ACTIVITY_KIND_RUNTIME"

SCHEMA = f"""
CREATE TABLE StringIds(id INTEGER PRIMARY KEY, value TEXT);
CREATE TABLE NVTX_EVENTS(start INTEGER, end INTEGER, globalTid INTEGER,
  eventType INTEGER, domainId INTEGER, text TEXT, textId INTEGER, endGlobalTid INTEGER);
CREATE TABLE {RUNTIME}(start INTEGER, end INTEGER, globalTid INTEGER,
  correlationId INTEGER, nameId INTEGER, returnValue INTEGER NOT NULL DEFAULT 0);
CREATE TABLE {KERNEL}(start INTEGER, end INTEGER, globalPid INTEGER,
  deviceId INTEGER, contextId INTEGER, streamId INTEGER, correlationId INTEGER,
  graphNodeId INTEGER, graphId INTEGER, gridId INTEGER);
"""


@dataclass(frozen=True)
class Scenario:
    name: str
    replay: bool = True
    reuse: bool = False
    mutation: str = ""
    loss: bool = False
    zero: bool = False
    formal: int | None = 25
    observed: int | None = 25
    may_reject: bool = False


CONTROLS = (
    Scenario("graph_unique"),
    Scenario("graph_unique_zero", zero=True, formal=0, observed=0),
    Scenario("graph_unique_loss", loss=True, formal=None),
    Scenario("native_unique", replay=False),
    Scenario("native_loss", replay=False, loss=True, formal=None),
    Scenario("native_zero_loss", replay=False, loss=True, zero=True, formal=None, observed=0),
    Scenario("native_missing_marker", replay=False, mutation="native_missing_marker",
             formal=None, observed=20),
    Scenario("out_of_scope_grid_collision", mutation="out_of_scope_grid_collision"),
)
VALID_REUSE = (
    Scenario("replay_reuse", reuse=True),
    Scenario("replay_reuse_zero", reuse=True, zero=True, formal=0, observed=0),
    Scenario("replay_reuse_loss", reuse=True, loss=True, formal=None),
    Scenario("replay_reuse_zero_loss", reuse=True, loss=True, zero=True, formal=None, observed=0),
)
INVALID_REUSE = tuple(
    Scenario(name, reuse=True, mutation=name, formal=None, observed=None, may_reject=True)
    for name in (
        "duplicate_record", "same_launch_repeat", "node_changed", "graph_changed",
        "missing_node", "missing_graph", "missing_correlation", "ambiguous_api",
        "failed_launch", "direct_grid_reuse", "missing_replay_node",
        "execution_collision", "same_stream_overlap", "prewindow_api",
        "unclosed_marker", "wrong_thread", "unknown_graph_role",
    )
) + (
    Scenario("direct_duplicate", replay=False, mutation="direct_duplicate",
             formal=None, observed=None, may_reject=True),
)


def _mutation(db, kind):
    """Counterexamples change independent facts; not an identity algorithm."""
    commands = {
        "duplicate_record": f"""INSERT INTO {KERNEL} SELECT * FROM {KERNEL}
            WHERE correlationId=81 AND graphNodeId=501""",
        "same_launch_repeat": f"""INSERT INTO {KERNEL}
            SELECT 162,164,globalPid,deviceId,contextId,streamId,correlationId,
                graphNodeId,graphId,gridId FROM {KERNEL}
            WHERE correlationId=81 AND graphNodeId=501""",
        "node_changed": f"UPDATE {KERNEL} SET graphNodeId=777 WHERE correlationId=82 AND gridId=1000",
        "graph_changed": f"UPDATE {KERNEL} SET graphId=78 WHERE correlationId=82",
        "missing_node": f"UPDATE {KERNEL} SET graphNodeId=NULL WHERE correlationId=82 AND gridId=1000",
        "missing_graph": f"UPDATE {KERNEL} SET graphId=NULL WHERE correlationId=82",
        "missing_correlation": f"UPDATE {KERNEL} SET correlationId=NULL WHERE correlationId=82 AND gridId=1000",
        "ambiguous_api": f"INSERT INTO {RUNTIME} VALUES (211,213,{QWEN},82,2,0)",
        "failed_launch": f"UPDATE {RUNTIME} SET returnValue=1 WHERE correlationId=82",
        "direct_grid_reuse": f"UPDATE {KERNEL} SET gridId=1000 WHERE correlationId=11",
        "direct_duplicate": f"UPDATE {KERNEL} SET gridId=2000 WHERE correlationId=12",
        "missing_replay_node": f"DELETE FROM {KERNEL} WHERE correlationId=82 AND graphNodeId=502",
        "execution_collision": f"""UPDATE {KERNEL} SET start=130,end=150
            WHERE correlationId=82 AND graphNodeId=501""",
        "same_stream_overlap": f"UPDATE {KERNEL} SET streamId=2 WHERE correlationId=81 AND graphNodeId=502",
        "prewindow_api": f"""UPDATE {RUNTIME} SET start=65,end=70 WHERE correlationId=81;
            UPDATE NVTX_EVENTS SET start=60,end=90 WHERE globalTid={QWEN} AND start=105""",
        "unclosed_marker": f"UPDATE NVTX_EVENTS SET end=NULL WHERE globalTid={QWEN} AND start=205",
        "wrong_thread": f"UPDATE {RUNTIME} SET globalTid={PID | 99} WHERE correlationId=82",
        "native_missing_marker": f"DELETE FROM NVTX_EVENTS WHERE globalTid={READER} AND start=318",
        "out_of_scope_grid_collision": f"""INSERT INTO {KERNEL}
            SELECT start,end,{OTHER_PID},deviceId,contextId,streamId,correlationId,
                graphNodeId,graphId,gridId FROM {KERNEL}
            WHERE correlationId=81 AND graphNodeId=501""",
    }
    if kind == "unknown_graph_role":
        return  # operator metadata is changed below
    db.executescript(commands[kind])


def make_export(case):
    """Return synthetic Nsight-shaped bytes and a digest-bound manifest.

    Qwen's three execution unions are [130,160), [230,260), [330,360).
    The Reader intersects them in 12, 8, and 5 ns respectively (25 ns).
    No assertion about real workloads, GPU scheduling, or trace quality.
    """
    db = sqlite3.connect(":memory:")
    try:
        db.executescript(SCHEMA)
        db.executemany("INSERT INTO StringIds VALUES (?,?)", [
            (1, "cudaLaunchKernel_v7000"), (2, "cudaGraphLaunch_v10000"),
        ])
        markers = [(100, 400, COORDINATOR, 59, 0, "openskydive.measure", None, None)]
        apis, kernels = [], []
        # Reader's 3 disjoint kernels have duration 12, 8, and 15.
        vision = [(140, 152), (238, 246), (355, 370)]
        if case.zero:
            vision = [(160, 172), (260, 268), (360, 375)]
        for i, (va, vb) in enumerate(vision):
            offset = 100 * i
            qmark = "openskydive.qwen.graph" if case.replay else "openskydive.qwen"
            markers.append((105+offset, 118+offset, QWEN, 59, 0, qmark, None, None))
            markers.append((118+offset, 125+offset, READER, 59, 0, "openskydive.reader", None, None))
            apis.append((120+offset, 122+offset, READER, 11+i, 1, 0))
            kernels.append((va, vb, PID, 0, 1, 1, 11+i, None, None, 2000+i))
            if case.replay:
                qcorr = 81+i
                apis.append((110+offset, 112+offset, QWEN, qcorr, 2, 0))
            else:
                apis += [(110+offset, 112+offset, QWEN, 81+2*i, 1, 0),
                         (113+offset, 115+offset, QWEN, 82+2*i, 1, 0)]
            for j, (a, b) in enumerate(((130, 150), (145, 160))):
                corr = qcorr if case.replay else 81+2*i+j
                node = 501+j if case.replay else None
                graph = 77 if case.replay else None
                grid = 1000+j if case.reuse else 1000+2*i+j
                kernels.append((a+offset, b+offset, PID, 0, 1, 2+j, corr, node, graph, grid))
        db.executemany("INSERT INTO NVTX_EVENTS VALUES (?,?,?,?,?,?,?,?)", markers)
        db.executemany(f"INSERT INTO {RUNTIME} VALUES (?,?,?,?,?,?)", apis)
        db.executemany(f"INSERT INTO {KERNEL} VALUES (?,?,?,?,?,?,?,?,?,?)", kernels)
        if case.mutation:
            _mutation(db, case.mutation)
        raw = db.serialize()
    finally:
        db.close()
    meta = {
        "format": FORMAT, "db_sha256": sha256(raw), "evidence_kind": "synthetic_fixture",
        "run": case.name, "mode": "graph_stream" if case.replay else "native_stream",
        "capture": {
            "clock": CLOCK, "global_pid": PID, "device_id": 0, "nvtx_domain_id": 0,
            "complete": not case.loss, "concurrent_kernel_activity": True,
            "graph_node_level": True, "warmup_drained": True, "call_cap_hit": False,
            "diagnostics_reviewed": True, "time_alignment_verified": True,
            "lost_records": None if case.loss else 0,
            "homogeneous_graph_launch_roles_verified":
                None if case.mutation == "unknown_graph_role" else True,
        },
    }
    return raw, meta


def check_scenario(audit, case):
    """Check an externally supplied opt-in auditor; never resolve grid IDs here.

    Positive valid replay controls must be accepted with correct unions.
    Counterexamples may be rejected or reported inconclusive, not certified.
    This intentionally does not force a particular error code/implementation.
    """
    try:
        result = audit(*make_export(case))
    except ValueError as exc:
        if case.may_reject:
            return "rejected"
        raise AssertionError(f"{case.name}: usable synthetic case was rejected") from exc
    assert result["kernel_intersection_ns"] == case.formal, case.name
    if not case.may_reject:
        assert result["observed_attributed_intersection_ns"] == case.observed, case.name
    if case.formal is None:
        assert result["device_result"] == "inconclusive", case.name
    else:
        assert result["device_result"] == "synthetic_only", case.name
        assert result["reader_union_ns"] == 35 and result["qwen_union_ns"] == 90, case.name
    if case.loss:
        assert "record_loss_unknown" in result["import_conditions_missing"], case.name
    return "inconclusive" if case.formal is None else "synthetic_only"


def verify_opt_in(audit):
    """Independent acceptance suite for the peer's explicit opt-in callable.

    The caller supplies a callable accepting (sqlite_bytes, manifest). There
    is deliberately no environment-variable import or alternate resolver.
    """
    return {case.name: check_scenario(audit, case)
            for case in (*CONTROLS, *VALID_REUSE, *INVALID_REUSE)}


@pytest.mark.parametrize("case", CONTROLS, ids=lambda c: c.name)
def test_current_default_unique_identity_controls(case):
    check_scenario(audit_sqlite, case)


@pytest.mark.parametrize("case", (*VALID_REUSE, *INVALID_REUSE), ids=lambda c: c.name)
def test_current_default_keeps_reused_scoped_grid_fail_closed(case):
    with pytest.raises(ValueError, match="duplicate scoped grid ID"):
        audit_sqlite(*make_export(case))


def test_opt_in_contract_does_not_pass_default_without_verified_replay_policy():
    with pytest.raises(AssertionError, match="replay_reuse: usable synthetic case was rejected"):
        verify_opt_in(audit_sqlite)
