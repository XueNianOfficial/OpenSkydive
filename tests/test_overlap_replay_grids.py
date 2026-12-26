"""A synthetic repeated executable; the real Nsight exports remain private."""

import sqlite3
from contextlib import closing

import pytest

from openskydive.duplex import nsys_overlap as nsys
from openskydive.duplex.device_overlap_audit import sha256
from openskydive.overlap.bins import census
from openskydive.overlap.launches import launch_census
from openskydive.overlap.segments import by_invocation

PID = (1 << 56) | (61 << 24)
R = PID | 68
Q = PID | 99
K = nsys.KERNEL
A = nsys.RUNTIME


def synthetic(sql="", **options):
    with closing(sqlite3.connect(":memory:")) as db:
        db.executescript(f"""
        CREATE TABLE StringIds(id INTEGER PRIMARY KEY, value TEXT);
        INSERT INTO StringIds VALUES (1,'cudaGraphLaunch_v10000'),(2,'cuLaunchKernel'),(3,'fnA'),(4,'fnB');
        CREATE TABLE NVTX_EVENTS(start INTEGER,end INTEGER,globalTid INTEGER,
            eventType INTEGER,domainId INTEGER,text TEXT,textId INTEGER);
        INSERT INTO NVTX_EVENTS VALUES
           (10,210,{PID | 2},59,0,'openskydive.measure',NULL),
           (14,165,{R},59,0,'openskydive.reader',NULL),
           (18,23,{Q},59,0,'openskydive.qwen.graph',NULL),
           (73,95,{Q},59,0,'openskydive.qwen.graph',NULL);
        CREATE TABLE {A}(start INTEGER,end INTEGER,globalTid INTEGER,
            correlationId INTEGER,nameId INTEGER,returnValue INTEGER);
        INSERT INTO {A} VALUES (15,16,{R},1,2,0),(19,22,{Q},2,1,0),(80,90,{Q},3,1,0);
        CREATE TABLE {K}(start INTEGER,end INTEGER,globalPid INTEGER,deviceId INTEGER,
            contextId INTEGER,streamId INTEGER,correlationId INTEGER,graphNodeId INTEGER,
            graphId INTEGER,gridId INTEGER,demangledName INTEGER,gridX INTEGER,gridY INTEGER,
            gridZ INTEGER,blockX INTEGER,blockY INTEGER,blockZ INTEGER);
        INSERT INTO {K} VALUES
           (40,115,{PID},0,1,2,1,NULL,NULL,65,3,1,1,1,2,1,1),
           (22,48,{PID},0,1,9,2,116,7,71,3,2,2,1,2,2,1),
           (52,65,{PID},0,1,9,2,117,7,72,4,2,3,1,2,2,1),
           (100,110,{PID},0,1,9,3,116,7,71,3,2,2,1,2,2,1),
           (110,125,{PID},0,1,9,3,117,7,72,4,2,3,1,2,2,1);
        """)
        db.executescript(sql)
        raw = db.serialize()
    meta = {
        "format": nsys.FORMAT,
        "evidence_kind": "synthetic_fixture",
        "db_sha256": sha256(raw),
        "run": "synthetic",
        "mode": "graph",
        "capture": {
            "clock": nsys.CLOCK,
            "global_pid": PID,
            "device_id": 0,
            "nvtx_domain_id": 0,
            "complete": True,
            "graph_node_level": True,
            "concurrent_kernel_activity": True,
            "time_alignment_verified": True,
            "warmup_drained": True,
            "diagnostics_reviewed": True,
            "call_cap_hit": False,
            "lost_records": 0,
            "homogeneous_graph_launch_roles_verified": True,
            **options,
        },
    }
    return raw, meta


def segment_fixture(mutation=""):
    raw, meta = synthetic(f"""
        INSERT INTO NVTX_EVENTS VALUES
        (11,13,{Q},59,0,'openskydive.qwen',NULL),
        (13,17,{Q},59,0,'openskydive.qwen.graph',NULL);
        INSERT INTO {A} VALUES (14,15,{Q},4,1,0);
        INSERT INTO {K} VALUES (16,18,{PID},0,1,8,4,70,3,30,4,1,1,1,1,1,1);
        {mutation}
    """)
    with closing(sqlite3.connect(":memory:")) as db:
        db.deserialize(raw)
        return by_invocation(
            db,
            meta["capture"],
            {"mode": "graph", "reader": [{}], "qwen": {"ids": [1, 2, 3]}},
        )


def test_by_invocation_covers_every_launch_and_separates_direct_work():
    groups = segment_fixture()
    assert groups["graph_children_per_launch"] == [1, 2, 2]
    assert groups["reader_kernels_per_call"] == [1]
    assert groups["ordinary_qwen_kernels_per_range"] == [0]
    assert groups["graph_shared_ns_per_launch"] == [0, 21, 15]
    assert groups["observed_graph_child_intersection_ns"] == 36
    assert groups["complete_intersection_ns"] is None


@pytest.mark.parametrize(
    "mutation",
    [
        f"INSERT INTO {A} VALUES (16,17,{Q},9,1,0)",
        f"INSERT INTO {A} VALUES (16,17,{R},9,2,0)",
        f"INSERT INTO {A} VALUES (16,17,{Q},9,1,1)",
        f"INSERT INTO {K} VALUES (122,130,{PID},0,1,2,1,NULL,NULL,125,3,1,1,1,2,1,1)",
        f"DELETE FROM {K} WHERE correlationId=4",
        f"UPDATE {K} SET graphId=7 WHERE correlationId=4",
        f"UPDATE {K} SET graphId=9 WHERE correlationId=3",
        f"UPDATE {K} SET graphNodeId=0 WHERE correlationId=2",
        f"UPDATE {K} SET graphNodeId=118 WHERE correlationId=2",
        f"UPDATE {A} SET globalTid={R} WHERE correlationId=4",
        f"UPDATE {A} SET returnValue=2 WHERE correlationId=3",
        f"UPDATE {A} SET nameId=2 WHERE correlationId=2",
        f"UPDATE {K} SET start=39 WHERE correlationId=1; UPDATE {K} SET start=109 WHERE start=110",
        f"DELETE FROM {K} WHERE correlationId>1; DELETE FROM {A} WHERE correlationId>1",
        "DELETE FROM NVTX_EVENTS WHERE text='openskydive.reader'",
        "DELETE FROM NVTX_EVENTS WHERE text='openskydive.qwen'",
    ],
)
def test_invocation_join_rejects_incomplete_or_ambiguous_launches(mutation):
    with pytest.raises(ValueError):
        segment_fixture(mutation)


def test_only_optional_partial_diagnostic_accepts_reused_graph_ids():
    raw, meta = synthetic()
    with pytest.raises(ValueError, match="duplicate scoped grid ID"):
        nsys.audit_sqlite(raw, meta)
    out = nsys.audit_sqlite(raw, meta, replay_grids=True)
    assert out["device_result"] == "inconclusive"
    assert out["import_conditions_missing"] == ["post_hoc_replay_grid_identity"]
    assert out["observed_attributed_intersection_ns"] == 36
    assert out["kernel_intersection_ns"] is None
    assert out["record_counts"]["replay_grid_identity"] == {
        "distinct_graphs": 1,
        "successful_replays": 2,
        "repeated_grids": 2,
        "subsequent_executions": 2,
    }
    check = census(raw, meta["capture"], out)
    assert check["kernel_counts"] == {"reader": 1, "qwen": 4, "unassigned": 0}
    assert check["graph_launches_with_attributed_children"] == 2
    assert list(map(sum, zip(*check["bins"], strict=True))) == [75, 64, 0, 36]
    with pytest.raises(ValueError, match="duplicate scoped grid ID"):
        nsys.audit_sqlite(raw, meta)


@pytest.mark.parametrize(
    "mutation",
    [
        f"UPDATE {K} SET gridId=71 WHERE correlationId=1",
        f"UPDATE {K} SET gridId=NULL WHERE gridId=71",
        f"UPDATE {K} SET gridId=0 WHERE gridId=71",
        f"UPDATE {K} SET graphId=NULL WHERE gridId=71",
        f"UPDATE {K} SET graphNodeId=0 WHERE gridId=71",
        f"UPDATE {K} SET gridId=74 WHERE start=110",
        f"UPDATE {K} SET graphId=8 WHERE start=110",
        f"UPDATE {K} SET graphNodeId=118 WHERE start=110",
        f"UPDATE {K} SET graphNodeId=116 WHERE start=110",
        f"UPDATE {K} SET streamId=8 WHERE start=110",
        f"UPDATE {K} SET blockX=3 WHERE start=110",
        f"UPDATE {K} SET contextId=3 WHERE start=110",
        f"UPDATE {K} SET demangledName=3 WHERE start=110",
        f"UPDATE {K} SET demangledName=53 WHERE gridId=72",
        f"UPDATE {K} SET end=82 WHERE start=52",
        f"UPDATE {K} SET correlationId=2 WHERE start=110",
        f"UPDATE {K} SET correlationId=1 WHERE start=110",
        f"UPDATE {K} SET start=105 WHERE start=110",
        f"DELETE FROM {K} WHERE start=110",
        f"DELETE FROM {K} WHERE correlationId=3",
        f"INSERT INTO {K} SELECT * FROM {K} WHERE start=110",
        f"INSERT INTO {K} SELECT * FROM {K} WHERE start=40",
        f"UPDATE {A} SET nameId=2 WHERE correlationId=3",
        f"UPDATE {A} SET returnValue=1 WHERE correlationId=3",
        f"UPDATE {A} SET globalTid={Q + 1} WHERE correlationId=3",
        f"UPDATE {A} SET globalTid={Q + 1} WHERE correlationId=3; UPDATE NVTX_EVENTS SET globalTid={Q + 1} WHERE start=73",
        f"INSERT INTO {A} SELECT * FROM {A} WHERE correlationId=3",
        "UPDATE NVTX_EVENTS SET text='openskydive.qwen' WHERE start=73",
        "UPDATE NVTX_EVENTS SET text='openskydive.reader.graph' WHERE start=73",
        "UPDATE NVTX_EVENTS SET end=89 WHERE start=73",
    ],
)
def test_replay_does_not_ignore_ambiguous_or_conflicting_execution(mutation):
    with pytest.raises(ValueError):
        nsys.audit_sqlite(*synthetic(mutation), replay_grids=True)


@pytest.mark.parametrize(
    "key", ["graph_node_level", "homogeneous_graph_launch_roles_verified"]
)
@pytest.mark.parametrize("value", [False, None])
def test_missing_graph_attestations_cannot_use_replay_mode(key, value):
    with pytest.raises(ValueError, match="requires node-level"):
        nsys.audit_sqlite(*synthetic(**{key: value}), replay_grids=True)


def test_missing_launch_is_visible_without_changing_frozen_importer():
    raw, meta = synthetic(
        f"""
        INSERT INTO NVTX_EVENTS VALUES(130,155,{Q},59,0,'openskydive.qwen.graph',NULL);
        INSERT INTO {A} VALUES(131,152,{Q},4,1,0);
        """,
        complete=False,
        lost_records=None,
    )
    with pytest.raises(ValueError, match="duplicate scoped grid ID"):
        launch_census(raw, meta)
    before = nsys.audit_sqlite(raw, meta, replay_grids=True)
    assert before["observed_attributed_intersection_ns"] == 36
    assert before["kernel_intersection_ns"] is None
    assert "record_loss_unknown" in before["import_conditions_missing"]
    assert launch_census(raw, meta, replay_grids=True) == {
        "successful_graph_api_rows": 3,
        "graph_launches_with_attributed_children": 2,
        "successful_graph_api_rows_without_attributed_children": 1,
        "unmatched_by_reason": {"no_valid_child_in_scope": 1},
    }
    assert nsys.audit_sqlite(raw, meta, replay_grids=True) == before


def test_count_rows_across_runtime_and_driver_without_guessing_correlation():
    raw, meta = synthetic(f"""
        INSERT INTO StringIds VALUES(5,'cuGraphLaunch_ptsz_v10000');
        CREATE TABLE {nsys.DRIVER} AS SELECT * FROM {A} WHERE 0;
        INSERT INTO {nsys.DRIVER} VALUES
            (30,35,{Q},4,5,0),(40,45,{Q},NULL,5,0),(45,49,{Q},0,5,0),
            (50,60,{Q},5,5,1),(3,10,{Q},6,5,0),(210,221,{Q},7,5,0),
            (11,12,{Q + (1 << 56)},8,5,0);
        INSERT INTO {A} VALUES(31,34,{Q},4,1,0),(10,15,{Q},9,1,0),(200,210,{Q},10,1,0);
        """)
    assert launch_census(raw, meta, replay_grids=True) == {
        "successful_graph_api_rows": 8,
        "graph_launches_with_attributed_children": 2,
        "successful_graph_api_rows_without_attributed_children": 6,
        "unmatched_by_reason": {
            "missing_correlation": 2,
            "ambiguous_correlation": 2,
            "no_valid_child_in_scope": 2,
        },
    }


@pytest.mark.parametrize(
    "mutation,reason",
    [
        (f"UPDATE {K} SET deviceId=1 WHERE correlationId=3", "no_valid_child_in_scope"),
        (
            f"UPDATE {K} SET globalPid=globalPid+(1<<56) WHERE correlationId=3",
            "no_valid_child_in_scope",
        ),
        (
            f"UPDATE {K} SET start=210,end=240 WHERE correlationId=3",
            "no_valid_child_in_scope",
        ),
        (f"UPDATE {K} SET end=NULL WHERE correlationId=3", "no_valid_child_in_scope"),
        (
            f"UPDATE {A} SET globalTid={Q + 1} WHERE correlationId=3",
            "unattributed_children",
        ),
        (f"INSERT INTO {A} VALUES(80,90,{Q},3,2,0)", "ambiguous_correlation"),
    ],
)
def test_only_valid_in_scope_children_are_matched(mutation, reason):
    raw, meta = synthetic(
        f"UPDATE {K} SET gridId=gridId+10 WHERE correlationId=3;{mutation}",
        complete=False,
    )
    assert launch_census(raw, meta) == {
        "successful_graph_api_rows": 2,
        "graph_launches_with_attributed_children": 1,
        "successful_graph_api_rows_without_attributed_children": 1,
        "unmatched_by_reason": {reason: 1},
    }


@pytest.mark.parametrize(
    "values",
    [
        f"9,11,{Q},4,1,0",
        f"207,215,{Q},4,1,0",
        f"10,10,{Q},4,1,0",
        f"11,14,{Q},4,1,NULL",
        f"11,14,{Q},4,222,0",
        "11,14,NULL,4,1,0",
    ],
)
def test_incomplete_api_inventory_never_converted_to_zero(values):
    with pytest.raises(ValueError):
        launch_census(
            *synthetic(f"INSERT INTO {A} VALUES({values})"), replay_grids=True
        )
