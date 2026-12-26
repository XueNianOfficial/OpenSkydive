import json
import sqlite3

import pytest

from openskydive.duplex.device_overlap_audit import sha256
from openskydive.duplex.nsys_overlap import (
    FORMAT, CLOCK, audit_sqlite, main,
)

# Synthetic rows using documented Nsight Systems field names/types. No CUPTI,
# profiler, model, screen or device was used in these tests.
PID = (1 << 56) | (311 << 24)
OTHER_PID = (2 << 56) | (311 << 24)  # same OS PID bits, different host identity
READ_TID, QWEN_TID = PID | 11, PID | 22
WINDOW_TID = PID | 33
K = "CUPTI_ACTIVITY_KIND_KERNEL"
R = "CUPTI_ACTIVITY_KIND_RUNTIME"
D = "CUPTI_ACTIVITY_KIND_DRIVER"
G = "CUPTI_ACTIVITY_KIND_GRAPH_TRACE"

SCHEMA = f"""
CREATE TABLE StringIds(id INTEGER PRIMARY KEY, value TEXT);
CREATE TABLE NVTX_EVENTS(start INTEGER, end INTEGER, globalTid INTEGER,
  eventType INTEGER, domainId INTEGER, text TEXT, textId INTEGER, endGlobalTid INTEGER);
CREATE TABLE {R}(start INTEGER, end INTEGER, globalTid INTEGER,
  correlationId INTEGER, nameId INTEGER, returnValue INTEGER NOT NULL DEFAULT 0);
CREATE TABLE {D}(start INTEGER, end INTEGER, globalTid INTEGER,
  correlationId INTEGER, nameId INTEGER, returnValue INTEGER NOT NULL DEFAULT 0);
CREATE TABLE {K}(start INTEGER, end INTEGER, globalPid INTEGER,
  deviceId INTEGER, contextId INTEGER, streamId INTEGER, correlationId INTEGER, graphNodeId INTEGER);
"""


def fixture(change=None, **capture):
    db = sqlite3.connect(":memory:")
    try:
        db.executescript(SCHEMA)
        db.executemany("INSERT INTO StringIds VALUES (?,?)",
                       [(1, "cudaLaunchKernel_v7000"), (2, "cudaGraphLaunch"),
                        (3, "openskydive.qwen"), (4, "cudaEventRecord"),
                        (5, "cuLaunchKernelEx")])
        db.executemany("INSERT INTO NVTX_EVENTS VALUES (?,?,?,?,?,?,?,?)", [
            (100, 200, WINDOW_TID, 59, 0, "openskydive.measure", None, None),
            (110, 160, READ_TID, 59, 0, "openskydive.reader", None, READ_TID),
            (115, 150, QWEN_TID, 59, 0, None, 3, None)])
        db.executemany(f"INSERT INTO {R}(start,end,globalTid,correlationId,nameId) VALUES (?,?,?,?,?)",
                       [(120, 122, READ_TID, 7, 1), (123, 126, QWEN_TID, 8, 1)])
        db.executemany(f"INSERT INTO {K} VALUES (?,?,?,?,?,?,?,?)",
                       [(135, 165, PID, 0, 1, 1, 7, None),
                        (145, 175, PID, 0, 1, 2, 8, None)])
        if change is not None:
            change(db)
        raw = db.serialize()
    finally:
        db.close()
    meta = {"format": FORMAT, "db_sha256": sha256(raw), "evidence_kind": "synthetic_fixture",
            "run": "fixture-r01", "mode": "graph_stream",
            "capture": {"clock": CLOCK, "global_pid": PID, "device_id": 0, "nvtx_domain_id": 0,
                        "complete": True, "concurrent_kernel_activity": True,
                        "graph_node_level": True, "warmup_drained": True,
                        "call_cap_hit": False, "diagnostics_reviewed": True, "time_alignment_verified": True, "lost_records": 0,
                        "homogeneous_graph_launch_roles_verified": False, **capture}}
    return raw, meta


def run(sql=None, **capture):
    raw, meta = fixture((lambda db: db.executescript(sql)) if sql else None, **capture)
    return audit_sqlite(raw, meta)


def test_overlap_and_host_are_distinct_intervals():
    out = run()
    assert out["kernel_intersection_ns"] == 20
    assert out["reader_union_ns"] == out["qwen_union_ns"] == 30
    assert out["host_marker_intersection_ns"] == 35
    assert out["device_result"] == "synthetic_only"
    assert out["run"] == "fixture-r01" and out["mode"] == "graph_stream"
    assert out["window_duration_ns"] == 100


def test_actual_zero_is_distinct_from_simultaneous_host_markers():
    out = run(f"UPDATE {K} SET start=165,end=180 WHERE correlationId=8")
    assert out["kernel_intersection_ns"] == 0
    assert out["host_marker_intersection_ns"] == 35


def test_device_outlives_host_api_and_role_marker():
    out = run(f"UPDATE {K} SET start=155,end=220 WHERE correlationId=8")
    assert out["kernel_intersection_ns"] == 10
    assert out["qwen_union_ns"] == 45   # clipped at window end 200, not marker end 150


def test_scope_uses_device_ordinal_per_process_and_full_serialized_pid():
    out = run(f"""
        INSERT INTO {K} VALUES (135,165,{PID},1,1,1,7,NULL);
        INSERT INTO {K} VALUES (135,165,{OTHER_PID},0,1,1,7,NULL);
        INSERT INTO {R}(start,end,globalTid,correlationId,nameId) VALUES (130,132,{OTHER_PID | 11},7,1);
    """)
    assert out["kernel_intersection_ns"] == 20
    assert out["record_counts"]["scope_excluded"] == 2


def test_context_stream_ids_are_scoped():
    out = run(f"UPDATE {K} SET contextId=2,streamId=1 WHERE correlationId=8")
    assert out["kernel_intersection_ns"] == 20
    with pytest.raises(ValueError, match="single execution stream"):
        run(f"UPDATE {K} SET streamId=1 WHERE correlationId=8")


def test_duplicate_api_correlation_in_same_process_is_unknown():
    out = run(f"INSERT INTO {R}(start,end,globalTid,correlationId,nameId) VALUES (121,122,{READ_TID},7,1)")
    assert out["kernel_intersection_ns"] is None
    assert out["unknown_attribution"] == {"ambiguous_api": 1}


def test_runtime_and_driver_candidates_are_not_silently_preferred():
    out = run(f"INSERT INTO {D}(start,end,globalTid,correlationId,nameId) VALUES (121,122,{READ_TID},7,5)")
    assert out["kernel_intersection_ns"] is None
    assert out["unknown_attribution"] == {"ambiguous_api": 1}


def test_driver_only_launch_is_supported():
    out = run(f"INSERT INTO {D}(start,end,globalTid,correlationId,nameId) SELECT start,end,globalTid,correlationId,5 FROM {R}; DELETE FROM {R};")
    assert out["kernel_intersection_ns"] == 20


@pytest.mark.parametrize("api_name", ["cudaLaunchKernel_ptsz_v7000", "cudaLaunchKernelExC_v11060",
                                      "__cudaLaunchKernel_ptsz_v13000", "cuLaunchKernelEx_ptsz"])
def test_real_cuda_callback_spellings(api_name):
    raw, meta = fixture(lambda db: db.execute("UPDATE StringIds SET value=? WHERE id=1", (api_name,)))
    assert audit_sqlite(raw, meta)["kernel_intersection_ns"] == 20


def test_api_on_unmarked_thread_does_not_inherit_nearby_wall_marker():
    out = run(f"UPDATE {R} SET globalTid={PID | 99} WHERE correlationId=7")
    assert out["kernel_intersection_ns"] is None
    assert out["unknown_attribution"] == {"missing_role_range": 1}


def test_api_must_be_a_kernel_launch():
    out = run(f"UPDATE {R} SET nameId=4 WHERE correlationId=7")
    assert out["kernel_intersection_ns"] is None
    assert out["unknown_attribution"] == {"non_kernel_launch_api": 1}


def test_api_time_must_precede_kernel_execution():
    out = run(f"UPDATE {R} SET start=136,end=137 WHERE correlationId=7")
    assert out["kernel_intersection_ns"] is None
    assert out["unknown_attribution"] == {"invalid_api": 1}


def test_peer_prewindow_launch_and_role_cannot_attribute_retained_kernel():
    out = run(f"UPDATE NVTX_EVENTS SET start=60,end=90 WHERE globalTid={READ_TID}; "
              f"UPDATE {R} SET start=65,end=70 WHERE correlationId=7")
    assert out["kernel_intersection_ns"] is None
    assert out["device_result"] == "inconclusive"
    assert out["unknown_attribution"] == {"api_outside_measurement_window": 1}
    assert out["observed_attributed_intersection_ns"] is None
    assert out["observed_host_marker_intersection_ns"] is None


@pytest.mark.parametrize("a,b", [(90, 160), (110, 210)])
def test_role_range_crossing_measurement_window_is_unknown(a, b):
    out = run(f"UPDATE NVTX_EVENTS SET start={a},end={b} WHERE globalTid={READ_TID}")
    assert out["kernel_intersection_ns"] is None
    assert out["unknown_attribution"] == {"role_outside_measurement_window": 1}
    assert "role_marker_crosses_measurement_window" in out["import_conditions_missing"]


def test_api_crossing_left_and_right_measurement_bounds_is_unknown():
    left = run(f"UPDATE NVTX_EVENTS SET start=90,end=160 WHERE globalTid={READ_TID}; "
               f"UPDATE {R} SET start=95,end=105 WHERE correlationId=7")
    right = run(f"UPDATE NVTX_EVENTS SET start=185,end=210 WHERE globalTid={QWEN_TID}; "
                f"UPDATE {R} SET start=190,end=205 WHERE correlationId=8; "
                f"UPDATE {K} SET start=195,end=215 WHERE correlationId=8")
    for out in (left, right):
        assert out["kernel_intersection_ns"] is None
        assert out["unknown_attribution"] == {"api_outside_measurement_window": 1}


def test_exact_api_and_role_window_boundaries_are_accepted():
    out = run(f"UPDATE NVTX_EVENTS SET start=100,end=160 WHERE globalTid={READ_TID}; "
              f"UPDATE {R} SET start=100,end=101 WHERE correlationId=7; "
              f"UPDATE NVTX_EVENTS SET start=185,end=200 WHERE globalTid={QWEN_TID}; "
              f"UPDATE {R} SET start=190,end=200 WHERE correlationId=8; "
              f"UPDATE {K} SET start=195,end=210 WHERE correlationId=8")
    assert out["kernel_intersection_ns"] == 0


def test_unrelated_pre_window_marker_without_retained_launch_is_excluded():
    out = run(f"INSERT INTO NVTX_EVENTS VALUES (60,90,{PID | 99},59,0,"
              "'openskydive.reader',NULL,NULL)")
    assert out["kernel_intersection_ns"] == 20


def test_same_thread_conflicting_stage_labels():
    out = run(f"INSERT INTO NVTX_EVENTS VALUES(111,155,{READ_TID},59,0,'openskydive.qwen',NULL,NULL)")
    assert out["kernel_intersection_ns"] is None
    assert out["unknown_attribution"] == {"ambiguous_role_range": 1}


def test_partial_same_thread_role_is_unreliable():
    out = run(f"INSERT INTO NVTX_EVENTS VALUES(121,149,{READ_TID},59,0,'openskydive.qwen',NULL,NULL)")
    assert out["kernel_intersection_ns"] is None
    assert out["unknown_attribution"] == {"partial_role_range": 1}


def test_nonzero_launch_return_is_unreliable():
    out = run(f"UPDATE {R} SET returnValue=1 WHERE correlationId=7")
    assert out["kernel_intersection_ns"] is None
    assert out["unknown_attribution"] == {"invalid_api": 1}


def test_marker_from_wrong_domain_never_attributes():
    out = run(f"UPDATE NVTX_EVENTS SET domainId=27 WHERE globalTid={READ_TID}")
    assert out["kernel_intersection_ns"] is None
    assert out["unknown_attribution"] == {"missing_role_range": 1}


@pytest.mark.parametrize("alter", ["eventType=34", "end=NULL", "domainId=NULL", f"endGlobalTid={QWEN_TID}",
                                  "textId=3"])
def test_bad_marker_does_not_create_role_evidence(alter):
    out = run(f"UPDATE NVTX_EVENTS SET {alter} WHERE globalTid={READ_TID}")
    assert out["kernel_intersection_ns"] is None
    assert "malformed_role_or_window_markers" in out["import_conditions_missing"]


def test_exactly_one_closed_measurement_marker():
    with pytest.raises(ValueError, match="exactly one"):
        run(f"INSERT INTO NVTX_EVENTS VALUES (105,195,{WINDOW_TID},59,0,'openskydive.measure',NULL,NULL)")
    with pytest.raises(ValueError, match="exactly one"):
        run(f"UPDATE NVTX_EVENTS SET eventType=34 WHERE globalTid={WINDOW_TID}")


@pytest.mark.parametrize("changes,reason", [
    ({"complete": None}, "capture_not_attested_complete"),
    ({"complete": False}, "capture_not_attested_complete"),
    ({"concurrent_kernel_activity": False}, "concurrent_kernel_activity_not_verified"),
    ({"graph_node_level": False}, "graph_node_level_not_verified"),
    ({"warmup_drained": False}, "warmup_not_verified"),
    ({"call_cap_hit": True}, "call_cap_not_ruled_out"),
    ({"call_cap_hit": None}, "call_cap_not_ruled_out"),
    ({"diagnostics_reviewed": False}, "capture_diagnostics_not_reviewed"),
    ({"time_alignment_verified": None}, "export_time_alignment_not_verified"),
    ({"lost_records": None}, "record_loss_unknown"),
    ({"lost_records": 2}, "lost_records"),
])
def test_capture_attestations_never_infer_missing_is_zero(changes, reason):
    out = run(**changes)
    assert out["kernel_intersection_ns"] is None
    assert out["observed_attributed_intersection_ns"] == 20
    assert reason in out["import_conditions_missing"]


@pytest.mark.parametrize("assignment", ["globalPid=NULL", "deviceId=NULL", "start=0,end=0"])
def test_unusable_scope_or_timestamps_are_unknown(assignment):
    out = run(f"INSERT INTO {K} VALUES (130,150,{PID},0,1,4,7,NULL); UPDATE {K} SET {assignment} WHERE streamId=4")
    assert out["kernel_intersection_ns"] is None


def test_empty_or_missing_kernel_table_not_measured_zero():
    empty = run(f"DELETE FROM {K}")
    assert empty["kernel_intersection_ns"] is None
    assert empty["device_result"] == "inconclusive"
    assert empty["observed_attributed_intersection_ns"] is None
    assert "empty_kernel_records" in empty["conditions_missing"]
    missing = run(f"DROP TABLE {K}")
    assert missing["kernel_intersection_ns"] is None
    assert "kernel_table_missing" in missing["import_conditions_missing"]


def test_schema_without_graph_presence_rejected():
    with pytest.raises(ValueError, match="graphNodeId"):
        run(f"ALTER TABLE {K} DROP COLUMN graphNodeId")


def test_graph_id_without_node_is_unknown_even_with_direct_launch_tag():
    out = run(f"ALTER TABLE {K} ADD COLUMN graphId INTEGER; UPDATE {K} SET graphId=99 WHERE correlationId=8")
    assert out["kernel_intersection_ns"] is None
    assert out["unknown_attribution"] == {"missing_graph_node": 1}


def test_duplicate_scoped_grid_id_rejected_when_present():
    with pytest.raises(ValueError, match="duplicate scoped grid"):
        run(f"ALTER TABLE {K} ADD COLUMN gridId INTEGER; UPDATE {K} SET gridId=777")
    out = run(f"ALTER TABLE {K} ADD COLUMN gridId INTEGER; UPDATE {K} SET gridId=correlationId")
    assert out["kernel_intersection_ns"] == 20


def test_graph_creation_api_correlation_does_not_attribute_replay_child():
    out = run(f"UPDATE {K} SET graphNodeId=99 WHERE correlationId=8")
    assert out["kernel_intersection_ns"] is None
    assert out["unknown_attribution"] == {"graph_child_unattributed": 1}


def graph_sql():
    return f"""
        UPDATE {K} SET graphNodeId=99 WHERE correlationId=8;
        INSERT INTO {K} VALUES (150,180,{PID},0,1,3,8,100);
        UPDATE {R} SET nameId=2 WHERE correlationId=8;
        UPDATE NVTX_EVENTS SET text='openskydive.qwen.graph',textId=NULL WHERE globalTid={QWEN_TID}
    """


def test_verified_graph_children_share_launch_correlation_but_union_intervals():
    out = run(graph_sql(), homogeneous_graph_launch_roles_verified=True)
    assert out["record_counts"]["graph_children"] == 2
    assert out["qwen_union_ns"] == 35  # not 30+30 when children overlap
    assert out["kernel_intersection_ns"] == 20


def test_graph_callback_ptsz_version_is_supported():
    out = run(graph_sql() + "; UPDATE StringIds SET value='cudaGraphLaunch_ptsz_v10000' WHERE id=2",
              homogeneous_graph_launch_roles_verified=True)
    assert out["kernel_intersection_ns"] == 20


def test_graph_requires_explicit_whole_executable_role_attestation():
    out = run(graph_sql())
    assert out["kernel_intersection_ns"] is None
    assert out["unknown_attribution"] == {"graph_child_unattributed": 2}


def test_graph_launch_tag_cannot_replace_actual_graph_child_record():
    out = run(graph_sql() + f"; UPDATE {K} SET graphNodeId=NULL WHERE correlationId=8",
              homogeneous_graph_launch_roles_verified=True)
    assert out["kernel_intersection_ns"] is None
    assert out["unknown_attribution"] == {"non_kernel_launch_api": 2}


def test_graph_level_envelope_not_kernel_evidence():
    out = run(f"""
        CREATE TABLE {G}(start INTEGER,end INTEGER,globalPid INTEGER,deviceId INTEGER);
        INSERT INTO {G} VALUES(125,190,{PID},0);
    """)
    assert out["kernel_intersection_ns"] is None
    assert out["observed_attributed_intersection_ns"] == 20
    assert out["record_counts"]["graph_level_intervals"] == 1


def test_drop_or_clipped_records_outside_window_dont_change_selected_overlap():
    out = run(f"""
        INSERT INTO {K} VALUES(10,90,{PID},0,1,1,123,NULL);
        INSERT INTO {K} VALUES(205,240,{PID},0,1,1,123,NULL);
        CREATE TABLE {G}(start INTEGER,end INTEGER,globalPid INTEGER,deviceId INTEGER);
        INSERT INTO {G} VALUES(10,90,{PID},0);
    """)
    assert out["kernel_intersection_ns"] == 20
    assert out["record_counts"]["outside_window"] == 2


def test_manifest_and_input_are_bound_and_clock_domain_explicit():
    raw, m = fixture()
    for bad, regex in [(dict(m, db_sha256="0"*64), "digest"),
                       ({**m, "capture": {**m["capture"], "clock": "perf_counter_ns"}}, "non-export"),
                       ({**m, "capture": {**m["capture"], "global_pid": 311}}, "serialized")]:
        with pytest.raises(ValueError, match=regex):
            audit_sqlite(raw, bad)
    with pytest.raises(ValueError, match="SQLite main"):
        audit_sqlite(b"not a database", m)


def test_real_label_changes_only_conditional_qualification():
    raw, meta = fixture()
    meta["evidence_kind"] = "nsys_sqlite_export"
    out = audit_sqlite(raw, meta)
    assert out["kernel_intersection_ns"] == 20
    assert out["device_result"] == "conditional_on_independently_verified_export"


def test_cli_verifies_manifest_and_does_not_mutate_input(tmp_path, capsys):
    raw, meta = fixture()
    path = tmp_path / "trace.sqlite"
    path.write_bytes(raw)
    metadata = tmp_path / "capture.json"
    b = json.dumps(meta).encode()
    metadata.write_bytes(b)
    argv = [str(path), str(metadata), "--manifest-sha256", sha256(b)]
    main(argv)
    out = json.loads(capsys.readouterr().out)
    assert out["kernel_intersection_ns"] == 20
    assert out["manifest_sha256"] == sha256(b)
    assert path.read_bytes() == raw
    (tmp_path / "trace.sqlite-wal").touch()
    with pytest.raises(SystemExit, match="2"):
        main(argv)
    assert "checkpointed" in capsys.readouterr().err


def test_cli_rejects_modified_manifest(tmp_path, capsys):
    raw, meta = fixture()
    path = tmp_path / "trace.sqlite"
    path.write_bytes(raw)
    mpath = tmp_path / "capture.json"
    mpath.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(SystemExit, match="2"):
        main([str(path), str(mpath), "--manifest-sha256", "0"*64])
    assert "manifest digest mismatch" in capsys.readouterr().err


@pytest.mark.parametrize("field", ["run", "mode"])
@pytest.mark.parametrize("bad", [None, "", "path/private", "white space", True])
def test_nsys_manifest_identity_required_and_typed(field, bad):
    raw, meta = fixture()
    meta[field] = bad
    with pytest.raises(ValueError, match="invalid measurement"):
        audit_sqlite(raw, meta)
    del meta[field]
    with pytest.raises(ValueError, match="invalid measurement"):
        audit_sqlite(raw, meta)


def test_nsys_cli_does_not_echo_missing_manifest_or_database_path(tmp_path, capsys):
    missing = tmp_path / "private_manifest_marker_file.json"
    with pytest.raises(SystemExit, match="2"):
        main([str(missing), str(missing), "--manifest-sha256", "0"*64])
    err = capsys.readouterr().err
    assert missing.name not in err and str(missing) not in err
    assert "local input could not be read" in err
    raw, meta = fixture()
    manifest_path = tmp_path / "manifest.json"
    data = json.dumps(meta).encode()
    manifest_path.write_bytes(data)
    with pytest.raises(SystemExit, match="2"):
        main([str(missing), str(manifest_path), "--manifest-sha256", sha256(data)])
    err = capsys.readouterr().err
    assert str(missing) not in err and missing.name not in err
    assert "local input could not be read" in err
