"""Frozen short overlap study. Public audit or local re-import of both traces."""

import argparse
import gzip
import json
import sqlite3
from contextlib import closing
from hashlib import sha256

from ..duplex.device_overlap_audit import typed_equal
from ..paired.evidence import digest, load, require, run_path, write
from ..paired.record import verify_rgb
from .archive import (
    COLLECTOR,
    RESULTS,
    _verify_startup,
    archived,
    check_phase,
    gather,
    tokenizer,
)
from .bins import ROLES, check_bins
from .device import diagnostics, local_report, snapshot
from .segments import invocations

NAME = "overlap01"
HOST_HASH = "ac7e6da7eb264e5796f9a288ba945b93ee702aee91c5d14f2929fab9de644981"
DEVICE_HASH = "9379c1bfdcbc7a4a422e4b159d4819ea4a19cc356884e7d883424f07a33d3fb9"
FAILED_HASH = "a7f37bf00f058f0eed08db0d3b2d9f0f4eb280c56d113e575daf5663557b25f7"
REVIEW = {
    "window05": "f1cd5578938f6cfe9c7f8c91747f27d536f3339d707aa33abe0895873a917df3",
    "window06": "a015969add0fcd23931c812d7700829756b1ca382fb45ad432ec16591db2e0f4",
}
DATABASE = {
    "window02": "4752360530539d9a79f75fde576aeda7b30abd74010ae5f841c8340f39585119",
    "window05": "89aee398d14a696f2d6ed09b6ff7a411f624fc0bb1e2b45a1ef96de2e9457c51",
    "window06": "5470ffa6f36f044b6ff80768f3e20f84432e91a94b7670d2d16d589cc21e0af9",
}
DEVICE = RESULTS / (NAME + "-device.json")
FAILED = RESULTS / (NAME + "-incomplete.json.gz")


def failed_attempt():
    p = run_path("window02")
    trace = run_path("trace-raw-window02")
    startup = load(p / "startup.json")
    for key in startup["rgb"]:
        verify_rgb(p / "images" / (key + ".png"), key)
    raw = snapshot(trace / "report.sqlite")
    require(sha256(raw).hexdigest() == DATABASE["window02"], "failed export changed")
    with closing(sqlite3.connect(":memory:")) as db:
        db.deserialize(raw)
        db.execute("PRAGMA trusted_schema=OFF")
        db.execute("PRAGMA query_only=ON")
        require(
            list(db.execute("SELECT text,eventType,end-start FROM NVTX_EVENTS"))
            == [("openskydive.measure", 59, 0)]
            and not db.execute(
                "SELECT 1 FROM sqlite_master WHERE name='CUPTI_ACTIVITY_KIND_KERNEL'"
            ).fetchone()
            and not (p / "measure.json").exists(),
            "unexpected failure evidence",
        )
    return {
        "id": "window02",
        "manifest": load(p / "manifest.json"),
        "startup": startup,
        "rows": [load(p / (k + ".json")) for k in ("warm1", "warm2")],
        "failure": {
            "exit": load(trace / "exit.json")["status"],
            "db_sha256": DATABASE["window02"],
            "report_sha256": digest(trace / "report.nsys-rep"),
            "zero_length_window": True,
            "kernel_table_present": False,
            "measurement": None,
            "kernel_intersection_ns": None,
        },
    }


def check_failed(data, attempt, tok=None):
    require(
        attempt["id"] == "window02"
        and attempt["startup"]["collector"] == COLLECTOR
        and data["runs"][0]["manifest"]["admitted_utc"]
        < attempt["manifest"]["admitted_utc"]
        < data["runs"][1]["manifest"]["admitted_utc"]
        and typed_equal(
            attempt["failure"],
            {
                "exit": 1,
                "db_sha256": DATABASE["window02"],
                "report_sha256": "22916004fba96c173f4cdc567af91026edf8553b46c234d2d91737cdb5d3c551",
                "zero_length_window": True,
                "kernel_table_present": False,
                "measurement": None,
                "kernel_intersection_ns": None,
            },
        ),
        "incomplete run identity or disposition",
    )
    jobs = _verify_startup(attempt, "graph", True, tok, earlier_collector=True)
    for row, item in zip(attempt["rows"], jobs[:2], strict=True):
        check_phase(row, item, tok)


def check_device(run, evidence):
    name = run["id"]
    row = run["rows"][-1]
    graph = row["mode"] == "graph"
    metrics = evidence["result"]
    flags = evidence["conditions"]
    inventory = evidence["inventory"]
    bins = evidence["occupancy"]
    counts = bins["kernel_counts"]
    n = len(row["qwen"]["ids"])
    require(
        name in REVIEW
        and metrics["run"] == name
        and metrics["mode"] == row["mode"]
        and row["marked"] is True
        and row["phase"] == "measure"
        and evidence["manifest_sha256"] == REVIEW[name]
        and evidence["db_sha256"] == DATABASE[name]
        and typed_equal(
            flags,
            {
                "complete": None,
                "concurrent_kernel_activity": None,
                "graph_node_level": True,
                "warmup_drained": True,
                "call_cap_hit": None,
                "lost_records": None,
                "diagnostics_reviewed": True,
                "time_alignment_verified": None,
                "homogeneous_graph_launch_roles_verified": True if graph else None,
            },
        )
        and evidence["diagnostics"]["possible_missing_cuda_events"] is True
        and evidence["diagnostics"]["possible_missing_nvtx_events"] is True
        and metrics["device_result"] == "inconclusive"
        and metrics["kernel_intersection_ns"] is None
        and metrics["host_marker_intersection_ns"] is None
        and metrics["nsys_clock"] == "nsys-export-ns"
        and metrics["evidence_kind"] == "normalized_profiler_export"
        and set(metrics["import_conditions_missing"])
        == {
            "capture_not_attested_complete",
            "concurrent_kernel_activity_not_verified",
            "call_cap_not_ruled_out",
            "export_time_alignment_not_verified",
            "record_loss_unknown",
            *({"post_hoc_replay_grid_identity"} if graph else set()),
        },
        "unverified capture presented as complete or wrong trace",
    )
    expected = {
        "openskydive.measure": 1,
        "openskydive.reader": len(row["reader"]),
        "openskydive.qwen": n + 1 if graph else 1,
    }
    if graph:
        expected["openskydive.qwen.graph"] = n
    require(
        typed_equal(inventory["markers"], expected)
        and typed_equal(
            inventory["stack_check"],
            {
                "threads": 3,
                "closed_ranges": sum(expected.values()),
                "native_depth_reported": False,
                "thread_order_matched": True,
            },
        )
        and set(counts) == set(ROLES)
        and all(type(v) is int and v >= 0 for v in counts.values())
        and inventory["kernel_scopes"] == {"included": sum(counts.values())}
        and metrics["unattributed_in_scope_records"]
        == counts["unassigned"]
        == sum(metrics["unknown_attribution"].values())
        and bins["graph_launches_with_attributed_children"] == (n if graph else 0)
        and bins["bin_fields_ns"] == [*ROLES, "reader_and_qwen"]
        and evidence["original_rejection"]
        == ("duplicate scoped grid ID" if graph else None),
        "marker or attributed kernel counts",
    )
    check_bins(bins["bins"], metrics)


def recompute(data):
    """Re-audit both reviewed, private SQLite files. Return no raw identities."""
    devices = []
    traces = {}
    for r in data["runs"]:
        name = r["id"]
        require(typed_equal(r, gather(name)), "private and public host evidence differ")
        if name in REVIEW:
            base = run_path("trace-raw-" + name)
            raw = snapshot(base / "report.sqlite")
            require(
                sha256(raw).hexdigest() == DATABASE[name], "private database digest"
            )
            devices.append(diagnostics(raw, load(base / "review.json")["capture"])[0])
            traces[name] = local_report(name, REVIEW[name])
            check_device(r, traces[name])
    require(
        len(devices) == 2 and devices[0] == devices[1],
        "device changed between profiles",
    )
    return {
        "format": "openskydive.overlap-device.v1",
        "traced_device_uuid_equal": True,
        "host_sha256": HOST_HASH,
        "incomplete_sha256": digest(FAILED),
        "profiles": traces,
    }


def check_study(*, create=False, local=False, tok=None):
    require(digest(RESULTS / (NAME + ".json.gz")) == HOST_HASH, "study host digest")
    data, report = archived(NAME, tok)
    if create:
        partial = failed_attempt()
        check_failed(data, partial, tok)
        with FAILED.open("xb") as out:
            out.write(
                gzip.compress(
                    json.dumps(
                        partial,
                        ensure_ascii=False,
                        allow_nan=False,
                        separators=(",", ":"),
                    ).encode(),
                    mtime=0,
                )
            )
        write(DEVICE, recompute(data))
    require(
        digest(DEVICE) == DEVICE_HASH and digest(FAILED) == FAILED_HASH,
        "study diagnostic digest",
    )
    saved = load(DEVICE)
    require(
        saved["format"] == "openskydive.overlap-device.v1"
        and saved["traced_device_uuid_equal"] is True
        and saved["host_sha256"] == HOST_HASH
        and saved["incomplete_sha256"] == digest(FAILED)
        and saved["profiles"].keys() == REVIEW.keys(),
        "study input identity",
    )
    partial = json.loads(gzip.decompress(FAILED.read_bytes()))
    check_failed(data, partial, tok)
    for run in data["runs"]:
        if run["startup"]["trace_requested"]:
            check_device(run, saved["profiles"][run["id"]])
    if local:
        require(typed_equal(partial, failed_attempt()), "failed run changed")
        require(typed_equal(saved, recompute(data)), "changed private re-import")
    saved["invocations"] = invocations(data, saved, local=local, create=create)
    return data, report, saved, partial


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--local", action="store_true", help="Re-import both private databases"
    )
    p.add_argument(
        "--tokens", action="store_true", help="Recheck actual local tokenizer"
    )
    a = p.parse_args()
    _, _, results, _ = check_study(local=a.local, tok=tokenizer() if a.tokens else None)
    for key, entry in results["profiles"].items():
        r = entry["result"]
        print(
            key,
            "observed ns",
            r["observed_attributed_intersection_ns"],
            "complete ns",
            json.dumps(r["kernel_intersection_ns"]),
        )
