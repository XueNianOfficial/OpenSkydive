"""Local-only workload completion, GPU mapping and profiler file checks."""

import os
import re
import sqlite3
import subprocess
from contextlib import closing
from pathlib import Path
from uuid import UUID

from ..duplex import nsys_overlap as bridge
from ..duplex.device_overlap_audit import typed_equal
from ..paired.evidence import digest, require
from . import PHASES
from .disclosure import fields, fingerprint, strict_json
from .supervise import SESSION

# Historical observations lack an independent process exit record. Accept
# these exact inputs solely for historical replay. Never issue a new receipt.
HISTORY = {
    "window01": "cc4b8f64e183015515c88a99a52cca596dbfc495257d600e7a48489146179f02",
    "window05": "09a8be322069ef064fa414f36b4c884fe540525a4d066e7de2ff359e17dc78a0",
    "window06": "1aad7ed8f2aabc6e02c575f74ba488c1e7e0ed10e9206f12847d11084fcc2542",
    "window07": "6518fae1934addd7a639ffa083a82469925ca932b4dcec83e9a0983844ed748d",
}
HISTORICAL_EXPORTS = {
    "window05": {
        "report.sqlite": "89aee398d14a696f2d6ed09b6ff7a411f624fc0bb1e2b45a1ef96de2e9457c51",
        "report.nsys-rep": "f7d95c15b93434f0ffac0be74a0e4707bcc9df7ec3740b5a56f02b20e6434944",
    },
    "window06": {
        "report.sqlite": "5470ffa6f36f044b6ff80768f3e20f84432e91a94b7670d2d16d589cc21e0af9",
        "report.nsys-rep": "a3b5ffdee899bc3ff4b063f301857d59c12ecd822ae1cb5a3c2726ba1eb6d80d",
    },
}


def private(path):
    require(path.is_file(), "missing private evidence")
    return strict_json(path.read_bytes())


def uuid_text(value):
    """The CUDA runtime and SMI expose UUIDs in different wrappers."""
    return str(UUID(str(value).removeprefix("GPU-")))


def physical_zero():
    lines = (
        subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader,nounits"],
            text=True,
            timeout=10,
        )
        .strip()
        .splitlines()
    )
    require(len(lines) == 1, "this study requires exactly one physical board")
    index, value = [s.strip() for s in lines[0].split(",")]
    require(
        index == "0" and value == "GPU-" + uuid_text(value), "invalid admission device"
    )
    require(
        os.environ.get("CUDA_VISIBLE_DEVICES", value) == value,
        "respect existing CUDA visibility; cannot confirm physical card zero",
    )
    return value


def bind_cuda(launch, cuda):
    """Run after idle admission, before models, graph creation or measured work."""
    physical = physical_zero()
    require(
        launch["device"] == os.environ.get("CUDA_VISIBLE_DEVICES") == physical
        and cuda.device_count() == 1
        and cuda.current_device() == 0
        and uuid_text(cuda.get_device_properties(0).uuid) == uuid_text(physical),
        "logical CUDA device differs from the admitted physical card",
    )
    return physical


def host_hashes(folder):
    return {
        key: digest(folder / (key + ".json"))
        for key in ("manifest", "startup", *PHASES)
    }


def finished(folder):
    token = os.environ.get(SESSION, "")
    require(re.fullmatch("[0-9a-f]{32}", token), "missing supervisor session")
    return {"session": token, "pid": os.getpid(), "host": host_hashes(folder)}


def snapshot(path):
    require(
        not any(Path(str(path) + ext).exists() for ext in ("-wal", "-journal", "-shm")),
        "open SQLite export or sidecar",
    )
    require(path.is_file(), "missing SQLite export")
    with path.open("rb") as f:
        raw = f.read(bridge.MAX_SQLITE_BYTES + 1)
    require(
        len(raw) <= bridge.MAX_SQLITE_BYTES and raw.startswith(b"SQLite format 3\x00"),
        "expected a short SQLite export",
    )
    return raw


def exports(logs, proc, run):
    """Check closed files and target identity. This cannot attest event coverage."""
    from .device import inspect

    report = logs / "report.nsys-rep"
    db_path = logs / "report.sqlite"
    if not run["startup"]["trace_requested"]:
        require(
            not any(p.exists() for p in (report, db_path, logs / "nvtx.json")),
            "unexpected profiler output in control",
        )
        return {}
    require(
        report.is_file()
        and report.stat().st_size > 64
        and (logs / "nvtx.json").is_file(),
        "missing profiler report or backend markers",
    )
    with report.open("rb") as f:
        require(
            f.read(64).startswith(b"NVIDIA Tegra Profiler Report "),
            "invalid profiler file",
        )
    raw = snapshot(db_path)
    try:
        with closing(sqlite3.connect(":memory:")) as db:
            db.deserialize(raw)
            db.execute("PRAGMA trusted_schema=OFF")
            db.execute("PRAGMA query_only=ON")
            require(
                db.execute("PRAGMA quick_check").fetchall() == [("ok",)],
                "invalid SQLite export",
            )
            tables = bridge.tables(db)
            require(
                {bridge.KERNEL, "NVTX_EVENTS", "TARGET_INFO_CUDA_DEVICE", "StringIds"}
                <= tables
                and {bridge.RUNTIME, bridge.DRIVER} & tables,
                "incomplete profiler tables",
            )
            devices = list(
                bridge.rows(
                    db, tables, "TARGET_INFO_CUDA_DEVICE", ("cudaId", "pid", "uuid")
                )
            )
            require(
                len(devices) == 1
                and all(type(x) is int for x in devices[0][:2])
                and devices[0][:2] == (0, proc["pid"])
                and (
                    "uuid" not in proc
                    or uuid_text(devices[0][2]) == uuid_text(proc["uuid"])
                ),
                "profiler device or process mismatch",
            )
        records = private(logs / "nvtx.json")
        require(type(records) is list and records, "missing native marker returns")
        _, inventory = inspect(
            raw,
            proc,
            backend=records,
            mode=run["startup"]["mode"],
            steps=len(run["rows"][-1]["qwen_cuda"]),
        )
        stack = inventory.get("stack_check")
        require(
            type(stack) is dict
            and stack.get("thread_order_matched") is True
            and stack.get("threads") == 3
            and stack.get("closed_ranges") == len(records) // 2,
            "missing NVTX stack check",
        )
    except sqlite3.Error as exc:
        raise ValueError("unreadable profiler export") from exc
    return {report.name: digest(report), db_path.name: bridge.sha256(raw)}


def verify_completion(folder, logs, run, *, sealing=False):
    require(
        typed_equal(private(logs / "exit.json"), {"status": 0})
        and not (logs / "error.log").exists(),
        "unsuccessful launcher or reported workload error",
    )
    proc = private(logs / "process.json")
    historical = run["id"] in HISTORY
    fields(proc, {"pid", "device"} if historical else {"pid", "device", "uuid"})
    require(
        type(proc["pid"]) is int and proc["pid"] > 0 and typed_equal(proc["device"], 0),
        "invalid worker",
    )
    traced = run["startup"]["trace_requested"]
    require(type(traced) is bool, "unconfirmed profiler choice")
    if historical:
        require(
            not sealing
            and fingerprint(run) == HISTORY[run["id"]]
            and exports(logs, proc, run) == HISTORICAL_EXPORTS.get(run["id"], {}),
            "unrecognized historical attempt",
        )
        return None
    launch = private(logs / "launcher.json")
    child = private(logs / "child-exit.json")
    done = private(logs / "finished.json")
    fields(child, {"status", "session"})
    fields(done, {"session", "pid", "host"})
    require(
        typed_equal(child["status"], 0)
        and re.fullmatch("[0-9a-f]{32}", child["session"])
        and child["session"] == done["session"]
        and typed_equal(done["pid"], proc["pid"])
        and done["host"] == host_hashes(folder)
        and launch["device"] == proc["uuid"] == "GPU-" + uuid_text(proc["uuid"])
        and launch["version"] == run["startup"]["nsys_version"]
        and launch["mode"] == run["startup"]["mode"]
        and launch["traced"] is traced,
        "workload failed, incomplete, or unbound",
    )
    seal = {
        "evidence": fingerprint(run),
        "files": exports(logs, proc, run),
        "private": {
            key: digest(logs / key)
            for key in [
                "launcher.json",
                "exit.json",
                "child-exit.json",
                "finished.json",
                "process.json",
                *(["nvtx.json"] if traced else []),
            ]
        },
    }
    if not sealing:
        require(
            typed_equal(private(logs / "completion.json"), seal),
            "changed completion evidence",
        )
    return seal
