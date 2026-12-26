"""Replay pulse05 with the original timing, identities and all 78 input digests.

Only the isolated study has a subscriber. Keeping it separate from the passive
archive prevents a second consumer or a synthetic observation from being
attributed to pulse01–03.
"""

import argparse
import gzip
import json
import re
from datetime import UTC, datetime, timedelta
from itertools import pairwise
from math import isfinite

from ..duplex.device_overlap_audit import typed_equal
from ..online.publication_study import raw_digest
from ..overlap.disclosure import (
    REVIEWED_SOURCES,
    STATIC,
    fields,
    fingerprint,
    manifest_fields,
    strict_json,
)
from ..overlap.proof import private, uuid_text
from ..paired import ROOT
from ..paired.cases import ORDER_SEED
from ..paired.evidence import digest, identify, require, run_path, write
from ..paired.exposure import MAX_GAP_NS, stamp_ns
from ..paired.hardware import Board
from .channels import read_channels, sensitivity, states
from .consumption_detail import summarize
from .consumption_plan import (
    ARGS,
    NAME,
    ORDER,
    PROTOCOL,
    RETRY,
    SCOPE,
    SUITE,
    check_revision,
    design,
    evidence_names,
    warmups,
)
from .consumption_score import analyze, score_trial
from .followup import compare
from .pixels import check_images
from .process import verify_direct
from .review import counts, images_by_state

COLLECTOR = "caad36c0274474e28413714a9ef89ae693b872b3"
INVENTORY = "1572ec86fbdaeeb8347d0842d85e71b69dd46a63b1b37aea3104752717b78e8b"
MODELS = "f4f5a6c939835cd6824f1b0569462bb61eea2a4ea83196d74c173ba103f709d1"
IMPORTS = "911364829643aa17abff88d9b4bc16005f432c5c765bd32e503a8591f4a97330"
INPUTS = "913e0bd2030759255f33d740e0809740bc1c500aab90b7b43b37f73c6b457815"
SLOT = ("2026-12-26T12:46:00+00:00", "2026-12-26T12:58:00+00:00")
RAW_PIN = "dbde203691edf781a5c071cda6732376fc9b65190ba8c21f6aa5071b0bf971b0"
REPORT_PIN = "cdd394cdd60537ac9dd243eb3f09c2d0eb635e2ade2a870ba89c93f204c49a38"
ARCHIVE = ROOT / "research" / "transient"
FORMAT = "openskydive.pulse-consumption.v1"
SCHEMA = "openskydive.pulse-consumption-results.v1"
ROW = {
    "command",
    "goal",
    "language_error",
    "background_at",
    "expected_centers",
    "windows",
    "observed_ms",
    "timings",
    "producer",
    "captures",
    "readings",
    "reads",
    "boundaries",
    "decoding",
    "bindings",
    "effects",
    "receipts",
    "demands",
    "rejects",
    "publications",
    "subscription",
}


def stamp(value):
    require(
        type(value) is str
        and re.fullmatch(
            r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{6})?\+00:00", value
        ),
        "expected a UTC receipt timestamp",
    )
    result = datetime.fromisoformat(value)
    require(result.tzinfo == UTC, "non-UTC process record")
    return result


def numbers(values):
    return all(type(x) in (float, int) and isfinite(x) and x >= 0 for x in values)


def check_environment(meta, jobs, *, git=False):
    manifest, startup, post = (meta[k] for k in ("manifest", "startup", "postflight"))
    manifest_fields(manifest, REVIEWED_SOURCES)
    files = post["inventory"]
    require(
        manifest["scope"] == SCOPE
        and manifest["suite"] == SUITE
        and typed_equal(manifest["order_seed"], ORDER_SEED)
        and typed_equal(manifest["order"], design())
        and fingerprint({k: manifest[k] for k in ("python", *STATIC)}) == MODELS
        and fingerprint(files) == INVENTORY
        and len(files) == 324
        and manifest["sources"].items() <= files.items(),
        "collector, runtime, model identity or design changed",
    )
    if git:
        check_revision(COLLECTOR, files)
    imports = post["imports"]
    require(
        type(imports) is list
        and fingerprint(imports) == IMPORTS
        and imports == sorted(set(imports))
        and set(imports) <= files.keys()
        and {
            "openskydive/transient/consumer.py",
            "openskydive/transient/consumption_run.py",
            "openskydive/transient/consumption_plan.py",
            "openskydive/transient/process.py",
            "openskydive/relay/model.py",
            "openskydive/paired/bridge.py",
            "openskydive/duplex/streams.py",
            "openskydive/atlas/semantic.py",
            "openskydive/studio/capture.py",
        }
        <= set(imports),
        "unreviewed import set",
    )
    idle = manifest["idle"]
    require(
        type(idle) is list
        and len(idle) >= 7
        and all(
            type(t) in (int, float)
            and isfinite(t)
            and type(u) is type(f) is int
            and 0 <= u <= 100
            and f > 0
            for t, u, f in idle
        )
        and all(a[0] < b[0] for a, b in pairwise(idle))
        and idle[-1][0] == 0
        and idle[-7][0] <= -30
        and all(u <= 15 and f >= 20480 for _, u, f in idle[-7:]),
        "incomplete cold admission",
    )
    timers = ("vision_load_ms", "qwen_load_ms", "cold_generate_ms")
    fields(startup, (*timers, "raw", "edge"))
    require(
        numbers(startup[k] for k in timers)
        and all(startup[k] > 0 for k in timers)
        and startup["edge"] == "159.0.4402.78"
        and startup["raw"] == ["相机|主页"],
        "unreviewed startup",
    )
    fields(
        post,
        (
            "inventory",
            "imports",
            "net",
            "settings",
            "before_request",
            "bound_utc",
            "ended_utc",
        ),
    )
    require(
        typed_equal(
            post["settings"],
            {
                "torch_threads": 1,
                "omp_threads": "1",
                "mkl_threads": "1",
                "offline": "1",
            },
        )
        and typed_equal(
            post["net"], {"dtype": "bfloat16", "attention": "sdpa", "devices": 1}
        )
        and type(post["before_request"]) is list,
        "changed inference configuration",
    )
    for item, check in zip(jobs, post["before_request"], strict=True):
        fields(check, ("run", "age_ms", "sample"))
        sample = check["sample"]
        require(
            check["run"] == item["run"]
            and type(sample) is list
            and len(sample) == 5
            and numbers([check["age_ms"], *sample])
            and sample[0] <= 100
            and check["age_ms"] <= 3000
            and not Board.under_pressure([0, *sample]),
            "missing, reordered or pressured pre-request check",
        )


def public_receipt(logs):
    """Retain the facts checked on the private machine and no device or process IDs."""
    names = ("launch", "started", "child", "exit")
    files = {k: logs / (k + ".json") for k in names}
    a, s, c, b = (private(p) for p in files.values())
    accepted = private(logs / "accepted.json")
    fields(
        a,
        (
            "start",
            "preflight",
            "args",
            "session",
            "device",
            "supervisor_pid",
            "runtime",
        ),
    )
    worker = ("session", "pid", "parent_pid", "created", "runtime")
    fields(s, (*worker, "verified_utc"))
    fields(c, (*worker, "device", "postflight", "files"))
    parent = ("session", "pid", "supervisor_pid", "created")
    fields(b, (*parent, "status", "end", "head", "files"))
    fields(accepted, (*parent, "accepted_utc", "receipts"))
    verify_direct(a, s, c, b)
    # FILETIME is the 100 ns creation time queried through the live handle.
    # Keep both it and the runtime/path digest on the collecting machine.
    created = datetime(1601, 1, 1, tzinfo=UTC) + timedelta(
        microseconds=b["created"] // 10
    )
    require(
        stamp(a["start"]) <= created <= stamp(s["verified_utc"])
        and typed_equal({k: accepted[k] for k in parent}, {k: b[k] for k in parent})
        and accepted["receipts"] == {k: digest(path) for k, path in files.items()}
        and a["device"] == c["device"] == "GPU-" + uuid_text(a["device"])
        and c["postflight"] == b["files"].get("postflight.json")
        and b["files"] == c["files"]
        and b["files"].keys() == evidence_names()
        and all(
            type(v) is str and re.fullmatch("[0-9a-f]{64}", v)
            for v in b["files"].values()
        ),
        "inconsistent private process or device identity",
    )
    return {
        "start": a["start"],
        "verified_utc": s["verified_utc"],
        "accepted_utc": accepted["accepted_utc"],
        "args": a["args"],
        "preflight": a["preflight"],
        "exit": {k: b[k] for k in ("status", "end", "head", "files")},
        "local_direct_process_verified": True,
    }


def original_docs(meta, rows):
    return {
        "manifest.json": meta["manifest"],
        "warmup.json": meta["startup"],
        "postflight.json": meta["postflight"],
        **{r["run"] + ".json": r for r in [*meta["warmup_trials"], *rows]},
    }


def check_process(meta, rows):
    receipt = meta["receipt"]
    fields(
        receipt,
        (
            "start",
            "verified_utc",
            "accepted_utc",
            "args",
            "preflight",
            "exit",
            "local_direct_process_verified",
        ),
    )
    exit_record = receipt["exit"]
    fields(exit_record, ("status", "head", "end", "files"))
    require(
        receipt["args"] == ARGS
        and receipt["local_direct_process_verified"] is True
        and typed_equal(
            receipt["preflight"],
            {
                "head": COLLECTOR,
                "protocol": PROTOCOL,
                "retry": RETRY,
                "direct_process_test": True,
                "sources": INVENTORY,
                "source_count": 324,
                "paired_sources": REVIEWED_SOURCES,
                "models": MODELS,
                "order": ORDER,
                "trials": 72,
                "warmups": 3,
            },
        )
        and typed_equal(exit_record["status"], 0)
        and exit_record["head"] == COLLECTOR,
        "missing or unexpected process receipt",
    )
    start, verified, admit, bound, end, exited, accepted = map(
        stamp,
        (
            receipt["start"],
            receipt["verified_utc"],
            meta["manifest"]["admitted_utc"],
            meta["postflight"]["bound_utc"],
            meta["postflight"]["ended_utc"],
            exit_record["end"],
            receipt["accepted_utc"],
        ),
    )
    require(
        stamp(SLOT[0])
        <= start
        < verified
        < admit
        < bound
        < end
        < exited
        <= accepted
        < stamp(SLOT[1])
        and (admit - start).total_seconds() <= 180
        and (admit - verified).total_seconds()
        >= max(30, -meta["manifest"]["idle"][0][0] - 0.005),
        "contradictory process timestamps",
    )
    docs = original_docs(meta, rows)
    require(
        len(docs) == 78
        and fingerprint(exit_record["files"]) == INPUTS
        and exit_record["files"] == {k: raw_digest(v) for k, v in docs.items()},
        "original JSON bytes changed",
    )


def lifecycle(row):
    """Report the final producer signal and listener lifetime separately."""
    sub = row["subscription"]
    valid = [p for p in row["publications"] if p["status"] == "published"]
    discarded = [
        p for p in row["publications"] if p["status"] == "terminal_unpublished"
    ]
    times = {
        "last_publication": valid[-1]["published_at"],
        "stop": sub["stop"],
        "observed": row["observed_ms"],
        "set": sub["closing_set_at"],
        "signal": sub["closing_at"],
        **({"listener_end": sub["listener_end"]} if row["role"] != "P" else {}),
        "producer_drain": sub["drained_at"],
    }
    ns = {k: stamp_ns(t) - stamp_ns(sub["stop"]) for k, t in times.items()}
    require(list(ns.values()) == sorted(ns.values()), "out-of-order lifecycle")
    return {
        "relative_to_stop_ns": ns,
        "discarded": [
            {"seq": p["seq"], "ns": stamp_ns(p["terminal_at"]) - stamp_ns(sub["stop"])}
            for p in discarded
        ],
        "skipped": sum(len(x["skipped"]) for x in sub["wakes"]),
        "tail": sub["tail"],
    }


def validate(meta, rows, *, git=False):
    fields(
        meta,
        (
            "format",
            "manifest",
            "startup",
            "postflight",
            "receipt",
            "warmup_trials",
            "pixels",
            "channels",
            "replay",
        ),
    )
    require(
        meta["format"] == FORMAT
        and type(meta["warmup_trials"]) is list
        and len(meta["warmup_trials"]) == 3
        and len(rows) == 72,
        "unexpected study format",
    )
    trials = meta["warmup_trials"] + rows
    jobs = warmups() + design()
    check_environment(meta, jobs, git=git)
    for item, row in zip(jobs, trials, strict=True):
        fields(row, ROW | item.keys())
        require(
            typed_equal({k: row[k] for k in item}, item),
            "wrong role, mode, order or timer",
        )
        for d in row["decoding"]:
            # Unseen text requires a privacy review before release. The local
            # collector always keeps the original, including malformed replies.
            require(
                d["raw"] == "搜索 | 相机 | 云盘 | 主页 | 邮件 | 日历 | 下载 | 收藏"
                and all(d["raw"].startswith(text) for _, text in d["prefixes"]),
                "unreviewed language output",
            )
    check_process(meta, rows)
    images_by_state(trials, meta["pixels"])
    alternate = states(meta["pixels"], meta["channels"])
    for r in meta["warmup_trials"]:
        score_trial(r, meta["pixels"][str(r["seed"])])
    stats = analyze(rows, meta["pixels"])
    comparison = sensitivity(
        rows, meta["pixels"], alternate, stats, analyze(rows, alternate)
    )
    views = meta["replay"]
    for view in views.values():
        fields(view, ("scores", "cells"))
        require(
            type(view["cells"]) is type(view["scores"]) is list
            and all(type(c) is int for c in view["cells"])
            and numbers(view["scores"]),
            "unexpected CPU output",
        )
    replay = compare(trials, views)
    replay.pop("cpu_outputs")
    return {
        "schema": SCHEMA,
        "collector": COLLECTOR,
        "protocol": PROTOCOL,
        "retry": RETRY,
        "exposure_tolerance_ns": MAX_GAP_NS,
        "formal": counts(rows),
        "warmup": counts(meta["warmup_trials"]),
        "lifecycle": {r["run"]: lifecycle(r) for r in trials},
        "diagnostic": summarize(rows, stats["events"], meta["pixels"]),
        "cpu_reader": replay,
        "per_channel": comparison,
        "unknown_pixels": sorted(
            k
            for values in meta["pixels"].values()
            for k, v in values.items()
            if v["state"] is None
        ),
        **stats,
    }


def originals(*, weights=True):
    folder = run_path(NAME)
    receipt = public_receipt(run_path("trace-raw-" + NAME))
    expected = evidence_names()
    require(
        expected == {p.name for p in folder.glob("*.json")}
        and receipt["exit"]["files"] == {k: digest(folder / k) for k in expected},
        "missing or modified original records",
    )
    rows = [private(folder / (r["run"] + ".json")) for r in warmups() + design()]
    meta = {
        "format": FORMAT,
        "receipt": receipt,
        "manifest": private(folder / "manifest.json"),
        "startup": private(folder / "warmup.json"),
        "postflight": private(folder / "postflight.json"),
        "warmup_trials": rows[:3],
        "pixels": check_images(rows, folder),
        "channels": read_channels(rows, folder),
    }
    if weights:
        require(
            fingerprint(identify()) == MODELS, "local weights or model packages changed"
        )
        inputs = {
            r["captures"][o["seq"] - 1]["rgb"]
            for r in rows
            for o in r["readings"]
            if o["reason"] != "cache"
        }
        from .followup import rerun

        meta["replay"] = rerun(
            inputs, meta["manifest"]["sha256"]["observer.pt"], name=NAME
        )
    return meta, rows[3:]


def paths():
    return ARCHIVE / (NAME + ".jsonl.gz"), ARCHIVE / (NAME + ".json")


def save(meta, rows, stats):
    raw, report = paths()
    require(not raw.exists() and not report.exists(), "study exists; use verification")
    ARCHIVE.mkdir(exist_ok=True)
    with (
        raw.open("xb") as f,
        gzip.GzipFile(filename="", fileobj=f, mode="wb", mtime=0) as out,
    ):
        for obj in [meta, *rows]:
            out.write(
                json.dumps(
                    obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False
                ).encode()
                + b"\n"
            )
    write(report, {"archive_sha256": digest(raw), **stats})


def study(*, local=False, git=False, create=False):
    raw, report = paths()
    if create:
        meta, rows = originals()
        save(meta, rows, validate(meta, rows, git=True))
    if not create or RAW_PIN or REPORT_PIN:
        require(
            digest(raw) == RAW_PIN and digest(report) == REPORT_PIN,
            "unrecognized study bytes",
        )
    with gzip.open(raw, "rb") as stream:
        saved = strict_json(next(stream))
        measured = [strict_json(line) for line in stream]
    if local or create:
        if not create:
            meta, rows = originals()
        require(
            typed_equal(saved, meta) and typed_equal(measured, rows),
            "public records differ from local originals",
        )
    stats = validate(saved, measured, git=git)
    require(
        typed_equal(private(report), {"archive_sha256": digest(raw), **stats}),
        "study summary changed",
    )
    return saved, measured, stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--local",
        action="store_true",
        help="Also compare local PNGs, CPU Reader, weights and supervision",
    )
    parser.add_argument(
        "--git", action="store_true", help="Check the collector and protocol in Git"
    )
    parser.add_argument(
        "--create",
        action="store_true",
        help="Write a new archive exclusively from local originals",
    )
    _, _, stats = study(**vars(parser.parse_args()))
    for key, value in stats["groups"].items():
        print(key, value["strict"], value.get("in_window_wrong"))
    print(stats["decision"])
