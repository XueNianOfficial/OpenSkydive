"""Rebuild the bounded re-encoding results from the single supervised batch.

The public evidence binds all JSON records. Only the collecting machine can
also check the direct process receipts, original image bytes and local weights.
"""

import argparse
import gzip
import json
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
from ..paired.cases import ORDER_SEED
from ..paired.evidence import digest, identify, require, run_path, write
from ..paired.exposure import MAX_GAP_NS
from ..paired.hardware import Board
from ..transient.channels import read_channels, sensitivity, states
from ..transient.consumption_archive import (
    ARCHIVE,
    MODELS,
    ROW,
    lifecycle,
    numbers,
    original_docs,
    stamp,
)
from ..transient.consumption_score import score_trial
from ..transient.followup import compare
from ..transient.pixels import check_images
from ..transient.process import verify_direct
from ..transient.review import counts, images_by_state
from . import ledger, plan, score
from .launch import declaration

COLLECTOR = "9e4675588f29a8207d33274f99f6b88a69ea8c89"
INVENTORY = "23e3f71ea69f583d9c1380070fb84aa5b1001570578d9c84b4afa3fd43ec54de"
IMPORTS = "14a65545b0f2684fabecda0499cb00a5dc238bea6ccc14d0d4267d640a642017"
INPUTS = "33967952ff9edfb9f2cf76a2aa6d35687b84dd87ce014cc5617ca8625e82b869"
RAW_PIN = "11eb744d2320d807dd7876fb4f56e813451ce72a157ea1507c17d36644805784"
REPORT_PIN = "ac8a871570328258700966223dfd36c553bf5b9ea8ee4b214cdc9b00d46e9344"
FORMAT = "openskydive.pulse-reencode.v1"
SCHEMA = "openskydive.pulse-reencode-results.v1"


def public_receipt(logs):
    names = ("launch", "started", "child", "exit")
    paths = {k: logs / (k + ".json") for k in names}
    a, s, c, b = (private(p) for p in paths.values())
    done = private(logs / "accepted.json")
    worker = ("session", "pid", "parent_pid", "created", "runtime")
    parent = ("session", "pid", "supervisor_pid", "created")
    fields(
        a,
        (
            "start",
            "preflight",
            "args",
            "device",
            "session",
            "supervisor_pid",
            "runtime",
        ),
    )
    fields(s, (*worker, "verified_utc"))
    fields(c, (*worker, "device", "files", "postflight"))
    fields(b, (*parent, "status", "end", "head", "files"))
    fields(done, (*parent, "accepted_utc", "receipts"))
    verify_direct(a, s, c, b)
    created = datetime(1601, 1, 1, tzinfo=UTC) + timedelta(
        microseconds=b["created"] // 10
    )
    require(
        stamp(a["start"]) <= created <= stamp(s["verified_utc"])
        and typed_equal({k: b[k] for k in parent}, {k: done[k] for k in parent})
        and done["receipts"] == {k: digest(p) for k, p in paths.items()}
        and a["device"] == c["device"] == "GPU-" + uuid_text(a["device"])
        and b["files"].keys() == plan.evidence_names()
        and c["files"] == b["files"]
        and c["postflight"] == b["files"]["postflight.json"]
        and fingerprint(b["files"]) == INPUTS,
        "incomplete private supervision, hardware or file identity",
    )
    return {
        "start": a["start"],
        "verified_utc": s["verified_utc"],
        "accepted_utc": done["accepted_utc"],
        "args": a["args"],
        "preflight": a["preflight"],
        "exit": {k: b[k] for k in ("head", "end", "status", "files")},
        "local_direct_process_verified": True,
    }


def check_hardware(manifest, post):
    idle = manifest["idle"]
    require(
        type(idle) is list
        and len(idle) >= 7
        and all(
            type(t) in (int, float)
            and isfinite(t)
            and type(util) is type(free) is int
            and 0 <= util <= 100
            and free > 0
            for t, util, free in idle
        )
        and all(a[0] < b[0] for a, b in pairwise(idle))
        and idle[-1][0] == 0
        and idle[-7][0] <= -30
        and all(u <= 15 and f >= 20480 for _, u, f in idle[-7:]),
        "incomplete cold GPU admission",
    )
    require(type(post["before_request"]) is list, "missing residency checks")
    for item, check in zip(plan.jobs(), post["before_request"], strict=True):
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
            "pressured, stale or reordered residency check",
        )


def check_runtime(meta, *, git):
    manifest, startup, post = (meta[k] for k in ("manifest", "startup", "postflight"))
    manifest_fields(manifest, REVIEWED_SOURCES)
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
    files, imports = post["inventory"], post["imports"]
    require(
        manifest["suite"] == plan.SUITE
        and manifest["scope"] == plan.SCOPE
        and typed_equal(manifest["order_seed"], ORDER_SEED)
        and typed_equal(manifest["order"], plan.design())
        and fingerprint({k: manifest[k] for k in ("python", *STATIC)}) == MODELS
        and len(files) == 337
        and fingerprint(files) == INVENTORY
        and manifest["sources"].items() <= files.items()
        and type(imports) is list
        and imports == sorted(set(imports))
        and fingerprint(imports) == IMPORTS
        and set(imports) <= files.keys()
        and {
            "openskydive/reencode/worker.py",
            "openskydive/reencode/plan.py",
            "openskydive/reencode/launch.py",
            "openskydive/reencode/policy.py",
            "openskydive/transient/consumer.py",
            "openskydive/transient/consumption_run.py",
            "openskydive/transient/process.py",
            "openskydive/paired/bridge.py",
            "openskydive/duplex/streams.py",
            "openskydive/relay/model.py",
            "openskydive/atlas/semantic.py",
        }
        <= set(imports),
        "changed study, model files, imports or collection revision",
    )
    if git:
        plan.check_revision(COLLECTOR, files)
    timers = ("vision_load_ms", "qwen_load_ms", "cold_generate_ms")
    fields(startup, (*timers, "raw", "edge"))
    require(
        numbers(startup[k] for k in timers)
        and all(startup[k] > 0 for k in timers)
        and startup["edge"] == "159.0.4402.78"
        and startup["raw"] == ["相机|主页"]
        and typed_equal(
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
        ),
        "unexpected warmup or runtime settings",
    )
    check_hardware(manifest, post)


def check_process(meta, rows):
    receipt, post = meta["receipt"], meta["postflight"]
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
        receipt["args"] == plan.ARGS
        and receipt["local_direct_process_verified"] is True
        and typed_equal(receipt["preflight"], declaration(COLLECTOR, post["inventory"]))
        and typed_equal(exit_record["status"], 0)
        and exit_record["head"] == COLLECTOR,
        "invalid supervisor receipt",
    )
    start, verified, admit, bound, end, exited, accepted = map(
        stamp,
        (
            receipt["start"],
            receipt["verified_utc"],
            meta["manifest"]["admitted_utc"],
            post["bound_utc"],
            post["ended_utc"],
            exit_record["end"],
            receipt["accepted_utc"],
        ),
    )
    require(
        stamp(plan.SLOT[0])
        <= start
        < verified
        < admit
        < bound
        < end
        < exited
        <= accepted
        < stamp(plan.SLOT[1])
        and (stamp(plan.SLOT[1]) - start).total_seconds() > 600
        and (bound - start).total_seconds() <= 180
        and (admit - verified).total_seconds()
        >= max(30, -meta["manifest"]["idle"][0][0] - 0.005),
        "contradictory process or admission times",
    )
    docs = original_docs(meta, rows)
    require(
        len(docs) == 103
        and docs.keys() == plan.evidence_names()
        and fingerprint(exit_record["files"]) == INPUTS
        and exit_record["files"] == {k: raw_digest(v) for k, v in docs.items()},
        "unrecognized or altered original JSON",
    )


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
            "regions",
            "replay",
        ),
    )
    require(
        meta["format"] == FORMAT
        and type(meta["warmup_trials"]) is list
        and len(meta["warmup_trials"]) == 4
        and len(rows) == 96,
        "wrong batch or denominator",
    )
    trials = meta["warmup_trials"] + rows
    check_runtime(meta, git=git)
    for item, row in zip(plan.jobs(), trials, strict=True):
        fields(row, ROW | item.keys() | {"reencode"})
        require(
            typed_equal({k: row[k] for k in item}, item),
            "unexpected trial, arm or order",
        )
        for d in row["decoding"]:
            require(
                d["raw"] == "搜索 | 相机 | 云盘 | 主页 | 邮件 | 日历 | 下载 | 收藏"
                and all(d["raw"].startswith(text) for _, text in d["prefixes"]),
                "unreviewed language output",
            )
    check_process(meta, rows)
    images_by_state(trials, meta["pixels"])
    per_channel = states(meta["pixels"], meta["channels"])
    ledger.verify_regions(trials, meta["regions"])
    ledgers = {r["run"]: ledger.check_entries(r, meta["regions"]) for r in trials}
    for r in meta["warmup_trials"]:
        score_trial(r, meta["pixels"][str(r["seed"])])
    views = meta["replay"]
    for view in views.values():
        fields(view, ("scores", "cells"))
        require(
            type(view["cells"]) is type(view["scores"]) is list
            and all(type(c) is int for c in view["cells"])
            and numbers(view["scores"]),
            "unexpected CPU Reader output",
        )
    replay = compare(trials, views)
    replay.pop("cpu_outputs")
    result = score.analyze(rows, meta["pixels"], ledgers)
    alternate = score.analyze(rows, per_channel, ledgers)
    return {
        "schema": SCHEMA,
        "collector": COLLECTOR,
        "protocol": plan.PROTOCOL,
        "exposure_tolerance_ns": MAX_GAP_NS,
        "formal": counts(rows),
        "warmup": counts(meta["warmup_trials"]),
        "lifecycle": {r["run"]: lifecycle(r) for r in trials},
        "cpu_reader": replay,
        "per_channel": sensitivity(
            rows, meta["pixels"], per_channel, result, alternate
        ),
        **result,
    }


def originals():
    folder = run_path(plan.NAME)
    receipt = public_receipt(run_path("trace-raw-" + plan.NAME))
    expected = plan.evidence_names()
    require(
        expected == {p.name for p in folder.glob("*.json")}
        and receipt["exit"]["files"] == {k: digest(folder / k) for k in expected},
        "missing or altered original records",
    )
    trials = [private(folder / (item["run"] + ".json")) for item in plan.jobs()]
    manifest = private(folder / "manifest.json")
    require(
        fingerprint(identify()) == MODELS
        and fingerprint({k: manifest[k] for k in ("python", *STATIC)}) == MODELS,
        "local model or package mismatch",
    )
    pixels = check_images(trials, folder)
    require(
        {p.name for p in (folder / "images").iterdir()}
        == {k + ".png" for values in pixels.values() for k in values},
        "unexpected local image inventory",
    )
    inputs = {
        r["captures"][o["seq"] - 1]["rgb"]
        for r in trials
        for o in r["readings"]
        if o["reason"] != "cache"
    }
    from ..transient.followup import rerun

    meta = {
        "format": FORMAT,
        "receipt": receipt,
        "manifest": manifest,
        "startup": private(folder / "warmup.json"),
        "postflight": private(folder / "postflight.json"),
        "warmup_trials": trials[:4],
        "pixels": pixels,
        "channels": read_channels(trials, folder),
        "regions": ledger.region_hashes(trials, folder),
        "replay": rerun(inputs, manifest["sha256"]["observer.pt"], name=plan.NAME),
    }
    return meta, trials[4:]


def paths():
    return ARCHIVE / (plan.NAME + ".jsonl.gz"), ARCHIVE / (plan.NAME + ".json")


def save(meta, rows, result):
    raw, report = paths()
    require(not raw.exists() and not report.exists(), "archive already present")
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
    write(report, {"archive_sha256": digest(raw), **result})


def study(*, local=False, git=False, create=False):
    raw, report = paths()
    if create:
        require(not raw.exists() and not report.exists(), "refuse to overwrite study")
        meta, rows = originals()
        save(meta, rows, validate(meta, rows, git=True))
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
            "public records differ from original evidence",
        )
    result = validate(saved, measured, git=git)
    require(
        typed_equal(private(report), {"archive_sha256": digest(raw), **result}),
        "recomputed results do not match",
    )
    return saved, measured, result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--local", action="store_true", help="Check all originals, PNGs and weights"
    )
    parser.add_argument(
        "--git", action="store_true", help="Recheck source and protocol bytes"
    )
    parser.add_argument(
        "--create", action="store_true", help="Create the archive exclusively"
    )
    _, _, result = study(**vars(parser.parse_args()))
    for key, group in result["groups"].items():
        print(
            key,
            group["strict"]["consumed"],
            "Reader",
            group["reader"],
            "wrong",
            group["in_window_wrong"],
        )
    print(json.dumps(result["decision"], indent=2))
