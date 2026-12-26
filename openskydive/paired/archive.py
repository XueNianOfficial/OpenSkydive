"""Portable raw evidence without weights, local paths or screenshots.

Each gzip stream is UTF-8 JSON Lines: metadata + warmups, then one line per
trial in the original order. The local viewer separately checks the PNGs.
"""

import argparse
import gzip
import json

from ..fastdecode.live import verify_final_checks, verify_seed
from . import ROOT
from .audit import read_suite, report, require, verify_design, verify_trial
from .evidence import digest, load, run_path, write
from .pulse_audit import (
    archived_pulses,
    read_pulses,
    verify_publication_design_row,
    verify_pulse_design,
)

ARCHIVE = ROOT / "research" / "paired"


def gather(folder):
    doc = load(folder / "manifest.json")
    if doc["suite"] == "passive-pulse":
        rows, result = read_pulses(folder)
    else:
        rows = read_suite(folder)
        result = report(rows)
    metadata = {
        "format": "openskydive.paired.v1",
        "manifest": doc,
        "startup": load(folder / "warmup.json"),
        "warmup_trials": [load(f) for f in sorted(folder.glob("warm-*.json"))],
    }
    verify_final_checks(metadata, rows)
    if doc["suite"].startswith("speed-header-"):
        metadata["postflight"] = load(folder / "postflight.json")
        verify_seed(metadata, rows)
    return metadata, rows, result


def export(name):
    folder = run_path(name)
    metadata, rows, result = gather(folder)
    path = ARCHIVE / f"{name}.jsonl.gz"
    summary = ARCHIVE / f"{name}.json"
    if summary.exists() or path.exists():
        raise FileExistsError("archive already exists; use --verify")
    with (
        path.open("xb") as file,
        gzip.GzipFile(filename="", fileobj=file, mode="wb", mtime=0) as out,
    ):
        for row in (metadata, *rows):
            out.write(
                json.dumps(
                    row, ensure_ascii=False, allow_nan=False, separators=(",", ":")
                ).encode("utf8")
                + b"\n"
            )
    write(summary, {"archive_sha256": digest(path), **result})


def archived(name):
    run_path(name)  # validate the id before opening files
    path = ARCHIVE / f"{name}.jsonl.gz"
    result = load(ARCHIVE / f"{name}.json")
    require(result.pop("archive_sha256") == digest(path), "wrong raw archive")
    with gzip.open(path, "rt", encoding="utf8") as stream:
        metadata = json.loads(next(stream))
        rows = [json.loads(line) for line in stream]
    require(metadata["format"] == "openskydive.paired.v1", "unsupported archive")
    doc = metadata["manifest"]
    verify_final_checks(metadata, rows)
    for row, item in zip(rows, doc["order"], strict=True):
        require(all(row[k] == v for k, v in item.items()), "mixed trial identities")
    if doc["suite"] == "passive-pulse":
        order = verify_pulse_design(doc)
        for row, item in zip(rows, order, strict=True):
            verify_publication_design_row(row, item)
        require(archived_pulses(rows) == result, "pulse results changed")
    else:
        verify_design(doc)
        verify_seed(metadata, rows)
        for row in rows:
            verify_trial(row)
        require(report(rows) == result, "closed-loop results changed")
    return metadata, rows, result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ids", nargs="+")
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    for name in args.ids:
        if not args.verify:
            export(name)
        meta, verified, result = archived(name)
        print(name, meta["manifest"]["suite"], len(verified), "raw trials verified")
        for event in result.get("partial_releases_after_eos", []):
            print("partial publication after EOS", event["run"], event["evidence"])
