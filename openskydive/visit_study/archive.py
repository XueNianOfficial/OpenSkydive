"""Public visit01 replay of recorded vectors and event streams; optional original-host audit."""

import argparse
import gzip
import re
import subprocess
from hashlib import sha256
from io import BytesIO
from math import isfinite

import torch

from ..duplex.device_overlap_audit import typed_equal
from ..online.archive import ARCHIVE
from ..online.publication_study import raw_digest
from ..online.reader_plan import git_digests
from ..overlap.disclosure import fields, fingerprint, strict_json
from ..overlap.proof import private
from ..page_study.archive import encoded
from ..paired import ROOT
from ..paired.evidence import digest, require, write
from ..stripe_study.run import cpu_only
from . import admission, collect, journal, metrics, plan, supervision, validation
from . import local as original_host
from .supervision import REVISION, SOURCES

PIN = "a0556a524da9634211967319132ea298a3756bc4e87c74ef0193d9f12f7df1f3"
RECEIPT = "9bf67064a2769c496bcd3580bc707f7fe10dba94a415d0e90b0c1d5fe272f987"
RAW = "c26b895c3e1d9a75d4bb868333fa522d6ebd72d872157532e707b7aaf250e186"
REPORT = "1b77a21016142bfa5582ca6ceb6a0beb63328d740755c1e96d870bb5b12c9073"


def paths():
    return ARCHIVE / "visit01.jsonl.gz", ARCHIVE / "visit01.json"


def git_check(imports):
    names = subprocess.check_output(
        ["git", "ls-tree", "-r", "--name-only", REVISION, "openskydive"],
        cwd=ROOT,
        text=True,
    )
    originals = git_digests(
        REVISION, [p for p in names.splitlines() if p.endswith(".py")]
    )
    require(
        fingerprint(originals) == SOURCES
        and set(imports) <= originals.keys()
        and git_digests(REVISION, [collect.TEST])[collect.TEST] == supervision.TEST,
        "different frozen source or synthetic tests",
    )
    collect.verify_revision(REVISION, originals)


def inputs():
    """Read only the fixed manifest, inventory and receipts. Never call the collector."""
    folder = collect.FOLDER
    sup = collect.PRIVATE
    require(
        {p.name for p in folder.iterdir()} == {*collect.ARTIFACTS, *journal.SUFFIX}
        and {p.name for p in sup.iterdir()}
        == {"launch.json", "exit.json", "console.log"}
        and all(not p.is_symlink() for top in (folder, sup) for p in top.rglob("*")),
        "unexpected private artifacts",
    )
    launch, exit_record = private(sup / "launch.json"), private(sup / "exit.json")
    checks = private(folder / "checks.json")
    lines = (sup / "console.log").read_text("utf8", errors="replace").splitlines()
    ack = plan.NAME + " complete " + fingerprint(checks)
    source = private(folder / "sources.json")
    require(
        lines.count(ack) == 1
        and lines[-1] == ack
        and digest(sup / "console.log") == exit_record["console"]
        and digest(sup / "launch.json") == exit_record["launch"]
        and fingerprint(source) == SOURCES
        and all(digest(ROOT / k) == v for k, v in source.items())
        and collect.file_list(folder) == exit_record["files"]
        and typed_equal(collect.inspect(folder), checks),
        "changed source, console or raw evidence",
    )
    return {
        "manifest": private(folder / "manifest.json"),
        "launch": launch,
        "exit": exit_record,
        "outer": supervision.original(launch, exit_record),
        "checks": checks,
        "complete": private(folder / "complete.json"),
        "resources": admission.evidence(folder),
    }, journal.rows(folder / "episodes.jsonl")


def original():
    cpu_only()
    header, rows = inputs()
    independent = original_host.verify(collect.FOLDER, rows, replay=True)
    cpu_only()
    return {**header, "independent": independent}, rows


def lines(records):
    h = sha256()
    for row in records:
        h.update(encoded(row))
    return h.hexdigest()


def proofs(header, rows):
    """Rebuild per-file digests except for private board readings and source inventory."""
    checks = header["checks"]
    done = header["complete"]
    require(
        type(done["files"]) is dict
        and all(re.fullmatch("[a-f0-9]{64}", v) for v in done["files"].values()),
        "invalid content digests",
    )
    files = {
        "manifest.json": raw_digest(header["manifest"]),
        "sources.json": done["files"]["sources.json"],
        "board.jsonl": done["files"]["board.jsonl"],
        "resources.jsonl": lines(header["resources"]["checks"]),
        "lifecycle.jsonl": lines(checks["lifecycle"]),
        "episodes.jsonl": lines(rows),
        "journal.jsonl": lines(journal.events(rows)),
        "checks.json": raw_digest(checks),
    }
    for row in rows:
        for q in row["requests"]:
            for role in ("B", "V"):
                for key, suffix in journal.SUFFIX.items():
                    value = q[role][key]
                    files[f"{key}/{value}{suffix}"] = value
    require(
        files == done["files"]
        and header["exit"]["files"] == {**files, "complete.json": raw_digest(done)},
        "different journal, process inventory or model evidence",
    )


def resources(record):
    fields(
        record,
        (
            "checks",
            "samples",
            "cold_checks",
            "cold_ns",
            "cold_peak_busy_pct",
            "cold_min_free_mib",
            "active_busy_pct",
            "peak_temperature",
            "peak_used_mib",
            "minimum_free_mib",
            "max_check_age_ns",
        ),
    )
    samples, checks = record["samples"], record["checks"]
    n = admission.verify(samples, checks)
    end = checks[n - 1]["cursor"]
    start = admission.tail(samples, end)
    cpu = checks[-1]["cpu"]
    require(
        typed_equal(record["cold_checks"], n)
        and typed_equal(record["cold_ns"], samples[end - 1][0] - samples[start][0])
        and typed_equal(record["active_busy_pct"], 100 * (cpu[2] - cpu[1]) / cpu[2])
        and typed_equal(
            record["max_check_age_ns"],
            max(c["at"] - samples[c["cursor"] - 1][0] for c in checks),
        )
        and all(
            type(record[k]) is float and isfinite(record[k]) and record[k] >= 0
            for k in (
                "cold_peak_busy_pct",
                "cold_min_free_mib",
                "peak_temperature",
                "peak_used_mib",
                "minimum_free_mib",
            )
        )
        and record["cold_peak_busy_pct"] <= 15
        and record["cold_min_free_mib"] >= 20480
        and record["minimum_free_mib"] <= record["cold_min_free_mib"],
        "inconsistent resource statistics",
    )


def numerical(record, verified):
    fields(
        record,
        (
            "frames",
            "effect",
            "scores",
            "score_max",
            "logit_max",
            "probability_max",
            "files",
        ),
    )
    require(
        typed_equal(record["frames"], verified["reader"])
        and typed_equal(record["scores"], verified["reader"] * 29)
        and typed_equal(record["effect"], verified["effect"])
        and typed_equal(
            record["files"], {k: verified["distinct"][k] for k in journal.SUFFIX}
        )
        and all(
            type(record[k]) is float and 0 <= record[k] <= bound
            for k, bound in (
                ("score_max", 2e-5),
                ("logit_max", 1e-4),
                ("probability_max", 2e-5),
            )
        ),
        "numerical check coverage or limits",
    )


def envelope(header, rows, *, git=False):
    fields(
        header,
        (
            "launch",
            "exit",
            "outer",
            "manifest",
            "complete",
            "checks",
            "resources",
            "independent",
        ),
    )
    m, done, checks, launch, exit_record = (
        header[k] for k in ("manifest", "complete", "checks", "launch", "exit")
    )
    fields(
        m,
        (
            "format",
            "name",
            "protocol",
            "execution",
            "revision",
            "sources",
            "test",
            "font",
            "observer",
            "options",
            "schedule",
            "device",
            "torch_threads",
            "opencv_threads",
            "python",
            "packages",
            "clock",
            "scope",
        ),
    )
    fields(
        m["packages"],
        ("torch", "numpy", "opencv-python-headless", "pillow", "playwright"),
    )
    fields(launch, ("revision", "pin", "args", "start", "cutoff", "guard"))
    fields(exit_record, ("status", "end", "revision", "files", "launch", "console"))
    fields(done, ("pin", "verified", "imports", "cuda_initialized", "files"))
    fields(checks, ("verified", "lifecycle", "resources", "metrics"))
    require(
        m["name"] == plan.NAME
        and m["format"] == plan.FORMAT
        and m["protocol"] == collect.PROTOCOL
        and m["execution"] == collect.EXECUTION
        and m["sources"] == SOURCES
        and m["test"] == supervision.TEST
        and m["revision"] == launch["revision"] == exit_record["revision"] == REVISION
        and m["observer"] == plan.OBSERVER
        and m["device"] == "cpu"
        and typed_equal(m["torch_threads"], 1)
        and typed_equal(m["opencv_threads"], 32)
        and typed_equal(m["options"], plan.OPTIONS)
        and typed_equal(m["schedule"], plan.order())
        and m["clock"] == "relative_perf_counter_ns"
        and m["scope"] == "isolated_headless_relay_repeated_open"
        and re.fullmatch("[0-9a-f]{64}", m["font"])
        and re.fullmatch(r"3\.12\.[0-9]+", m["python"])
        and all(re.fullmatch(r"[a-z0-9A-Z.+_-]+", p) for p in m["packages"].values()),
        "unexpected manifest or runtime",
    )
    require(
        done["cuda_initialized"] is False
        and done["imports"] == sorted(set(done["imports"]))
        and all(
            re.fullmatch(r"openskydive/(?:[a-zA-Z0-9_]+/)*[a-zA-Z0-9_]+\.py", f)
            for f in done["imports"]
        )
        and fingerprint(m) == PIN == launch["pin"] == done["pin"]
        and launch["args"] == collect.arguments(PIN)
        and exit_record["launch"] == raw_digest(launch)
        and re.fullmatch("[0-9a-f]{64}", exit_record["console"])
        and typed_equal(exit_record["status"], 0),
        "invalid process binding",
    )
    supervision.verify(header["outer"], launch, exit_record)
    res = header["resources"]
    resources(res)
    require(fingerprint(res) == checks["resources"], "different resource observations")
    verified = validation.verify(rows, checks["lifecycle"], res)
    require(
        typed_equal(verified, done["verified"])
        and typed_equal(verified, checks["verified"]),
        "missing frame or classifier validation",
    )
    numerical(header["independent"], verified)
    proofs(header, rows)
    if git:
        git_check(done["imports"])


def audit(header, rows, *, git=False):
    envelope(header, rows, git=git)
    result = metrics.report(rows)
    require(
        fingerprint(result) == header["checks"]["metrics"], "frozen statistics differ"
    )
    return {
        "format": plan.FORMAT,
        "revision": REVISION,
        "observer": plan.OBSERVER,
        "checks": header["checks"],
        "independent": header["independent"],
        **result,
    }


def encode(header, rows):
    buf = BytesIO()
    with gzip.GzipFile(filename="", fileobj=buf, mode="wb", mtime=0) as out:
        out.write(encoded(header))
        for row in rows:
            out.write(encoded(row))
    return buf.getvalue()


def decode(data):
    with gzip.GzipFile(fileobj=BytesIO(data), mode="rb") as f:
        header = strict_json(next(f))
        require(fingerprint(header) == RECEIPT, "different archive header")
        rows = [strict_json(line) for line in f]
    require(len(rows) == 96, "incomplete rows")
    return header, rows


def study(*, git=False, local=False, create=False):
    file, report = paths()
    if create:
        require(not file.exists() and not report.exists(), "sealed or partial archive")
        data = encode(*original())
    else:
        require(
            digest(file) == RAW and digest(report) == REPORT, "unrecognized public data"
        )
        data = file.read_bytes()
    require(sha256(data).hexdigest() == RAW, "unreviewed bytes")
    header, rows = decode(data)
    stats = {"archive_sha256": RAW, **audit(header, rows, git=git or create)}
    require(raw_digest(stats) == REPORT, "unreviewed report")
    if local and not create:
        require(
            encode(*original()) == data, "different private evidence or FP64 results"
        )
    if create:
        with file.open("xb") as stream:
            stream.write(data)
        write(report, stats)
    require(
        digest(file) == RAW
        and digest(report) == REPORT
        and typed_equal(private(report), stats),
        "published statistics changed",
    )
    return header, rows, stats


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for option in ("git", "local", "create"):
        cli.add_argument("--" + option, action="store_true")
    torch.set_num_threads(1)
    _, _, result = study(**vars(cli.parse_args()))
    print(
        plan.NAME,
        result["primary"],
        result["checks"]["verified"],
        result["independent"],
    )
    print(RAW, REPORT)
