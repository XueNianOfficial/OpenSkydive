"""Verify effect01 on public vectors or compare to the sealed original-host run."""

import argparse
import gzip
import re
import subprocess
from datetime import datetime
from hashlib import sha256
from io import BytesIO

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
from . import collect, inference, inputs, metrics, numerics, verification
from . import supervision as outer_proof
from .supervision import REVISION, SOURCES

PIN = "241ff6ed6383e23ed28c7bc039bc98f95d9d3cf051c8445b992f850cda022ebf"
RECEIPT = "035d544b9660a94ccbfa3b0934d6bd981f67812a4d70569697f3717ae0f7842e"
RAW = "a0e5cfb725fd93bd4d277d70a588ff50aa09e2b122eb4d56db01a6849853972b"
REPORT = "8e89213876fd2e0a3032e9bf8f7eb7fb172a9372015c6774390145dca50c1e33"


def paths():
    return ARCHIVE / "effect01.jsonl.gz", ARCHIVE / "effect01.json"


def git_check(imports):
    names = subprocess.check_output(
        ["git", "ls-tree", "-r", "--name-only", REVISION, "openskydive"],
        cwd=ROOT,
        text=True,
    )
    files = git_digests(REVISION, [p for p in names.splitlines() if p.endswith(".py")])
    require(
        fingerprint(files) == SOURCES and set(imports) <= files.keys(),
        "unexpected collector inventory",
    )
    collect.verify_revision(REVISION, files)


def original():
    folder, supervision = collect.FOLDER, collect.PRIVATE
    require(
        {p.name for p in folder.iterdir()} == {"grids", *collect.ARTIFACTS}
        and {p.name for p in supervision.iterdir()}
        == {"launch.json", "exit.json", "console.log"},
        "unrecognized supervision or run files",
    )
    launch, exit_record = (
        private(supervision / k) for k in ("launch.json", "exit.json")
    )
    require(
        digest(supervision / "console.log") == exit_record["console"]
        and digest(supervision / "launch.json") == exit_record["launch"]
        and {k: digest(folder / k) for k in collect.ARTIFACTS} == exit_record["files"],
        "originals changed",
    )
    checks = private(folder / "checks.json")
    require(
        (supervision / "console.log").read_text("utf8").strip()
        == inputs.NAME + " complete " + fingerprint(checks["verified"]),
        "missing child completion text",
    )
    header = {
        "launch": launch,
        "exit": exit_record,
        "manifest": private(folder / "manifest.json"),
        "checks": checks,
        "complete": private(folder / "complete.json"),
        "outer": outer_proof.originals(launch["pin"]),
    }
    return header, *(
        collect.read_rows(folder, k) for k in ("actions", "reader", "effect")
    )


def jsonl_digest(rows):
    h = sha256()
    for r in rows:
        h.update(encoded(r))
    return h.hexdigest()


def envelope(header, rows, images, results, *, git):
    fields(header, ("manifest", "complete", "launch", "exit", "checks", "outer"))
    require(fingerprint(header) == RECEIPT, "unrecognized execution record")
    manifest, done, launch, exit_record, checks = (
        header[k] for k in ("manifest", "complete", "launch", "exit", "checks")
    )
    fields(launch, ("revision", "pin", "start", "args"))
    fields(exit_record, ("revision", "status", "end", "files", "launch", "console"))
    fields(
        done,
        (
            "pin",
            "images",
            "actions",
            "calls",
            "grids",
            "grid_keys",
            "imports",
            "cuda_initialized",
            "files",
        ),
    )
    fields(
        manifest,
        (
            "format",
            "name",
            "protocol",
            "revision",
            "sources",
            "page",
            "page_report",
            "observer",
            "device",
            "torch_threads",
            "opencv_threads",
            "python",
            "packages",
            "clock",
            "online",
            "inputs",
            "actions",
            "history",
            "gallery",
        ),
    )
    fields(checks, ("verified", "independent", "metrics"))
    fields(checks["independent"], ("differences", "pool", "effect"))
    fields(manifest["inputs"], ("distinct_rgb", "rgb_files", "grid_files"))
    fields(manifest["packages"], ("torch", "numpy", "opencv-python-headless"))
    outer_proof.verify(header["outer"], launch, exit_record)
    start = datetime.fromisoformat(launch["start"])
    end = datetime.fromisoformat(exit_record["end"])
    require(
        fingerprint(manifest) == launch["pin"] == done["pin"] == PIN
        and manifest["revision"]
        == launch["revision"]
        == exit_record["revision"]
        == REVISION
        and launch["args"] == ["-X", "utf8", "-B", "-m", collect.MODULE, "--child", PIN]
        and exit_record["launch"] == raw_digest(launch)
        and start.tzinfo
        and end.tzinfo
        and not start.utcoffset()
        and not end.utcoffset()
        and start < end
        and typed_equal(exit_record["status"], 0)
        and re.fullmatch(r"[0-9a-f]{64}", exit_record["console"]),
        "unbound launch or exit",
    )
    require(
        manifest["name"] == inputs.NAME
        and manifest["format"] == inputs.FORMAT
        and manifest["sources"] == SOURCES
        and manifest["protocol"] == collect.PROTOCOL
        and manifest["page"] == inputs.RAW
        and manifest["page_report"] == inputs.REPORT
        and manifest["observer"] == inputs.WEIGHT
        and manifest["device"] == "cpu"
        and typed_equal(manifest["torch_threads"], 1)
        and typed_equal(manifest["opencv_threads"], 32)
        and done["cuda_initialized"] is False
        and manifest["online"] is False
        and manifest["clock"] == "historical_session_ns"
        and done["imports"] == sorted(set(done["imports"]))
        and all(
            re.fullmatch(r"openskydive/(?:[a-zA-Z0-9_]+/)*[a-zA-Z0-9_]+\.py", k)
            for k in done["imports"]
        ),
        "unexpected source, clock or execution environment",
    )
    gallery = inputs.gallery(rows)
    keys = sorted({r["grid"] for r in images})
    require(
        manifest["actions"] == done["actions"] == len(rows) == len(results)
        and manifest["history"] == fingerprint(rows)
        and manifest["gallery"] == fingerprint(gallery)
        and done["images"]
        == len(images)
        == len(gallery)
        == manifest["inputs"]["distinct_rgb"]
        and manifest["inputs"]["rgb_files"] == sum(map(len, gallery.values()))
        and done["calls"] == sum(len(x["calls"]) for x in results)
        and done["grids"] == len(keys)
        and done["grid_keys"] == fingerprint(keys),
        "incomplete model output",
    )
    files = {
        "manifest.json": raw_digest(manifest),
        "actions.jsonl": jsonl_digest(rows),
        "reader.jsonl": jsonl_digest(images),
        "effect.jsonl": jsonl_digest(results),
        "calls.jsonl": jsonl_digest(collect.journal(results)),
        "checks.json": raw_digest(checks),
    }
    require(
        done["files"] == files
        and exit_record["files"] == {**files, "complete.json": raw_digest(done)},
        "different original bytes",
    )
    if git:
        git_check(done["imports"])


def audit(data, batches, expected, *, git=False, local=False):
    header, rows, images, results = data
    envelope(header, rows, images, results, git=git)
    require(typed_equal(rows, expected), "historical binding changed")
    require(
        header["manifest"]["inputs"]["grid_files"]
        == len(
            {
                (name, grid)
                for name, _, grid, _ in inputs.forwards(batches, inputs.gallery(rows))
            }
        ),
        "incorrect number of original grid files",
    )
    checks = header["checks"]
    independent = checks["independent"]
    actual = verification.check(
        batches, rows, images, results, independent["differences"]
    )
    require(typed_equal(actual, checks["verified"]), "changed vector checks")
    require(
        independent["pool"]["items"] == 29 * len(images)
        and independent["effect"]["calls"] == actual["effect"]["calls"],
        "FP64 coverage",
    )
    if local:
        verify_local(data, batches)
    stats = metrics.report(rows, results)
    require(
        fingerprint(stats) == checks["metrics"], "different metrics from frozen code"
    )
    return {
        "format": inputs.FORMAT,
        "revision": REVISION,
        "page": inputs.RAW,
        "observer": inputs.WEIGHT,
        "checks": checks,
        **stats,
    }


def verify_local(data, batches):
    cpu_only()
    header, rows, images, results = data
    collect.check_journal(collect.FOLDER, results)
    require(
        all(typed_equal(a, b) for a, b in zip(data, original(), strict=True))
        and typed_equal(inputs.originals(batches, rows), header["manifest"]["inputs"]),
        "different local inputs or outputs",
    )
    audit = numerics.verify(collect.FOLDER, batches, rows, images, results)
    require(
        typed_equal(audit, header["checks"]["independent"]),
        "different FP64 verification",
    )
    reader, judge = inference.models()
    computed = inference.outputs(reader, judge, rows)
    for ref, (actual, grid) in zip((*images, *results), computed, strict=True):
        require(typed_equal(ref, actual), "different CPU inference")
        if grid is not None:
            file = collect.FOLDER / "grids" / (ref["grid"] + ".f32")
            require(file.read_bytes() == grid, "changed raw grid")
    cpu_only()


def encode(data):
    header, rows, images, results = data
    buf = BytesIO()
    with gzip.GzipFile(fileobj=buf, filename="", mode="wb", mtime=0) as f:
        f.write(encoded(header))
        for image in images:
            f.write(encoded(image))
        for row, out in zip(rows, results, strict=True):
            f.write(encoded({"action": row, "offline": out}))
    return buf.getvalue()


def decode(payload):
    with gzip.GzipFile(fileobj=BytesIO(payload), mode="rb") as f:
        header = strict_json(next(f))
        require(fingerprint(header) == RECEIPT, "unknown evidence header")
        images = [strict_json(next(f)) for _ in range(header["complete"]["images"])]
        rows, outputs = [], []
        for line in f:
            item = strict_json(line)
            fields(item, ("action", "offline"))
            rows.append(item["action"])
            outputs.append(item["offline"])
    return header, rows, images, outputs


def study(*, create=False, git=False, local=False):
    file, report = paths()
    if create:
        require(not file.exists() and not report.exists(), "archive exists")
        payload = encode(original())
    else:
        require(
            digest(file) == RAW and digest(report) == REPORT, "altered public evidence"
        )
        payload = file.read_bytes()
    require(sha256(payload).hexdigest() == RAW, "unreviewed archive")
    data = decode(payload)
    batches, expected = inputs.bind(git=git or create)
    result = {
        "archive_sha256": RAW,
        **audit(data, batches, expected, git=git or create, local=local or create),
    }
    if create:
        require(raw_digest(result) == REPORT, "unreviewed report")
        with file.open("xb") as f:
            f.write(payload)
        write(report, result)
    require(
        digest(file) == RAW
        and digest(report) == REPORT
        and typed_equal(private(report), result),
        "published summary mismatch",
    )
    return (*data, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("git", "local", "create"):
        parser.add_argument("--" + k, action="store_true")
    torch.set_num_threads(1)
    header, rows, images, results, report = study(**vars(parser.parse_args()))
    print(inputs.NAME, len(rows), len(images), report["checks"])
    print(RAW, REPORT)
