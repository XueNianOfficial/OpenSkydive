"""Single-use, offline CPU intervention. Preflight checks inputs without model forwards."""

import argparse
import os
import platform
import subprocess
import sys
from hashlib import sha256
from importlib.metadata import version

import cv2
import torch

from ..online.reader_plan import git_digests
from ..online.supervise import head
from ..overlap.disclosure import fingerprint, strict_json
from ..page_study.archive import encoded
from ..paired import ROOT
from ..paired.evidence import digest, new_run, require, run_path, write
from ..stripe_study.run import ENV, cpu_only, utc
from ..transient.consumption_plan import imported, inventory
from . import inference, inputs, metrics, numerics, verification

PROTOCOL = "5a54b7139b1040dbc260a335b5c86df9783265e0"
DOCS = {
    "research/EFFECT_BOUNDARY_PROTOCOL.md": "7e95df26bc5324752ab2aae97cef66f1a087fa2167668d39bc1add59348182ff",
    "research/EFFECT_BOUNDARY_PROTOCOL.en.md": "d2f1d413c6dfc6eae87d17b94a42772e8454b4140c44190bf4225b85c6bcc952",
}
BASE = "782e54807214f6268c96b08635ec927c44c18851421b9ea391f5210f125bfe89"
FILES = (
    "__init__",
    "boundary",
    "features",
    "inputs",
    "inference",
    "metrics",
    "numerics",
    "verification",
    "collect",
)
PRIVATE = run_path("trace-raw-" + inputs.NAME)
FOLDER = run_path(inputs.NAME)
MODULE = "openskydive.effect_study.collect"
ARTIFACTS = (
    "manifest.json",
    "actions.jsonl",
    "reader.jsonl",
    "effect.jsonl",
    "calls.jsonl",
    "checks.json",
    "complete.json",
)


def verify_revision(revision, files):
    added = {f"openskydive/effect_study/{name}.py" for name in FILES}
    old = {p: v for p, v in files.items() if p not in added}
    source = {
        f"openskydive/{path}.py"
        for path in (
            "page_study/archive",
            "page_study/reference",
            "online/actor",
            "online/audit",
            "online/publication_study",
            "paired/bridge",
            "paired/record",
            "duplex/streams",
            "relay/model",
            "relay/train",
            "relay/environment",
            "stripe_study/accuracy",
            "stripe_study/run",
        )
    }
    require(
        added <= files.keys()
        and len(old) == 399
        and fingerprint(old) == BASE
        and git_digests(PROTOCOL, old) == old
        and git_digests(revision, files) == files
        and git_digests(inputs.SOURCE, source).items() <= old.items()
        and DOCS == git_digests(PROTOCOL, DOCS) == git_digests(revision, DOCS),
        "unreviewed inference, inputs or protocol",
    )


def config():
    cpu_only()
    revision, files = head(), inventory()
    verify_revision(revision, files)
    require(
        {name: digest(ROOT / name) for name in DOCS} == DOCS
        and set(imported()) <= files.keys()
        and digest(inputs.CHECKPOINT) == inputs.WEIGHT
        and digest(inputs.page.RAW) == inputs.RAW
        and digest(inputs.page.REPORT) == inputs.REPORT,
        "unbound local source, checkpoint or input",
    )
    return {
        "format": inputs.FORMAT,
        "name": inputs.NAME,
        "protocol": PROTOCOL,
        "revision": revision,
        "sources": fingerprint(files),
        "page": inputs.RAW,
        "page_report": inputs.REPORT,
        "observer": inputs.WEIGHT,
        "device": "cpu",
        "torch_threads": torch.get_num_threads(),
        "opencv_threads": cv2.getNumThreads(),
        "python": platform.python_version(),
        "packages": {
            p: version(p) for p in ("torch", "numpy", "opencv-python-headless")
        },
        "clock": "historical_session_ns",
        "online": False,
    }


def prepare():
    frozen = config()
    batches, rows = inputs.bind(git=True)
    # Validate every elapsed interval and join before any real model is loaded.
    metrics.timing(rows)
    for row in rows:
        metrics.first_after(row)
    checks = inputs.originals(batches, rows)
    info = {
        **frozen,
        "inputs": checks,
        "actions": len(rows),
        "history": fingerprint(rows),
        "gallery": fingerprint(inputs.gallery(rows)),
    }
    require(config() == frozen, "source changed during audit")
    return info, batches, rows


def save(folder, rows, results):
    """Exclusive local files. Partial image and call data survive a failed run."""
    seen = set()
    directory = folder / "grids"
    directory.mkdir()
    with (folder / "actions.jsonl").open("xb") as out:
        for item in rows:
            out.write(encoded(item))
    with (
        (folder / "reader.jsonl").open("xb") as reader,
        (folder / "effect.jsonl").open("xb") as effect,
    ):
        for record, grid in results:
            if grid is None:
                effect.write(encoded(record))
                effect.flush()
            else:
                key = record["grid"]
                require(
                    type(key) is str
                    and len(key) == 64
                    and set(key) <= set("0123456789abcdef")
                    and sha256(grid).hexdigest() == key,
                    "wrong grid key",
                )
                if key not in seen:
                    with (directory / (key + ".f32")).open("xb") as f:
                        f.write(grid)
                    seen.add(key)
                reader.write(encoded(record))
                reader.flush()
    return sorted(seen)


def read_rows(folder, stem):
    with (folder / (stem + ".jsonl")).open("rb") as f:
        return [strict_json(line) for line in f]


def infer(folder, rows, reader, judge):
    """Flush each successful call, including those in an unfinished last action."""
    with (folder / "calls.jsonl").open("xb") as log:

        def on_call(identity, call):
            log.write(encoded([identity, call]))
            log.flush()

        return save(folder, rows, inference.outputs(reader, judge, rows, on_call))


def journal(outputs):
    return ([r["identity"], call] for r in outputs for call in r["calls"])


def check_journal(folder, outputs):
    with (folder / "calls.jsonl").open("rb") as f:
        for line, expected in zip(f, journal(outputs), strict=True):
            require(line == encoded(expected), "missing or reordered Effect call")


def run_child(pin):
    launch = strict_json((PRIVATE / "launch.json").read_bytes())
    require(
        launch["revision"] == head()
        and launch["pin"] == pin
        and not (PRIVATE / "exit.json").exists(),
        "invalid or finished run",
    )
    folder = new_run(inputs.NAME)
    stage = "input audit"
    try:
        info, batches, rows = prepare()
        require(fingerprint(info) == pin, "different preflight")
        write(folder / "manifest.json", info)
        stage = "model inference"
        reader, judge = inference.models()
        grids = infer(folder, rows, reader, judge)
        stage = "numerical checks"
        images, outputs = read_rows(folder, "reader"), read_rows(folder, "effect")
        check_journal(folder, outputs)
        audit = numerics.verify(folder, batches, rows, images, outputs)
        checks = verification.check(
            batches, rows, images, outputs, audit["differences"]
        )
        stage = "frozen metrics"
        write(
            folder / "checks.json",
            {
                "verified": checks,
                "independent": audit,
                "metrics": fingerprint(metrics.report(rows, outputs)),
            },
        )
        stage = "final checks"
        require(
            fingerprint(read_rows(folder, "actions")) == info["history"]
            and config().items() <= info.items()
            and set(imported()) <= inventory().keys()
            and inputs.originals(batches, rows) == info["inputs"],
            "inputs changed",
        )
        cpu_only()
        write(
            folder / "complete.json",
            {
                "pin": pin,
                "images": len(images),
                "actions": len(outputs),
                "calls": checks["effect"]["calls"],
                "grids": len(grids),
                "grid_keys": fingerprint(grids),
                "imports": imported(),
                "cuda_initialized": False,
                "files": {name: digest(folder / name) for name in ARTIFACTS[:-1]},
            },
        )
        print(inputs.NAME, "complete", fingerprint(checks), flush=True)
    except BaseException as exc:
        write(
            folder / "failure.json",
            {"stage": stage, "exception": type(exc).__name__, "message": str(exc)},
        )
        raise


def unused():
    require(not FOLDER.exists() and not PRIVATE.exists(), "preserve prior run")


def preflight():
    unused()
    info, _, _ = prepare()
    unused()
    return fingerprint(info)


def supervise(pin):
    require(pin == preflight(), "wrong frozen preflight")
    revision = head()
    PRIVATE.mkdir(parents=True, exist_ok=False)
    command = ["-X", "utf8", "-B", "-m", MODULE, "--child", pin]
    write(
        PRIVATE / "launch.json",
        {"revision": revision, "pin": pin, "start": utc(), "args": command},
    )
    status = None
    try:
        with (PRIVATE / "console.log").open("xb") as out:
            result = subprocess.run(
                [sys.executable, *command],
                env={**os.environ, **ENV, "PYTHONDONTWRITEBYTECODE": "1"},
                cwd=ROOT,
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=subprocess.STDOUT,
                timeout=300,
                check=False,
            )
        status = result.returncode
    finally:
        files = (
            {p.name: digest(p) for p in sorted(FOLDER.iterdir()) if p.is_file()}
            if FOLDER.exists()
            else {}
        )
        write(
            PRIVATE / "exit.json",
            {
                "status": status,
                "end": utc(),
                "revision": revision,
                "files": files,
                "launch": digest(PRIVATE / "launch.json"),
                "console": digest(PRIVATE / "console.log"),
            },
        )
    require(
        status == 0 and set(files) == set(ARTIFACTS) and revision == head(),
        "preserve partial data and halt",
    )
    print("verified exit", status, fingerprint(files))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--collect", metavar="PIN")
    mode.add_argument("--child", help=argparse.SUPPRESS)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.preflight:
        print("preflight", preflight())
    elif args.collect is not None:
        supervise(args.collect)
    else:
        run_child(args.child)
