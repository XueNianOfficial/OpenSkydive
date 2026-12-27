"""Preflight the sealed images or measure the offline Reader study once."""

import argparse
import json
import os
import platform
import subprocess
import sys
from datetime import UTC, datetime
from hashlib import sha256

import cv2
import numpy as np
import torch

from ..online.models import cpu_models
from ..online.publication_study import MODELS, fingerprint
from ..online.reader_plan import git_digests
from ..online.reader_study import COLLECTOR
from ..online.supervise import head
from ..paired import ROOT
from ..paired.evidence import digest, load, new_run, require, run_path, write
from ..relay import CLASSES, HEIGHT, WIDTH
from ..transient.consumption_plan import imported, inventory
from . import design, stripes, workers

PRIVATE = run_path("trace-raw-" + design.NAME)
FOLDER = run_path(design.NAME)
MODULE = "openskydive.stripe_study.run"
FILES = ("__init__", "design", "stripes", "workers", "run")
LOCKED = (
    "online/models",
    "online/affinity",
    "online/placement",
    "online/reproduce",
    "relay/model",
    "relay/receipt",
    "recall/__init__",
    "recall/delta",
)
ENV = {
    "CUDA_VISIBLE_DEVICES": "",
    "HF_HUB_OFFLINE": "1",
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
}


def utc():
    return datetime.now(UTC).isoformat()


def cpu_only():
    require(
        all(os.environ.get(k) == v for k, v in ENV.items())
        and not torch.cuda.is_initialized()
        and torch.get_num_threads() == 1
        and cv2.getNumThreads() == 32
        and sys.platform == "win32",
        "expected the original host, CPU only, with one Torch/OMP/MKL thread",
    )


def sources():
    revision = head()
    files = inventory()
    changed = {f"openskydive/stripe_study/{f}.py" for f in FILES}
    old = {k: v for k, v in files.items() if k not in changed}
    pinned = [f"openskydive/{name}.py" for name in LOCKED]
    require(
        changed <= files.keys()
        and len(old) == 369
        and fingerprint(old) == design.BASE_SOURCES
        and git_digests(design.PROTOCOL, old) == old
        and git_digests(COLLECTOR, pinned).items() <= old.items()
        and git_digests(revision, files) == files
        and git_digests(revision, design.DOCS)
        == git_digests(design.PROTOCOL, design.DOCS)
        == {p: digest(ROOT / p) for p in design.DOCS}
        == design.DOCS
        and set(imported()) <= files.keys(),
        "unexpected collector or baseline",
    )
    return revision, fingerprint(files)


def frame(key, entry):
    path = run_path(entry["batch"]) / "images" / (key + ".png")
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    require(bgr is not None and bgr.shape == (HEIGHT, WIDTH, 3), "invalid original PNG")
    rgb = np.ascontiguousarray(bgr[:, :, ::-1])
    require(sha256(rgb).hexdigest() == key, "original pixels changed")
    rgb.setflags(write=False)
    return rgb


def setup():
    cpu_only()
    revision, files = sources()
    _, samples = design.records(git=True, local=True)
    for key, entry in samples.items():
        frame(key, entry)
    jobs = design.schedule(samples)
    models = cpu_models()
    require(fingerprint(models.meta) == MODELS, "wrong weights")
    reader = models.vision.reader.eval().requires_grad_(False)
    geometry = stripes.geometry(reader)
    require(
        all(
            t.device.type == "cpu"
            and t.dtype == torch.float32
            and (t.ndim != 4 or t.is_contiguous(memory_format=torch.channels_last))
            for t in reader.parameters()
        ),
        "unexpected Reader memory format",
    )
    cpu_only()
    return (
        {
            "name": design.NAME,
            "scope": design.SCOPE,
            "protocol": design.PROTOCOL,
            "revision": revision,
            "sources": files,
            "models": MODELS,
            "order": design.ORDER,
            "keys": design.KEYS,
            "cohort": fingerprint(samples),
            "geometry": list(geometry),
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "numpy": np.__version__,
            "opencv": cv2.__version__,
            "opencv_threads": cv2.getNumThreads(),
            "torch_threads": torch.get_num_threads(),
            "env": ENV,
            "cuda_initialized": False,
        },
        reader,
        samples,
        jobs,
    )


def grid_bytes(grid):
    require(
        grid.shape == (1, CLASSES, stripes.ROWS, stripes.COLUMNS)
        and grid.device.type == "cpu"
        and grid.dtype == torch.float32,
        "unexpected full grid",
    )
    raw = grid.detach().contiguous().numpy()
    require(np.isfinite(raw).all(), "nonfinite logits")
    return raw.astype("<f4", copy=False).tobytes()


def store(block, grid_dir, seen):
    saved = []
    for record, (grid, scores, cells) in block:
        raw = grid_bytes(grid)
        key = sha256(raw).hexdigest()
        if key not in seen:
            with (grid_dir / (key + ".f32")).open("xb") as f:
                f.write(raw)
            seen.add(key)
        saved.append(
            {**record, "grid": key, "scores": scores.tolist(), "cells": cells.tolist()}
        )
    return saved


def measure(reader, samples, jobs, folder, config, pin):
    clock = workers.stopwatch()
    worker = workers.Bound(reader, clock)
    grid_dir = folder / "grids"
    grid_dir.mkdir(exist_ok=False)
    seen = set()
    with workers.pool(clock) as (vision, helpers, pool_ns):
        sentinels = workers.sentinels(worker, vision, helpers)
        require(
            fingerprint({"config": config, "check": sentinels}) == pin,
            "changed worker preflight",
        )
        write(
            folder / "pool.json",
            {
                "start_ns": pool_ns,
                "check": sentinels,
                "affinity": worker.schedule.manifest(),
            },
        )
        with (folder / "calls.jsonl").open("xb") as stream:
            for i, (r, key, arms) in enumerate(jobs):
                rgb = frame(key, samples[key])
                block = [
                    workers.measure(a, rgb, worker, vision, helpers, clock)
                    for a in arms
                ]
                payload = {
                    "round": r,
                    "rgb": key,
                    "calls": store(block, grid_dir, seen),
                }
                stream.write(
                    json.dumps(payload, separators=(",", ":"), allow_nan=False).encode()
                    + b"\n"
                )
                stream.flush()
                if (i + 1 - design.WARM) % len(samples) == 0:
                    print("round", r, "blocks", i + 1, flush=True)
                cpu_only()
            require(
                workers.sentinels(worker, vision, helpers) == sentinels,
                "unexpected final worker state",
            )
    require(
        {f.name for f in grid_dir.iterdir()} == {key + ".f32" for key in seen}
        and all(digest(f) == f.stem for f in grid_dir.iterdir()),
        "incorrect local grid inventory",
    )
    return {
        "grids": len(seen),
        "grid_keys": fingerprint(sorted(seen)),
        "blocks": len(jobs),
    }


def preflight():
    config, reader, _, _ = setup()
    clock = workers.stopwatch()
    with workers.pool(clock) as (vision, helpers, _):
        result = workers.sentinels(workers.Bound(reader, clock), vision, helpers)
    cpu_only()
    return fingerprint({"config": config, "check": result})


def child(pin):
    launch = load(PRIVATE / "launch.json")
    require(
        launch["pin"] == pin
        and launch["revision"] == head()
        and not (PRIVATE / "exit.json").exists(),
        "missing or completed launch",
    )
    folder = new_run(design.NAME)
    config, reader, samples, jobs = setup()
    require(config["revision"] == launch["revision"], "collector changed")
    write(folder / "manifest.json", config)
    results = measure(reader, samples, jobs, folder, config, pin)
    sentinels = load(folder / "pool.json")["check"]
    require(
        fingerprint({"config": config, "check": sentinels}) == pin
        and config == setup()[0],
        "changed preflight, sources or inputs",
    )
    cpu_only()
    write(
        folder / "complete.json",
        {**results, "imports": imported(), "cuda_initialized": False},
    )
    print(design.NAME, "complete", fingerprint(results), flush=True)


def supervise(pin):
    require(not FOLDER.exists() and not PRIVATE.exists(), "occupied experiment")
    require(preflight() == pin, "mismatched preflight")
    revision = head()
    PRIVATE.mkdir(parents=True, exist_ok=False)
    args = ["-X", "utf8", "-B", "-m", MODULE, "--child", pin]
    write(
        PRIVATE / "launch.json",
        {"revision": revision, "pin": pin, "start": utc(), "args": args},
    )
    status = None
    try:
        with (PRIVATE / "console.log").open("xb") as out:
            result = subprocess.run(
                [sys.executable, *args],
                env={**os.environ, **ENV, "PYTHONDONTWRITEBYTECODE": "1"},
                cwd=ROOT,
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=subprocess.STDOUT,
                timeout=600,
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
        status == 0
        and revision == head()
        and set(files)
        == {"manifest.json", "pool.json", "calls.jsonl", "complete.json"},
        "preserve partial results and stop",
    )
    print(
        "verified exit",
        status,
        fingerprint(files),
        load(FOLDER / "complete.json")["blocks"],
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--child", help=argparse.SUPPRESS)
    mode.add_argument("--collect", metavar="PREFLIGHT_SHA256")
    opt = cli.parse_args()
    torch.set_num_threads(1)
    if opt.child:
        child(opt.child)
    elif opt.collect:
        supervise(opt.collect)
    else:
        print(preflight())
