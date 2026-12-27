"""One supervised visit01 run. The file-only preflight never opens Edge or loads weights."""

import argparse
import asyncio
import ctypes
import os
import platform
import subprocess
import sys
from ctypes import wintypes
from datetime import UTC, datetime, timedelta
from importlib.metadata import version
from pathlib import Path
from re import fullmatch

import cv2
import torch

from ..effect_study import inference, inputs
from ..online.reader_plan import git_digests
from ..online.supervise import head
from ..overlap.disclosure import fingerprint, strict_json
from ..paired import ROOT
from ..paired.evidence import digest, new_run, require, run_path, write
from ..stripe_study.run import ENV, cpu_only, utc
from ..transient.consumption_plan import imported, inventory
from . import admission, driver, journal, metrics, plan, validation, vision

PROTOCOL = "c77d46e9b520176d2596ce5d55b83d9f7b460981"
EXECUTION = "2949d7d6dd859aa1793e816f5dad5bafabfc2860"
BASE = "6f7a2fbe521d8cc1479c0f4a149b5b14388ecba4d77cb8194412c94a1b0f71c4"
DOCS = {
    "research/VISIT_PROTOCOL.md": "e443f9bcdd848671cfc0d5238a60363bb33711c4e59fc9522603e1b3da05808e",
    "research/VISIT_PROTOCOL.en.md": "68fcdaac0e3f777212ab34a4220cd2b9aed2dac22d71346ddb1d1926054bb7ef",
    "research/VISIT_EXECUTION.md": "bfa07915344f259b32150de0c3a1c2b472f57b5cb6131b4e7a99f49ab49c695d",
    "research/VISIT_EXECUTION.en.md": "1a3eba707c6cd719ad62edb8c5008146332a60635e5eb59a00b0309fbc2f7d87",
}
FILES = (
    "__init__",
    "admission",
    "collect",
    "contrasts",
    "driver",
    "events",
    "journal",
    "local",
    "metrics",
    "plan",
    "timing",
    "validation",
    "vision",
)
TEST = "tests/test_visit_identity.py"
MODULE = "openskydive.visit_study.collect"
PRIVATE = run_path("trace-raw-" + plan.NAME)
FOLDER = run_path(plan.NAME)
HOST = ROOT / "artifacts/agent2-publication-checks/visit-work"
ARTIFACTS = (
    "manifest.json",
    "sources.json",
    "board.jsonl",
    "resources.jsonl",
    "lifecycle.jsonl",
    "journal.jsonl",
    "episodes.jsonl",
    "checks.json",
    "complete.json",
)
LIMIT = 360
REMAINING = 420


def verify_revision(revision, files):
    new = {f"openskydive/visit_study/{name}.py" for name in FILES}
    previous = {k: v for k, v in files.items() if k not in new}
    first = {k: v for k, v in DOCS.items() if "PROTOCOL" in k}
    require(
        new <= files.keys()
        and len(previous) == 412
        and fingerprint(previous) == BASE
        and git_digests(EXECUTION, previous) == previous
        and git_digests(revision, files) == files
        and git_digests(PROTOCOL, first) == first
        and git_digests(EXECUTION, DOCS) == DOCS == git_digests(revision, DOCS),
        "different protocol, baseline or collector",
    )


def config():
    cpu_only()
    revision, files = head(), inventory()
    verify_revision(revision, files)
    tests = git_digests(revision, [TEST])
    require(
        {name: digest(ROOT / name) for name in DOCS} == DOCS
        and tests[TEST] == digest(ROOT / TEST)
        and set(imported()) <= files.keys()
        and digest(inputs.CHECKPOINT) == inputs.WEIGHT == plan.OBSERVER
        and sys.version_info[:2] == (3, 12)
        and Path.cwd().resolve() == ROOT,
        "inconsistent source, runtime or weight bytes",
    )
    return {
        "name": plan.NAME,
        "format": plan.FORMAT,
        "protocol": PROTOCOL,
        "execution": EXECUTION,
        "revision": revision,
        "sources": fingerprint(files),
        "test": tests[TEST],
        "font": digest(Path(os.environ["WINDIR"]) / "Fonts" / "msyh.ttc"),
        "observer": plan.OBSERVER,
        "options": dict(plan.OPTIONS),
        "schedule": plan.order(),
        "device": "cpu",
        "torch_threads": torch.get_num_threads(),
        "opencv_threads": cv2.getNumThreads(),
        "python": platform.python_version(),
        "packages": {
            p: version(p)
            for p in (
                "torch",
                "numpy",
                "opencv-python-headless",
                "pillow",
                "playwright",
            )
        },
        "clock": "relative_perf_counter_ns",
        "scope": "isolated_headless_relay_repeated_open",
    }


def in_job():
    """The outer launcher binds its waiting bootstrap before starting this process."""
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    get = kernel.GetCurrentProcess
    get.argtypes = []
    get.restype = wintypes.HANDLE
    check = kernel.IsProcessInJob
    check.argtypes = [wintypes.HANDLE, wintypes.HANDLE, ctypes.POINTER(wintypes.BOOL)]
    check.restype = wintypes.BOOL
    result = wintypes.BOOL()
    return bool(check(get(), None, ctypes.byref(result)) and result.value)


def utc_time(value):
    result = datetime.fromisoformat(value)
    require(result.tzinfo and not result.utcoffset(), "expected UTC reservation")
    return result


def arguments(pin):
    require(type(pin) is str and fullmatch("[0-9a-f]{64}", pin), "missing input pin")
    return ["-X", "utf8", "-B", "-m", MODULE, "--child", pin]


def check_guard(guard, stage, revision, args, now, seconds):
    start = utc_time(guard["start"])
    cutoff = utc_time(guard["cutoff"])
    require(
        guard["stage"] == stage
        and fullmatch("[0-9]{10,12}", guard["issue"])
        and guard["revision"] == revision
        and guard["args"] == args
        and start <= now
        and now + timedelta(seconds=seconds) <= cutoff <= start + timedelta(minutes=20),
        "missing confirmation, changed command or insufficient time",
    )


def guarded(stage, args, seconds):
    guard = strict_json((HOST / (stage + "-guard.json")).read_bytes())
    require(
        in_job()
        and not (HOST / (stage + ".json")).exists()
        and guard["wrapper"] == digest(HOST / "slot.py"),
        "require the live host supervisor",
    )
    check_guard(guard, stage, head(), args, datetime.now(UTC), seconds)
    return guard


def unused():
    require(not PRIVATE.exists() and not FOLDER.exists(), "preserve earlier run")


def preflight():
    unused()
    guard = guarded("preflight", ["-m", MODULE, "--preflight"], 10)
    info = config()
    require(info["sources"] == guard["sources"], "unexpected source inventory")
    unused()
    return fingerprint(info)


def file_list(folder):
    return {
        p.relative_to(folder).as_posix(): digest(p)
        for p in sorted(folder.rglob("*"))
        if p.is_file()
    }


def inspect(folder):
    episodes = journal.rows(folder / "episodes.jsonl")
    lifecycle = journal.rows(folder / "lifecycle.jsonl")
    resources = admission.evidence(folder)
    journal.verify(folder, episodes)
    checks = validation.verify(episodes, lifecycle, resources)
    return {
        "verified": checks,
        "lifecycle": lifecycle,
        "resources": fingerprint(resources),
        "metrics": fingerprint(metrics.report(episodes)),
    }


def execute(folder):
    """Only this path samples resources, loads the models and interacts with the page."""
    with (
        (folder / "board.jsonl").open("xb") as board,
        (folder / "resources.jsonl").open("xb") as checks,
        (folder / "journal.jsonl").open("xb") as events,
        (folder / "episodes.jsonl").open("xb") as rows,
        (folder / "lifecycle.jsonl").open("xb") as life,
        admission.Monitor(board, checks) as monitor,
    ):
        monitor.admit()
        monitor.check("load", 0)
        reader, judge = inference.models()
        store = journal.Store(folder, events)
        observer = vision.Observer(reader, judge, store, monitor.now)
        asyncio.run(driver.collect(observer, monitor, rows, life))
        monitor.finish()


def child(pin):
    launch = strict_json((PRIVATE / "launch.json").read_bytes())
    require(
        launch["revision"] == head()
        and launch["pin"] == pin
        and launch["args"] == arguments(pin)
        and not (PRIVATE / "exit.json").exists()
        and launch["guard"] == digest(HOST / "formal-guard.json")
        and in_job()
        and utc_time(launch["start"])
        <= datetime.now(UTC)
        < utc_time(launch["cutoff"]) - timedelta(seconds=LIMIT),
        "unverified or expired child",
    )
    folder = new_run(plan.NAME)
    stage = "files"
    try:
        info = config()
        require(fingerprint(info) == pin, "different preflight bytes")
        write(folder / "manifest.json", info)
        sources = inventory()
        require(fingerprint(sources) == info["sources"], "source inventory changed")
        write(folder / "sources.json", sources)
        stage = "admission and isolated episodes"
        execute(folder)
        stage = "validate journal and calculate frozen statistics"
        checks = inspect(folder)
        write(folder / "checks.json", checks)
        stage = "seal original inventory"
        require(config() == info, "input changes")
        cpu_only()
        require(
            {p.name for p in folder.iterdir()} == {*ARTIFACTS[:-1], *journal.SUFFIX},
            "unexpected raw inventory",
        )
        write(
            folder / "complete.json",
            {
                "pin": pin,
                "verified": checks["verified"],
                "imports": imported(),
                "cuda_initialized": False,
                "files": file_list(folder),
            },
        )
        print(plan.NAME, "complete", fingerprint(checks), flush=True)
    except BaseException as exc:
        write(
            folder / "failure.json",
            {"stage": stage, "exception": type(exc).__name__, "message": str(exc)},
        )
        raise


def supervise(pin):
    cpu_only()
    unused()
    command = arguments(pin)
    args = ["-m", MODULE, "--collect", pin]
    guard = guarded("formal", args, REMAINING)
    earlier = strict_json((HOST / "preflight-guard.json").read_bytes())
    require(
        earlier["issue"] != guard["issue"]
        and earlier["revision"] == guard["revision"]
        and earlier["sources"] == guard["sources"]
        and (HOST / "preflight.log").read_text("utf8").strip() == "preflight " + pin,
        "missing independent formal confirmation or preflight",
    )
    start = utc()
    check_guard(guard, "formal", guard["revision"], args, utc_time(start), REMAINING)
    PRIVATE.mkdir(parents=True, exist_ok=False)
    write(
        PRIVATE / "launch.json",
        {
            "revision": guard["revision"],
            "pin": pin,
            "args": command,
            "start": start,
            "cutoff": guard["cutoff"],
            "guard": digest(HOST / "formal-guard.json"),
        },
    )
    status = None
    console = PRIVATE / "console.log"
    try:
        with console.open("xb") as output:
            result = subprocess.run(
                [sys.executable, *command],
                cwd=ROOT,
                env={**os.environ, **ENV, "PYTHONDONTWRITEBYTECODE": "1"},
                stdin=subprocess.DEVNULL,
                stdout=output,
                stderr=subprocess.STDOUT,
                timeout=LIMIT,
                check=False,
            )
        status = result.returncode
    except subprocess.TimeoutExpired:
        status = 124
        raise
    finally:
        ended = utc()
        files = file_list(FOLDER)
        write(
            PRIVATE / "exit.json",
            {
                "status": status,
                "end": ended,
                "revision": guard["revision"],
                "files": files,
                "launch": digest(PRIVATE / "launch.json"),
                "console": digest(console) if console.exists() else None,
            },
        )
    require(
        status == 0
        and set(ARTIFACTS) <= files.keys()
        and guard["revision"] == head()
        and utc_time(ended) < utc_time(guard["cutoff"]),
        "failed or incomplete child; retain all output",
    )
    final = strict_json((FOLDER / "complete.json").read_bytes())
    lines = console.read_text("utf8", errors="replace").splitlines()
    ack = (
        plan.NAME
        + " complete "
        + fingerprint(strict_json((FOLDER / "checks.json").read_bytes()))
    )
    require(
        final["pin"] == pin
        and files
        == {**final["files"], "complete.json": digest(FOLDER / "complete.json")}
        and lines.count(ack) == 1
        and lines[-1] == ack,
        "missing completion or inconsistent artifacts",
    )
    cpu_only()
    print("verified exit", status, fingerprint(files))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--preflight", action="store_true")
    action.add_argument("--collect", metavar="PIN")
    action.add_argument("--child", help=argparse.SUPPRESS)
    options = parser.parse_args()
    torch.set_num_threads(1)
    if options.preflight:
        print("preflight", preflight())
    elif options.collect is not None:
        supervise(options.collect)
    else:
        child(options.child)
