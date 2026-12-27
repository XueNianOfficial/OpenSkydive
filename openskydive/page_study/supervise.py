"""Preflight, or launch exactly one registered wave after a fresh CPU screen."""

import argparse
import asyncio
import os
import subprocess
import sys
from datetime import UTC, datetime

import torch

from ..online.publication_study import fingerprint
from ..online.supervise import head
from ..paired import ROOT
from ..paired.evidence import digest, require, run_path, write
from ..paired.evidence import load as read
from ..stripe_study import archive
from . import collect, load, plan, reader


async def preflight():
    settings, _, models = plan.prepare()
    require(
        read(archive.REPORT)["selection"]
        == {
            "qualified": ["P2", "P3", "P4"],
            "next_trial": "P4",
            "reference_valid": True,
        },
        "P4 not selected by the registered offline rule",
    )
    with reader.helpers() as executor:
        check = await reader.probe(reader.worker_for(models), executor)
    plan.cpu_only()
    return {"settings": settings, "workers": check}


def occupied(name):
    return run_path(name).exists() or plan.private(name).exists()


def verify_batch(name, revision, pin):
    """Integrity only. No per-arm outcomes are scored between batches or waves."""
    path = run_path(name)
    private = plan.private(name)
    launch, receipt = (read(private / (k + ".json")) for k in ("launch", "exit"))
    names = [x["run"] for x in plan.order(1, plan.DESIGN[name][1])]
    require(
        launch["args"] == plan.arguments(name, pin)
        and launch["head"] == receipt["head"] == revision
        and launch["threads"] == 1
        and launch["cuda_mask_empty"] is True
        and type(receipt["status"]) is int
        and receipt["status"] == 0
        and launch["start"] < receipt["end"]
        and receipt["files"] == {p.name: digest(p) for p in path.glob("*.json")}
        and set(receipt["files"])
        == {"manifest.json", "postflight.json", *(n + ".json" for n in names)}
        and {p.name for p in private.iterdir()}
        == {"launch.json", "exit.json", "console.log"},
        "failed process, wrong plan or missing outputs",
    )
    m, p = (read(path / (k + ".json")) for k in ("manifest", "postflight"))
    require(
        fingerprint(m["reader_partition"]) == fingerprint(plan.selection(name))
        and fingerprint(m["order"]) == m["reader_partition"]["layout_order"]
        and fingerprint(m["models"]) == plan.MODELS
        and p["torch_cuda_initialized"] is False
        and list(p["grid_index"]) == names
        and p["worker_check"] == m["worker_check"]
        and all(p["grid_index"].values()),
        "incomplete registered page batch",
    )
    expected = [f"{name} {n} {len(p['grid_index'][n])} complete" for n in names] + [
        name + " exit " + fingerprint(p["grid_index"])
    ]
    console = private / "console.log"
    require(
        console.read_text("utf8").splitlines() == expected,
        "missing progress or unexpected process output",
    )
    return {p.name: digest(p) for p in sorted(private.iterdir())}


def completed(index, pre):
    folder = plan.series(index)
    require(read(folder / "preflight.json") == pre, "different previous preflight")
    load.original_guard(read(folder / "guard.json"), index)
    load.ledger(folder / "during.jsonl")
    pin = fingerprint(pre)
    revision = pre["settings"]["revision"]
    checks = {name: verify_batch(name, revision, pin) for name in plan.wave(index)}
    actual = read(folder / "complete.json")
    require(
        list(actual["batches"]) == list(checks)
        and actual["batches"] == checks
        and actual["pin"] == pin
        and actual["during"] == digest(folder / "during.jsonl")
        and actual["guard"] == digest(folder / "guard.json"),
        "changed wave receipt",
    )
    return actual


def available(index, pre):
    require(not plan.series(index).exists(), "wave already started")
    if index == 2:
        completed(1, pre)
    else:
        require(not plan.series(2).exists(), "second wave already started")
    require(
        not any(occupied(k) for k, (n, _, _) in plan.DESIGN.items() if n >= index),
        "occupied page ID",
    )


def launch(name, pin, revision, meter):
    require(not occupied(name) and head() == revision, "occupied batch or changed tree")
    args = plan.arguments(name, pin)
    path = plan.private(name)
    path.mkdir(parents=True, exist_ok=False)
    write(
        path / "launch.json",
        {
            "head": revision,
            "start": plan.utc(),
            "args": args,
            "threads": 1,
            "cuda_mask_empty": True,
        },
    )
    status = None
    try:
        with (
            (path / "console.log").open("xb") as stream,
            subprocess.Popen(
                [sys.executable, *args],
                cwd=ROOT,
                env={**os.environ, **plan.ENV, "PYTHONDONTWRITEBYTECODE": "1"},
                stdin=subprocess.DEVNULL,
                stdout=stream,
                stderr=subprocess.STDOUT,
            ) as process,
        ):
            while True:
                try:
                    status = process.wait(timeout=1)
                    break
                except subprocess.TimeoutExpired:
                    meter.sample()
    finally:
        write(
            path / "exit.json",
            {
                "head": revision,
                "status": status,
                "end": plan.utc(),
                "files": {
                    p.name: digest(p) for p in sorted(run_path(name).glob("*.json"))
                },
            },
        )
    require(head() == revision and status == 0, f"{name} failed; stop and preserve")
    return verify_batch(name, revision, pin)


def run_wave(index, pre, latest):
    names = plan.wave(index)
    revision = pre["settings"]["revision"]
    pin = fingerprint(pre)
    available(index, pre)
    guard = load.screen(index, latest)
    if guard is None:
        return 2
    load.original_guard(guard, index)
    require(head() == revision and not any(map(occupied, names)), "changed after guard")
    now = datetime.now(UTC)
    age = (now - datetime.fromisoformat(guard["admitted"])).total_seconds()
    if not (0 <= age < 1 and now < latest):
        print("stale screen; no launch", flush=True)
        return 2
    folder = plan.series(index)
    folder.mkdir(exist_ok=False)
    write(folder / "preflight.json", pre)
    write(folder / "guard.json", guard)
    checks = {}
    with (folder / "during.jsonl").open("x", encoding="utf8", newline="\n") as f:
        meter = load.Monitor(f)
        try:
            for name in names:
                print(name, plan.DESIGN[name], "launch", plan.utc(), flush=True)
                checks[name] = launch(name, pin, revision, meter)
        finally:
            meter.sample()
    require(meter.samples and head() == revision, "missing load or changed tree")
    write(
        folder / "complete.json",
        {
            "pin": pin,
            "batches": checks,
            "guard": digest(folder / "guard.json"),
            "during": digest(folder / "during.jsonl"),
            "end": plan.utc(),
        },
    )
    print("verified wave", index, fingerprint(completed(index, pre)), flush=True)
    return 0


def child(name, pin):
    """Reject direct launches and mismatched or partially completed batches."""
    index = plan.DESIGN[name][0]
    pre = read(plan.series(index) / "preflight.json")
    launch = read(plan.private(name) / "launch.json")
    guard = read(plan.series(index) / "guard.json")
    load.original_guard(guard, index)
    names = plan.wave(index)
    position = names.index(name)
    require(
        fingerprint(pre) == pin
        and launch["args"] == plan.arguments(name, pin)
        and launch["head"] == pre["settings"]["revision"] == head()
        and not (plan.private(name) / "exit.json").exists()
        and not (plan.series(index) / "complete.json").exists()
        and all((plan.private(n) / "exit.json").is_file() for n in names[:position])
        and not any(map(occupied, names[position + 1 :]))
        and guard["admitted"] <= launch["start"]
        and (position > 0 or launch["start"] < guard["latest"])
        and not run_path(name).exists(),
        "missing, mismatched or closed supervision",
    )
    asyncio.run(collect.run(name, pin))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--collect", type=int, choices=(1, 2))
    mode.add_argument("--child", choices=tuple(plan.DESIGN), help=argparse.SUPPRESS)
    parser.add_argument("--pin", help="Exact preflight fingerprint")
    parser.add_argument("--latest-start", type=datetime.fromisoformat)
    opt = parser.parse_args()
    torch.set_num_threads(1)
    plan.cpu_only()
    if opt.child:
        require(opt.pin and opt.latest_start is None, "missing child pin")
        child(opt.child, opt.pin)
        return 0
    pre = asyncio.run(preflight())
    print("page preflight", pre, fingerprint(pre), flush=True)
    if opt.collect:
        require(
            opt.pin == fingerprint(pre) and opt.latest_start is not None,
            "missing cutoff or unexpected preflight",
        )
        return run_wave(opt.collect, pre, opt.latest_start)
    require(not opt.pin and opt.latest_start is None, "incomplete collection request")
    return 0


if __name__ == "__main__":
    sys.exit(main())
