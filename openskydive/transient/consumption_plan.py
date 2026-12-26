"""Immutable design, CPU preflight and independent supervision for pulse04."""

import argparse
import os
import re
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import torch

from ..online.reader_plan import git_digests
from ..online.supervise import head
from ..overlap.disclosure import STATIC, fingerprint
from ..overlap.proof import physical_zero
from ..paired import ROOT
from ..paired.evidence import digest, identify, require, run_path, write
from ..paired.publication_audit import PUBLICATION_SCHEMA
from ..paired.run import sources as paired_sources
from .consumer import ROLES

NAME = "pulse04"
SUITE = "pulse-consumption"
SCOPE = "isolated_headless_edge_live_qwen_cuda_reader_localization_only"
PROTOCOL = "42b8e6d52bdf35fd0916d41af3eb76d5cb6f06b2"
BASE = "44201291cbc89530898bf2aae4c3c9dc24382f56"
ORDER = "876fbf123b1500f2fdfbd62d468424a7d7e534efd1d55afc12489048392c2c01"
DOCS = {
    "research/PULSE_CONSUMPTION_PROTOCOL.md": "e1087232a316520584170967d73d0b30dc1bb889f0a4b186b93cf9e0fd541da7",
    "research/PULSE_CONSUMPTION_PROTOCOL.en.md": "4f4b2a04a0fcb638b2d7929051a0652d1b32e1c27b829d53eed340af44f8e96b",
}
LOCKED = (
    "paired/pulse",
    "paired/bridge",
    "paired/record",
    "paired/publication_audit",
    "duplex/streams",
    "relay/model",
    "relay/runtime",
    "relay/environment",
    "relay/desk",
    "studio/capture",
    "atlas/semantic",
    "paired/hardware",
    "paired/run",
)
LAYOUTS = (
    (7650, 40, "POC", "COP"),
    (7650, 75, "PCO", "CPO"),
    (7654, 40, "OCP", "PCO"),
    (7654, 75, "OPC", "POC"),
    (7658, 40, "CPO", "OPC"),
    (7658, 75, "COP", "OCP"),
)
TOKEN = "OPENSKYDIVE_PULSE_SESSION"
ARGS = ["-X", "utf8", "-B", "-m", "openskydive.transient.consumption_run", NAME]


def design():
    rows = []
    for seed, duration, ab, ba in LAYOUTS:
        for pair, roles in enumerate((ab, ba)):
            for role in roles:
                for mode in (("paced", "priority"), ("priority", "paced"))[pair]:
                    rows.append([seed, duration, pair, role, mode])
    require(fingerprint(rows) == ORDER, "unregistered pulse order")
    return [
        {
            "run": f"c{i:02d}-{role}-{mode}",
            "seed": seed,
            "duration_ms": duration,
            "timer": "wall",
            "publication_audit": True,
            "publication_schema": PUBLICATION_SCHEMA,
            "mode": mode,
            "pair": pair,
            "role": role,
        }
        for i, (seed, duration, pair, role, mode) in enumerate(rows, 1)
    ]


def warmups():
    first = design()[0]
    return [{**first, "role": role, "run": "warm-" + role} for role in ROLES]


def inventory():
    return {
        p.relative_to(ROOT).as_posix(): digest(p)
        for p in sorted((ROOT / "openskydive").rglob("*.py"))
    }


def imported():
    return sorted(
        {
            Path(module.__file__).resolve().relative_to(ROOT).as_posix()
            for name, module in sys.modules.copy().items()
            if (
                name == "openskydive"
                or name.startswith("openskydive.")
                or name == "__main__"
            )
            and getattr(module, "__file__", None)
        }
    )


def check_revision(revision, files):
    require(
        files == git_digests(revision, files)
        and git_digests(BASE, [f"openskydive/{s}.py" for s in LOCKED]).items()
        <= files.items()
        and git_digests(PROTOCOL, DOCS) == git_digests(revision, DOCS) == DOCS,
        "wrong Git bytes or frozen inputs",
    )


def preflight():
    revision = head()
    files = inventory()
    check_revision(revision, files)
    require(
        all(digest(ROOT / doc) == expected for doc, expected in DOCS.items()),
        "changed preregistration",
    )
    meta = identify()
    require(
        all(fingerprint(meta[key]) == val for key, val in STATIC.items())
        and meta["python"] == "3.12.13"
        and not torch.cuda.is_initialized(),
        "unexpected models, packages or device state",
    )
    return {
        "head": revision,
        "protocol": PROTOCOL,
        "sources": fingerprint(files),
        "source_count": len(files),
        "paired_sources": fingerprint(paired_sources()),
        "models": fingerprint(meta),
        "order": ORDER,
        "trials": len(design()),
        "warmups": len(warmups()),
    }


def child_environment(device, token):
    return {
        **os.environ,
        TOKEN: token,
        "CUDA_VISIBLE_DEVICES": device,
        "HF_HUB_OFFLINE": "1",
        "HF_HUB_DISABLE_PROGRESS_BARS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    }


def supervise(pre):
    folder = run_path(NAME)
    logs = run_path("trace-raw-" + NAME)
    require(
        not folder.exists() and head() == pre["head"] and not logs.exists(),
        "choose an unoccupied preregistered ID and a clean revision",
    )
    card = physical_zero()
    session = os.urandom(16).hex()
    logs.mkdir(parents=True, exist_ok=False)
    write(
        logs / "launch.json",
        {
            "start": datetime.now(UTC).isoformat(),
            "preflight": pre,
            "args": ARGS,
            "device": card,
            "session": session,
        },
    )
    status = pid = None
    try:
        with (
            (logs / "console.log").open("xb") as out,
            subprocess.Popen(
                [sys.executable, *ARGS],
                cwd=ROOT,
                env=child_environment(card, session),
                stdout=out,
                stderr=subprocess.STDOUT,
            ) as proc,
        ):
            pid = proc.pid
            status = proc.wait()
    finally:
        write(
            logs / "exit.json",
            {
                "session": session,
                "pid": pid,
                "status": status,
                "end": datetime.now(UTC).isoformat(),
                "head": subprocess.check_output(
                    ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
                ).strip(),
                "files": {p.name: digest(p) for p in sorted(folder.glob("*.json"))},
            },
        )
    require(type(status) is int and status == 0, "pulse04 failed; retain local logs")
    require(head() == pre["head"], "changed collector")
    from ..overlap.proof import private

    child = private(logs / "child.json")
    require(
        child["session"] == session
        and child["device"] == card
        and type(child["pid"]) is int
        and child["pid"] == pid
        and pid > 0
        and re.fullmatch("[a-f0-9]{64}", child["postflight"])
        and child["postflight"] == digest(folder / "postflight.json"),
        "missing child completion",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--collect", action="store_true", help="Start the one live GPU series"
    )
    options = parser.parse_args()
    pre = preflight()
    print(pre, flush=True)
    if options.collect:
        supervise(pre)
        print(NAME, "complete")
