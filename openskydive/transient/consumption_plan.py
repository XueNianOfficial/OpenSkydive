"""Frozen pulse04 design with direct CPython supervision for pulse05."""

import argparse
import ast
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
from ..overlap.proof import physical_zero, private
from ..paired import ROOT
from ..paired.evidence import digest, identify, require, run_path, write
from ..paired.publication_audit import PUBLICATION_SCHEMA
from ..paired.run import sources as paired_sources
from .consumer import ROLES
from .process import (
    TOKEN,
    creation_ticks,
    handshake,
    interpreter,
    probe,
    runtime_identity,
    verify_direct,
)

NAME = "pulse05"
SUITE = "pulse-consumption"
SCOPE = "isolated_headless_edge_live_qwen_cuda_reader_localization_only"
PROTOCOL = "42b8e6d52bdf35fd0916d41af3eb76d5cb6f06b2"
RETRY = "e691cd91d301772005e2e5fef7a9b0d04bb2c2ad"
PREVIOUS = "ce66405ce8e1946cfbcd774c195b3b1ecfa06b48"
BASE = "44201291cbc89530898bf2aae4c3c9dc24382f56"
ORDER = "876fbf123b1500f2fdfbd62d468424a7d7e534efd1d55afc12489048392c2c01"
DOCS = {
    "research/PULSE_CONSUMPTION_PROTOCOL.md": "e1087232a316520584170967d73d0b30dc1bb889f0a4b186b93cf9e0fd541da7",
    "research/PULSE_CONSUMPTION_PROTOCOL.en.md": "4f4b2a04a0fcb638b2d7929051a0652d1b32e1c27b829d53eed340af44f8e96b",
}
RETRY_DOCS = {
    "research/PULSE_CONSUMPTION_RETRY.md": "28f47ddfdf2536a1a05520a1d056428f17b16ed7dcaade7d7b09549f49cf2787",
    "research/PULSE_CONSUMPTION_RETRY.en.md": "3aaebda6230d566fd17455aca36759050220e3fd4ca425e99195dca53ebab602",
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
        and git_digests(PROTOCOL, DOCS) == git_digests(revision, DOCS) == DOCS
        and git_digests(RETRY, RETRY_DOCS)
        == git_digests(revision, RETRY_DOCS)
        == RETRY_DOCS,
        "wrong Git bytes or frozen inputs",
    )
    changed = {
        "openskydive/transient/consumption_plan.py": (
            "design",
            "warmups",
            "inventory",
            "imported",
            "child_environment",
        ),
        "openskydive/transient/consumption_run.py": (
            "scheduled",
            "stimulate",
            "observe",
            "collect",
            "settings",
            "admission_in_slot",
        ),
    }
    same = {
        k: v
        for k, v in files.items()
        if k not in changed and k != "openskydive/transient/process.py"
    }
    require(
        len(same) == 321 and same == git_digests(PREVIOUS, same),
        "frozen collector changed",
    )
    for path, names in changed.items():

        def parts(commit, path=path, names=names):
            src = subprocess.check_output(
                ["git", "show", f"{commit}:{path}"], cwd=ROOT
            ).decode("utf8")
            segments = [
                ast.get_source_segment(src, f)
                for f in ast.parse(src).body
                if isinstance(f, (ast.FunctionDef, ast.AsyncFunctionDef))
                and f.name in names
            ]
            require(len(segments) == len(names), "incomplete measurement code")
            return segments

        require(parts(PREVIOUS) == parts(revision), "measurement code changed")


def preflight():
    revision = head()
    files = inventory()
    check_revision(revision, files)
    require(
        all(
            digest(ROOT / doc) == expected
            for doc, expected in {**DOCS, **RETRY_DOCS}.items()
        ),
        "changed preregistration",
    )
    require(
        probe()
        and all(
            not probe(f)
            for f in ("pid", "parent", "session", "short", "runtime", "created")
        ),
        "interpreter probe failed",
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
        "retry": RETRY,
        "direct_process_test": True,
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


def evidence_names():
    return {
        "manifest.json",
        "warmup.json",
        "postflight.json",
        *(r["run"] + ".json" for r in warmups() + design()),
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
    parent = os.getpid()
    binary, env = interpreter(child_environment(card, session))
    logs.mkdir(parents=True, exist_ok=False)
    write(
        logs / "launch.json",
        {
            "start": datetime.now(UTC).isoformat(),
            "preflight": pre,
            "args": ARGS,
            "device": card,
            "session": session,
            "supervisor_pid": parent,
            "runtime": runtime_identity(),
        },
    )
    status = pid = created = None
    try:
        with (
            (logs / "console.log").open("xb") as out,
            subprocess.Popen(
                [binary, *ARGS],
                cwd=ROOT,
                env=env,
                stdin=subprocess.PIPE,
                stdout=out,
                stderr=subprocess.STDOUT,
            ) as proc,
        ):
            pid = proc.pid
            created = creation_ticks(proc)
            proc.communicate(handshake(session, parent, pid, created))
            status = proc.returncode
    finally:
        write(
            logs / "exit.json",
            {
                "session": session,
                "supervisor_pid": parent,
                "pid": pid,
                "created": created,
                "status": status,
                "end": datetime.now(UTC).isoformat(),
                "head": subprocess.check_output(
                    ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
                ).strip(),
                "files": {p.name: digest(p) for p in sorted(folder.glob("*.json"))},
            },
        )
    require(type(status) is int and status == 0, "pulse05 failed; retain local logs")
    require(head() == pre["head"], "changed collector")
    launch = private(logs / "launch.json")
    started = private(logs / "started.json")
    child = private(logs / "child.json")
    exited = private(logs / "exit.json")
    verify_direct(launch, started, child, exited)
    require(
        child["session"] == session
        and child["device"] == launch["device"] == card
        and launch["supervisor_pid"] == parent
        and launch["runtime"] == runtime_identity()
        and launch["preflight"] == pre
        and launch["args"] == ARGS
        and type(child["pid"]) is int
        and child["pid"] == pid
        and pid > 0
        and child["created"] == created
        and re.fullmatch("[a-f0-9]{64}", child["postflight"])
        and child["postflight"] == digest(folder / "postflight.json")
        and exited["files"].keys() == evidence_names()
        and child["files"] == exited["files"],
        "missing child completion",
    )
    write(
        logs / "accepted.json",
        {
            "session": session,
            "supervisor_pid": parent,
            "pid": pid,
            "created": created,
            "accepted_utc": datetime.now(UTC).isoformat(),
            "receipts": {
                n: digest(logs / (n + ".json"))
                for n in ("launch", "started", "child", "exit")
            },
        },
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
