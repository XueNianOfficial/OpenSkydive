"""One private direct-process receipt for the preregistered pulse06 batch."""

import argparse
import os
import subprocess
from datetime import UTC, datetime, timedelta

import torch

from ..duplex.device_overlap_audit import typed_equal
from ..online.supervise import head
from ..overlap.disclosure import REVIEWED_SOURCES, fingerprint
from ..overlap.proof import physical_zero, private
from ..paired import ROOT
from ..paired.evidence import digest, identify, require, run_path, write
from ..paired.run import sources as paired_sources
from ..transient.consumption_archive import MODELS
from ..transient.consumption_plan import child_environment, inventory
from ..transient.process import (
    creation_ticks,
    handshake,
    interpreter,
    probe,
    runtime_identity,
    verify_direct,
)
from . import plan


def check_slot(current, *, launching=False):
    start, end = map(datetime.fromisoformat, plan.SLOT)
    # Reserve time for cold admission and the full run before launching. The
    # worker also checks before loading and before every individual request.
    allowance = timedelta(minutes=10) if launching else timedelta(seconds=30)
    require(start <= current < end - allowance, "outside coordinated slot")


def declaration(revision, sources):
    return {
        "head": revision,
        "protocol": plan.PROTOCOL,
        "base": plan.BASE,
        "direct_process_test": True,
        "sources": fingerprint(sources),
        "source_count": len(sources),
        "paired_sources": REVIEWED_SOURCES,
        "models": MODELS,
        "order": plan.ORDER,
        "trials": len(plan.design()),
        "warmups": len(plan.warmups()),
        "slot": list(plan.SLOT),
    }


def preflight():
    revision = head()
    sources = inventory()
    plan.check_revision(revision, sources)
    require(
        all(digest(ROOT / k) == v for k, v in plan.DOCS.items())
        and fingerprint(paired_sources()) == REVIEWED_SOURCES
        and len(plan.evidence_names()) == 103,
        "changed preregistration or evidence layout",
    )
    require(
        probe()
        and all(
            not probe(f)
            for f in ("pid", "parent", "session", "short", "runtime", "created")
        )
        and fingerprint(identify()) == MODELS
        and head() == revision
        and not torch.cuda.is_initialized(),
        "preflight, weights or runtime changed",
    )
    return declaration(revision, sources)


def accept(logs, folder, launch, pid, created):
    a, s, c, b = (
        private(logs / (f + ".json")) for f in ("launch", "started", "child", "exit")
    )
    verify_direct(a, s, c, b)
    expected = plan.evidence_names()
    require(
        typed_equal(a, launch)
        and c["pid"] == pid
        and c["created"] == created
        and a["device"] == c["device"]
        and a["supervisor_pid"] == os.getpid()
        and a["runtime"] == runtime_identity()
        and b["head"] == a["preflight"]["head"] == head()
        and fingerprint(inventory()) == a["preflight"]["sources"]
        and c["postflight"] == digest(folder / "postflight.json")
        and c["files"] == b["files"]
        and b["files"].keys() == expected
        and {p.name for p in folder.glob("*.json")} == expected
        and b["files"] == {k: digest(folder / k) for k in expected}
        and datetime.fromisoformat(plan.SLOT[0])
        <= datetime.fromisoformat(a["start"])
        <= datetime.fromisoformat(s["verified_utc"])
        < datetime.fromisoformat(b["end"]),
        "missing worker identity, inputs, completion or slot",
    )
    time = datetime.now(UTC)
    require(
        datetime.fromisoformat(b["end"]) <= time < datetime.fromisoformat(plan.SLOT[1]),
        "exit outside coordinated slot",
    )
    write(
        logs / "accepted.json",
        {
            **{k: b[k] for k in ("session", "supervisor_pid", "pid", "created")},
            "accepted_utc": time.isoformat(),
            "receipts": {
                k: digest(logs / (k + ".json"))
                for k in ("launch", "started", "child", "exit")
            },
        },
    )


def supervise(pre):
    folder, logs = (run_path(prefix + plan.NAME) for prefix in ("", "trace-raw-"))
    require(
        not folder.exists()
        and not logs.exists()
        and typed_equal(pre, declaration(head(), inventory())),
        "occupied study or unexpected preflight",
    )
    device = physical_zero()
    session = os.urandom(16).hex()
    binary, env = interpreter(child_environment(device, session))
    start = datetime.now(UTC)
    check_slot(start, launching=True)
    launch = {
        "start": start.isoformat(),
        "preflight": pre,
        "args": plan.ARGS,
        "device": device,
        "session": session,
        "supervisor_pid": os.getpid(),
        "runtime": runtime_identity(),
    }
    logs.mkdir(parents=True, exist_ok=False)
    write(logs / "launch.json", launch)
    pid = created = status = None
    try:
        with (
            (logs / "console.log").open("xb") as out,
            subprocess.Popen(
                [binary, *plan.ARGS],
                cwd=ROOT,
                env=env,
                stdin=subprocess.PIPE,
                stdout=out,
                stderr=subprocess.STDOUT,
            ) as proc,
        ):
            pid = proc.pid
            created = creation_ticks(proc)
            proc.communicate(handshake(session, os.getpid(), pid, created))
            status = proc.returncode
    finally:
        write(
            logs / "exit.json",
            {
                "session": session,
                "supervisor_pid": os.getpid(),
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
    require(type(status) is int and status == 0, "pulse06 failed; retain logs")
    accept(logs, folder, launch, pid, created)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", action="store_true")
    options = parser.parse_args()
    pre = preflight()
    print(pre, flush=True)
    if options.collect:
        supervise(pre)
        print(plan.NAME, "complete")
