"""Keep a private process receipt even when CPU sampling fails before the manifest."""

import argparse
import os
import subprocess
import sys
from datetime import UTC, datetime

from ..paired import ROOT
from ..paired.evidence import digest, require, run_path, write


def arguments(name, offset, explicit, probe, *, reader_schedule=None):
    run_path(name)
    require(
        name[0].isalnum()
        and type(offset) is int
        and 0 <= offset <= 100
        and type(explicit) is type(probe) is bool
        and (
            reader_schedule is None
            or (reader_schedule in ("A", "H", "L") and explicit and not probe)
        ),
        "invalid experiment arguments",
    )
    return [
        "-X",
        "utf8",
        "-B",
        "-m",
        "openskydive.online.run",
        name,
        "--pairs",
        "1",
        "--offset",
        str(offset),
        "--cpu-placement",
        *(["--verify-publication"] if explicit else []),
        *(["--close-in-reader"] if probe else []),
        *(
            ["--reader-schedule", reader_schedule]
            if reader_schedule is not None
            else []
        ),
    ]


def head():
    require(
        not subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=all"], cwd=ROOT
        ).strip(),
        "freeze a clean worktree first",
    )
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()


def supervise(name, offset, *, explicit=False, probe=False, reader_schedule=None):
    args = arguments(name, offset, explicit, probe, reader_schedule=reader_schedule)
    revision = head()
    folder = run_path(name)
    require(not folder.exists(), "occupied run ID")
    private = run_path("trace-raw-" + name)
    private.mkdir(parents=True, exist_ok=False)
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": "",
        "HF_HUB_OFFLINE": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    write(
        private / "launch.json",
        {
            "head": revision,
            "start": datetime.now(UTC).isoformat(),
            "args": args,
            "threads": 1,
            "cuda_mask_empty": True,
        },
    )
    status = None
    try:
        with (private / "console.log").open("xb") as output:
            child = subprocess.run(
                [sys.executable, *args],
                cwd=ROOT,
                env=env,
                stdout=output,
                stderr=subprocess.STDOUT,
                check=False,
            )
            status = child.returncode
    finally:
        write(
            private / "exit.json",
            {
                "status": status,
                "end": datetime.now(UTC).isoformat(),
                "head": revision,
                "files": {p.name: digest(p) for p in sorted(folder.glob("*.json"))},
            },
        )
    if status == 0:
        require(head() == revision, "collector revision changed")
        require((folder / "postflight.json").is_file(), "missing postflight")
    return status


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("id")
    parser.add_argument("--offset", type=int, required=True)
    parser.add_argument("--verify-publication", action="store_true")
    parser.add_argument("--close-in-reader", action="store_true")
    parser.add_argument("--reader-schedule", choices=("A", "H", "L"))
    opt = parser.parse_args()
    sys.exit(
        supervise(
            opt.id,
            opt.offset,
            explicit=opt.verify_publication,
            probe=opt.close_in_reader,
            reader_schedule=opt.reader_schedule,
        )
    )
