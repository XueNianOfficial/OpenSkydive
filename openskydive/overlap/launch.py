"""Launch one fresh process. Keep CLI output, profiler files and identity private."""

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

from ..paired import ROOT
from ..paired.evidence import new_run, require, run_path, write
from . import MODES, NSYS_OPTIONS, order
from .disclosure import VERSION
from .proof import HISTORY, physical_zero


def command(name, mode, nsys=None):
    run_path(name)
    order(mode, nsys is not None)
    app = [
        sys.executable,
        "-X",
        "utf8",
        "-B",
        "-m",
        "openskydive.overlap.supervise",
        name,
        mode,
    ]
    if nsys is None:
        return app
    return [
        str(nsys),
        "profile",
        *NSYS_OPTIONS,
        "--output=" + str(run_path("trace-raw-" + name) / "report"),
        *app,
        "--traced-process",
    ]


def launch(name, mode, nsys=None):
    argv = command(name, mode, nsys)
    require(
        re.fullmatch(r"window[0-9]{2,6}", name)
        and name not in HISTORY
        and name != "window02",
        "use a new windowNN ID",
    )
    if run_path(name).exists():
        raise FileExistsError("run ID already used")
    logs = new_run("trace-raw-" + name)
    card = physical_zero()
    env = {
        **os.environ,
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "CUDA_VISIBLE_DEVICES": card,
        "HF_HUB_OFFLINE": "1",
    }
    version = None
    if nsys is not None:
        version = subprocess.check_output(
            [str(nsys), "--version"], text=True, timeout=15
        ).strip()
        require(version == VERSION, "unreviewed profiler version")
    write(
        logs / "launcher.json",
        {
            "argv": argv,
            "version": version,
            "device": card,
            "mode": mode,
            "traced": nsys is not None,
        },
    )
    with (logs / "console.log").open("xb") as log:
        proc = subprocess.Popen(
            argv, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
        )
        with proc:
            for line in proc.stdout:
                log.write(line)
                log.flush()
                print(line.decode("utf8", errors="replace").rstrip(), flush=True)
    write(logs / "exit.json", {"status": proc.returncode})
    if proc.returncode or not (run_path(name) / "measure.json").exists():
        raise RuntimeError(f"{name}: incomplete run; preserve local logs")
    from .archive import seal

    seal(name)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("id")
    p.add_argument("mode", choices=MODES)
    p.add_argument(
        "--nsys", type=Path, help="Nsight Systems CLI. Omit for a matched control."
    )
    args = p.parse_args()
    launch(args.id, args.mode, args.nsys)
