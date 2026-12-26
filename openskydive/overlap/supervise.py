"""Record the Python workload's exit independently of the profiler front end.

Keep this parent free of third-party imports, model loads and CUDA contexts.
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from . import MODES

SESSION = "OPENSKYDIVE_OVERLAP_RUN"


def supervise(name, mode, traced, *, root):
    if (
        not name.isascii()
        or not name.startswith("window")
        or not name[6:].isdigit()
        or not 2 <= len(name[6:]) <= 6
        or mode not in MODES
    ):
        raise ValueError("expected a new windowNN identifier and known mode")
    logs = root / "artifacts" / "paired" / ("trace-raw-" + name)
    if not (logs / "launcher.json").is_file() or (logs / "child-exit.json").exists():
        raise ValueError("expected fresh launcher directory")
    argv = [
        sys.executable,
        "-X",
        "utf8",
        "-B",
        "-m",
        "openskydive.overlap.run",
        name,
        mode,
    ]
    if traced:
        argv.append("--traced-process")
    token = os.urandom(16).hex()
    proc = subprocess.run(
        argv, check=False, cwd=root, env={**os.environ, SESSION: token}
    )
    # A Windows venv can interpose a redirector, so bind the actual workload
    # by its private session token and own PID, not the redirector PID.
    with (logs / "child-exit.json").open("x", encoding="utf8") as out:
        json.dump({"session": token, "status": proc.returncode}, out)
    return proc.returncode


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("id")
    parser.add_argument("mode", choices=MODES)
    parser.add_argument("--traced-process", action="store_true")
    args = parser.parse_args()
    raise SystemExit(
        supervise(
            args.id,
            args.mode,
            args.traced_process,
            root=Path(__file__).resolve().parents[2],
        )
    )
