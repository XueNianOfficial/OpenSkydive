"""Private one-shot series. There is no command-line entry for launching a series."""

import os
import re
import shutil
import subprocess
import sys
import traceback
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from pathlib import Path
from time import perf_counter_ns

from ..transient.process import runtime_identity
from . import ADDENDUM, DESIGN, FORMAT, require
from .job import run
from .plan import PINS, ROOT, plan, population, sessions
from .store import digest, fingerprint, read, write

FOLDER = ROOT / "artifacts" / "paired" / "trace-raw-force01"
EDGE = "159.0.4402.78"
STAGE = "force01.collect.v1"
SECONDS = 45
RESERVE = 180 + 24 * SECONDS + 60
ENV = {
    "CUDA_VISIBLE_DEVICES": "",
    "HF_HUB_OFFLINE": "1",
    "PYTHONDONTWRITEBYTECODE": "1",
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "BLIS_NUM_THREADS": "1",
}


def clock():
    return datetime.now(UTC)


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, timeout=30)


def source_lock():
    """Require the exact working bytes, full source checkout and clean isolated branch."""
    require(
        Path.cwd().resolve() == ROOT
        and sys.platform == "win32"
        and sys.version_info[:2] == (3, 12)
        and sys.flags.dont_write_bytecode
        and git("branch", "--show-current").strip() == b"research/relay-check-forward"
        and not git("status", "--porcelain", "--untracked-files=all").strip(),
        "wrong tree or runtime",
    )
    revision = git("rev-parse", "HEAD").strip().decode("ascii")
    sources = (
        git(
            "ls-files",
            "-z",
            "--",
            "openskydive/*.py",
            "openskydive/*.html",
            "openskydive/check_forward/*.js",
            "tests/test_check_forward*.py",
            "research/CHECK_FORWARD*",
            "pyproject.toml",
        )
        .decode()
        .rstrip("\0")
        .split("\0")
    )
    require(
        all(
            any(name.startswith(prefix) for name in sources)
            for prefix in (
                "tests/test_check_forward",
                "openskydive/check_forward/",
                "research/CHECK_FORWARD_",
            )
        ),
        "incomplete source lock",
    )
    objects = git("ls-tree", "-r", "-z", "HEAD").split(b"\0")
    entries = {
        parts[1].decode(): parts[0].split()[-1]
        for obj in objects
        if obj
        for parts in [obj.split(b"\t", 1)]
    }
    from hashlib import sha1

    expected = {
        name
        for name in entries
        if name == "pyproject.toml"
        or name.startswith("research/CHECK_FORWARD")
        or name.startswith("tests/test_check_forward")
        and name.endswith(".py")
        or name.startswith("openskydive/")
        and name.endswith((".py", ".html"))
        or name.startswith("openskydive/check_forward/")
        and name.endswith(".js")
    }
    checked = {
        p.relative_to(ROOT).as_posix()
        for directory, mask in (
            ("openskydive", "**/*.py"),
            ("openskydive", "**/*.html"),
            ("openskydive/check_forward", "**/*.js"),
            ("tests", "test_check_forward*.py"),
            ("research", "CHECK_FORWARD*"),
        )
        for p in (ROOT / directory).glob(mask)
        if p.is_file()
    }
    require(
        set(sources) == expected == checked | {"pyproject.toml"},
        "incomplete package or unexpected source",
    )
    files = {}
    for name in sources:
        contained(ROOT / name)
        raw = (ROOT / name).read_bytes()
        files[name] = digest(ROOT / name)
        require(
            sha1(f"blob {len(raw)}\0".encode() + raw, usedforsecurity=False)
            .hexdigest()
            .encode()
            == entries[name],
            "checkout bytes differ from recorded Git blob",
        )
    changes = (
        git("diff", "--name-only", "-z", ADDENDUM, "HEAD")
        .decode()
        .strip("\0")
        .split("\0")
    )
    require(
        all(
            path.startswith(
                (
                    "openskydive/check_forward/",
                    "tests/test_check_forward",
                    "research/CHECK_FORWARD_",
                )
            )
            for path in changes
        ),
        "baseline code changed",
    )
    return {
        "revision": revision,
        "tree": git("rev-parse", "HEAD^{tree}").strip().decode(),
        "source_files": files,
        "pins": PINS,
        "edge": EDGE,
        "runtime": runtime_identity(),
        "design": DESIGN,
        "addendum": ADDENDUM,
        "format": FORMAT,
    }


def booking_window(record, pin, stage, sources):
    require(
        stage == STAGE
        and fingerprint(record) == pin
        and record["stage"] == stage
        and record["sources"] == fingerprint(sources)
        and record["root"] == str(ROOT)
        and record["revision"] == sources["revision"]
        and record["spec"] == fingerprint(plan())
        and record["scope"] == "owned_relay_headless_cpu_only"
        and record["idle_monitor"] is True
        and record["single_use"] is True
        and len(
            {
                record[k]
                for k in ("synthetic_receipt", "preflight_receipt", "discussion")
            }
        )
        == 3
        and all(
            type(record[k]) is str and re.fullmatch("[0-9a-f]{64}", record[k])
            for k in ("synthetic_receipt", "preflight_receipt", "discussion")
        ),
        "missing separate formal authorization or frozen receipts",
    )
    ids = [record[k] for k in ("proposal", "approval", "confirmation")]
    require(
        all(type(v) is int for v in ids) and 8117706011 < ids[0] < ids[1] < ids[2],
        "design review cannot release a session",
    )
    start, stop = (datetime.fromisoformat(record[k]) for k in ("open", "stop"))
    require(
        start.utcoffset() == stop.utcoffset() == timedelta(0)
        and stop - start >= timedelta(seconds=RESERVE),
        "invalid formal slot",
    )
    return start, stop


def authorized(record, pin, stage, sources):
    start, stop = booking_window(record, pin, stage, sources)
    require(
        start <= clock() and clock() + timedelta(seconds=RESERVE) <= stop,
        "outside formal slot or insufficient budget",
    )
    return stop


def args(name, ticket):
    return [
        "-B",
        "-X",
        "utf8",
        "-m",
        "openskydive.check_forward.child",
        name,
        fingerprint(ticket),
    ]


def contained(path):
    require(
        path.is_absolute()
        and path.resolve() == path
        and not path.is_symlink()
        and not (sys.platform == "win32" and path.is_junction()),
        "output leaves private root",
    )


def attempt_files(folder, names):
    """Bind every attempted directory, including a child that died before sealing."""
    result = {}
    for name in names:
        root = folder / name
        contained(root)
        if root.is_dir():
            result[name] = {p.name: digest(p) for p in root.iterdir() if p.is_file()}
    return result


def session(index, name, ticket, stop):
    folder = FOLDER / name
    contained(folder)
    folder.mkdir()
    write(folder / "ticket.json", ticket)
    receipt = {
        "index": index,
        "name": name,
        "ticket": fingerprint(ticket),
        "start": clock().isoformat(),
        "stop": stop.isoformat(),
    }
    try:
        run(folder, args(name, ticket), {**os.environ, **ENV}, ticket, stop, receipt)
        seal = read(folder / "sealed.json")
        require(
            seal["ticket"] == receipt["ticket"]
            and seal["complete"] is True
            and seal["cuda_initialized"] is False
            and set(seal["files"]) == {"clock.json", "events.json", "evidence.json"}
            and all(digest(folder / k) == v for k, v in seal["files"].items())
            and (folder / "console.log").stat().st_size == 0
            and clock() < stop,
            "incomplete child evidence",
        )
        receipt["sealed"] = digest(folder / "sealed.json")
    except BaseException:
        receipt["failure"] = traceback.format_exc()
        raise
    finally:
        receipt.update(end=clock().isoformat(), checked=perf_counter_ns())
        receipt["files"] = {p.name: digest(p) for p in folder.iterdir() if p.is_file()}
        write(folder / "receipt.json", receipt)
    return fingerprint(receipt)


def collect_series(booking, pinned_booking):
    """The separate, approved host harness must bind and re-check the discussion first."""
    from ..visit_study.admission import COLD, Monitor, tail

    require(
        all(os.getenv(k) == v for k, v in ENV.items()), "unexpected supervisor settings"
    )
    spec = plan()
    sources = source_lock()
    stop = authorized(booking, pinned_booking, STAGE, sources)
    contained(FOLDER)
    require(
        not (FOLDER.parent / "force01").exists()
        and not FOLDER.with_name("trace-raw-force01-audit").exists(),
        "occupied run or earlier audit",
    )
    require(
        shutil.disk_usage(ROOT).free >= 48 * 1024**3, "insufficient evidence storage"
    )
    FOLDER.mkdir(parents=True, exist_ok=False)
    names = [pair + arm for pair, _, _, arm, _ in sessions(spec)]
    manifest = {
        "booking": booking,
        "sources": sources,
        "names": names,
        "planned": [asdict(r) for r in population(spec)],
        "start": clock().isoformat(),
    }
    write(FOLDER / "manifest.json", manifest)
    chain = [fingerprint(manifest)]
    exit_record = {
        "chain": chain,
        "intents": [],
        "complete": False,
        "supervisor": os.getpid(),
    }
    try:
        with (
            (FOLDER / "board.jsonl").open("xb") as board,
            (FOLDER / "checks.jsonl").open("xb") as ledger,
            Monitor(board, ledger) as monitor,
        ):
            exit_record["monitor_origin"] = monitor.origin
            monitor.admit()
            for index, name in enumerate(names):
                require(
                    clock() + timedelta(seconds=SECONDS + 10) < stop
                    and git("rev-parse", "HEAD").strip().decode()
                    == sources["revision"],
                    "late admission or changed branch",
                )
                monitor.check("launch", index)
                count = monitor.checks[-1]["cursor"]
                first = tail(monitor.samples, count)
                require(
                    first is not None
                    and monitor.samples[count - 1][0] - monitor.samples[first][0]
                    >= COLD,
                    "lost continuous cold admission",
                )
                cutoff = clock() + timedelta(seconds=SECONDS)
                ticket = {
                    "stage": STAGE,
                    "index": index,
                    "name": name,
                    "parent": os.getpid(),
                    "manifest": chain[0],
                    "prior": chain[-1],
                    "edge": EDGE,
                    "revision": sources["revision"],
                    "stop": cutoff.isoformat(),
                    "runtime": sources["runtime"],
                    "scope": booking["scope"],
                    "booking": pinned_booking,
                }
                # Bound the attempted prefix independently of directory survival.
                # A failure even before mkdir leaves this position uncertain.
                exit_record["intents"].append(name)
                chain.append(session(index, name, ticket, cutoff))
                monitor.check("exit", index)
            monitor.finish()
        require(
            source_lock() == sources and clock() < stop,
            "unexpected final tree or cutoff",
        )
        exit_record["complete"] = True
    except BaseException:
        exit_record["failure"] = traceback.format_exc()
        raise
    finally:
        try:
            exit_record.update(
                files={p.name: digest(p) for p in FOLDER.iterdir() if p.is_file()},
                attempts=attempt_files(FOLDER, names),
            )
            require(clock() < stop, "series seal past cutoff")
        except BaseException:
            exit_record["complete"] = False
            exit_record.setdefault("failure", traceback.format_exc())
            exit_record["seal_failure"] = traceback.format_exc()
            raise
        finally:
            exit_record["end"] = clock().isoformat()
            write(FOLDER / "exit.json", exit_record)
