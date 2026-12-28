"""Private session child; refuses an absent, expired or consumed supervisor ticket."""

import ctypes as ct
import os
import sys
from ctypes import wintypes as wt
from datetime import datetime

from ..transient.process import runtime_identity
from . import require
from .plan import plan, sessions
from .store import fingerprint, read
from .supervise import EDGE, ENV, FOLDER, STAGE, booking_window, clock, contained


def inside_job():
    api = ct.WinDLL("kernel32", use_last_error=True)
    api.GetCurrentProcess.restype = wt.HANDLE
    check = api.IsProcessInJob
    check.argtypes = [wt.HANDLE, wt.HANDLE, ct.POINTER(wt.BOOL)]
    check.restype = wt.BOOL
    member = wt.BOOL()
    return bool(check(api.GetCurrentProcess(), None, ct.byref(member)) and member.value)


def identity(name, pin, manifest, ticket, parent, runtime, at, prior):
    names = [p + a for p, _, _, a, _ in sessions(plan())]
    index = ticket["index"]
    booking = manifest["booking"]
    start, stop = booking_window(booking, ticket["booking"], STAGE, manifest["sources"])
    require(
        ticket["stage"] == STAGE
        and fingerprint(ticket) == pin
        and names == manifest["names"]
        and type(index) is int
        and 0 <= index < len(names)
        and ticket["name"] == name == names[index]
        and ticket["edge"] == manifest["sources"]["edge"] == EDGE
        and type(ticket["parent"]) is int
        and ticket["parent"] == parent > 0
        and ticket["manifest"] == fingerprint(manifest)
        and ticket["prior"] == prior
        and ticket["revision"] == manifest["sources"]["revision"]
        and ticket["runtime"] == manifest["sources"]["runtime"] == runtime
        and ticket["scope"] == "owned_relay_headless_cpu_only"
        and start
        <= datetime.fromisoformat(manifest["start"])
        <= at
        < datetime.fromisoformat(ticket["stop"])
        < stop,
        "wrong assignment, parent, runtime, prior receipt or booking",
    )


def main():
    name, pin = sys.argv[1:]
    contained(FOLDER)
    manifest = read(FOLDER / "manifest.json")
    names = [p + a for p, _, _, a, _ in sessions(plan())]
    require(name in names and manifest["names"] == names, "session not assigned")
    folder = FOLDER / name
    contained(folder)
    ticket = read(folder / "ticket.json")
    index = names.index(name)
    prior = fingerprint(manifest)
    if index:
        previous = FOLDER / names[index - 1]
        contained(previous)
        record = read(previous / "receipt.json")
        require(
            record["closed"] is True
            and record["status"] == 0
            and not record["forced_exit"]
            and record["final"]["active"] == 0
            and "failure" not in record,
            "previous session is not closed",
        )
        prior = fingerprint(record)
    identity(
        name, pin, manifest, ticket, os.getppid(), runtime_identity(), clock(), prior
    )
    require(
        {p.name for p in FOLDER.iterdir() if p.is_dir()} == set(names[: index + 1])
        and {p.name for p in folder.iterdir()} == {"ticket.json", "console.log"}
        and not (FOLDER / "exit.json").exists()
        and all(os.getenv(k) == v for k, v in ENV.items())
        and inside_job(),
        "wrong parent, reused session or missing supervision",
    )
    from .collect import collect

    collect(folder, ticket)


if __name__ == "__main__":
    main()
