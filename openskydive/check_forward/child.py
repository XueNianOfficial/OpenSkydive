"""Private session child; refuses an absent, expired or consumed supervisor ticket."""

import ctypes as ct
import os
import sys
from ctypes import wintypes as wt
from datetime import datetime

from ..transient.process import runtime_identity
from . import require
from .store import fingerprint, read
from .supervise import ENV, FOLDER, STAGE, clock, contained


def inside_job():
    api = ct.WinDLL("kernel32", use_last_error=True)
    api.GetCurrentProcess.restype = wt.HANDLE
    check = api.IsProcessInJob
    check.argtypes = [wt.HANDLE, wt.HANDLE, ct.POINTER(wt.BOOL)]
    check.restype = wt.BOOL
    member = wt.BOOL()
    return bool(check(api.GetCurrentProcess(), None, ct.byref(member)) and member.value)


def main():
    name, pin = sys.argv[1:]
    manifest = read(FOLDER / "manifest.json")
    require(name in manifest["names"], "session not assigned")
    folder = FOLDER / name
    contained(folder)
    ticket = read(folder / "ticket.json")
    require(
        ticket["stage"] == STAGE
        and fingerprint(ticket) == pin
        and ticket["name"] == name == manifest["names"][ticket["index"]]
        and ticket["parent"] == os.getppid()
        and ticket["manifest"] == fingerprint(manifest)
        and ticket["booking"] == fingerprint(manifest["booking"])
        and ticket["revision"] == manifest["sources"]["revision"]
        and ticket["runtime"] == manifest["sources"]["runtime"] == runtime_identity()
        and ticket["scope"] == "owned_relay_headless_cpu_only"
        and clock()
        < datetime.fromisoformat(ticket["stop"])
        < datetime.fromisoformat(manifest["booking"]["stop"])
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
