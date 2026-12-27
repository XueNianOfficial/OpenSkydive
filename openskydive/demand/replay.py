"""Render a standalone timeline inspector using the two published archives only.

No images, browser automation, model loading, or connection to the actor. Existing
outputs are read-only. The replay includes original classifier outputs for context.
"""

import argparse
import gzip
import json
from decimal import Decimal
from hashlib import sha256
from pathlib import Path

from . import archive
from .summary import VARIANTS
from .timeline import ns, require

SHA = "c4e84e32489c4279901f507d13cfbcbd2f1276eb1d96c318d7b173080e0f445a"
TEMPLATE = Path(__file__).with_name("viewer.html")
MARKER = "/*DEMAND_DATA*/"


def load(path):
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == SHA, "unknown capture demand archive")
    header, *sessions = (json.loads(line) for line in gzip.decompress(raw).splitlines())
    require(
        header["format"] == archive.FORMAT
        and header["primary"] == "V12"
        and header["original"] == archive.ORIGINAL
        and header["source_sha256"] == archive.ARCHIVE
        and header["protocol"] == archive.PROTOCOL
        and header["docs"] == archive.DOCS
        and header["clock"] == "original_session_ns"
        and len(sessions) == 48,
        "unexpected analysis",
    )
    return header, sessions


def command(cmd):
    require(
        len(cmd["logits"]) == 13
        and type(cmd["proposal"]) is int
        and cmd["proposal"] == cmd["logits"].index(max(cmd["logits"])),
        "wrong Delta vector or proposal",
    )
    return {
        "frame": cmd["seq"],
        "version": cmd["version"],
        "event": cmd["event"],
        "proposal": cmd["proposal"],
        "logits": cmd["logits"],
        "start": ns(cmd["start"]),
        "end": ns(cmd["end"]),
    }


def verifier_calls(row, calls):
    """Align by recorded check order, including saves, before selecting navigations."""
    checks = (c for a in row["actions"] for c in a["checks"])
    reads = {c["seq"]: c for c in calls}
    result = {}
    for c, effect in zip(checks, row["effects"], strict=True):
        i = c["seq"]
        start, end = ns(effect["start"]), ns(effect["end"])
        require(
            i in reads
            and i not in result
            and reads[i]["end"] <= start <= end <= ns(c["at"])
            and len(c["raw"]) == 3
            and effect["raw"] == c["raw"],
            "unbound Effect call",
        )
        result[i] = (effect["verdict"], [start, end])
    return result


def action(a, checks):
    require(
        a["kind"] in ("page", "open")
        and type(a["input"]) is list
        and len(a["input"]) == 2
        and all(type(x) is int for x in a["input"])
        and a["checks"]
        and all(checks[c["seq"]][0] == c["verdict"] for c in a["checks"]),
        "unrecognized navigation action",
    )
    return {
        "from": a["seq"],
        "point": a["input"],
        "kind": a["kind"],
        "goal": a["goal"],
        "version": a["version"],
        "issue": ns(a["issue"]),
        "sent": ns(a["sent"]),
        "checks": [
            {
                "seq": c["seq"],
                "effect": checks[c["seq"]][1],
                "at": ns(c["at"]),
                "verdict": c["verdict"],
                "probabilities": c["raw"],
            }
            for c in a["checks"]
        ],
    }


def join(session, raw, readers):
    result = []
    checks = verifier_calls(raw, session["calls"])
    for f, original in zip(session["frames"], raw["captures"], strict=True):
        require(
            f["seq"] == original["seq"]
            and f["rgb"] == original["rgb"]
            and f["start"] == ns(original["start"])
            and f["end"] == ns(original["end"]),
            "frame identity mismatch",
        )
    for o in raw["readings"]:
        if o["reason"] == "cache":
            continue
        frame = session["frames"][o["seq"] - 1]
        vector = {"scores": o["scores"], "cells": o["cells"]}
        require(
            "forward" in frame["flags"]
            and len(o["scores"]) == len(o["cells"]) == 29
            and readers.setdefault(frame["rgb"], vector) == vector,
            "different Reader values for the same image",
        )
    for q, original in zip(session["queries"], raw["queries"], strict=True):
        first = raw["commands"][original["first_command"]]
        commands = [command(first)]
        if original["command"] != original["first_command"]:
            commands.append(command(raw["commands"][original["command"]]))
        selected = raw["actions"][original["first_action"] : original["action_end"]]
        steps = [action(a, checks) for a in selected]
        require(
            q["delivered"] == first["seq"]
            and q["clock_ns"]["query"] == ns(original["start"])
            and q["clock_ns"]["proposal"] == commands[0]["end"]
            and q["route"] == [a["kind"] for a in steps]
            and q["clock_ns"]["first_issue"] == (steps[0]["issue"] if steps else None),
            "unbound proposal or action record",
        )
        result.append({**q, "commands": commands, "steps": steps})
    return {**session, "queries": result}


def payload(path):
    header, rows = load(path)
    models = {}
    sessions = []
    index = {}
    for (meta, data), s in zip(archive.read(), rows, strict=True):
        require(all(s[k] == v for k, v in meta.items()), "mixed original sessions")
        item = join(s, data, models)
        for j, q in enumerate(s["queries"]):
            key = s["wave"], s["layout"], s["run"], q["job"], q["position"]
            match = index.setdefault(key, {})
            require(s["arm"] not in match, "duplicate query partner")
            match[s["arm"]] = [len(sessions), j]
        sessions.append(item)
    require(
        len(index) == 528
        and all(set(match) == {"H", "P4"} for match in index.values())
        and len(models) == 328,
        "incomplete paired replay",
    )
    return {
        "sha": SHA,
        "labels": list(VARIANTS),
        "result": header,
        "sessions": sessions,
        "pairs": [value for _, value in sorted(index.items())],
        "readers": models,
    }


def number(x):
    if isinstance(x, Decimal):
        return float(x)  # Only stored model vectors; every clock is an integer.
    raise TypeError(type(x))


def document(db):
    text = TEMPLATE.read_text(encoding="utf8")
    require(text.count(MARKER) == 1, "replay marker")
    data = json.dumps(
        db, default=number, ensure_ascii=True, allow_nan=False, separators=(",", ":")
    )
    return text.replace(MARKER, data.replace("<", r"\u003c")).encode("utf8")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, default=archive.OUTPUT)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path, help="exclusive new local HTML file")
    mode.add_argument("--verify", type=Path, help="read-only byte comparison")
    args = cli.parse_args()
    target = args.output or args.verify
    require(target.suffix.lower() == ".html", "expect an HTML file")
    require(not args.output or not target.exists(), "output exists")
    archive.source_check()
    data = document(payload(args.source))
    if args.output:
        with target.open("xb") as out:
            out.write(data)
    require(target.read_bytes() == data, "replay file differs")
    print("HTML", sha256(data).hexdigest(), "bytes", len(data))


if __name__ == "__main__":
    main()
