"""Standalone bilingual event inspector for a reviewed route01 projection.

Attach Reader vectors by true source and navigation model outputs by action and
command ID. Do not export save contents, verdicts, comparisons or memory events.
"""

import argparse
import gzip
import json
import math
import re
from decimal import Decimal
from hashlib import sha256
from pathlib import Path

from ..demand.timeline import ns
from . import archive, inputs
from .marker import require

SHA = "e9580243ae139e4267e3323dc9090c4a6c3eb644b63b6012f844cb229e5ecf5e"
TEMPLATE = Path(__file__).with_name("viewer.html")
SLOT = "/*ROUTE_DATA*/"


def load(path):
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == SHA, "unreviewed projection")
    plain = gzip.decompress(raw)
    archive.strings(plain)
    top, *rows = map(json.loads, plain.splitlines())
    require(
        {k: top[k] for k in archive.META} == archive.META
        and set(top)
        == set(archive.META) | {"arms", "primary", "consider_separate_design"}
        and len(rows) == 48,
        "different report or missing sessions",
    )
    return top, rows


def vector(xs, n):
    require(
        type(xs) is list
        and len(xs) == n
        and all(type(x) in (int, float, Decimal) and math.isfinite(x) for x in xs),
        "bad vector",
    )
    return xs


def reader_data(analysis, raw, old, bank):
    hashes = []
    for f, c, o in zip(analysis["frames"], raw["captures"], old["frames"], strict=True):
        require(
            c["seq"] == f["seq"] == o["seq"] == len(hashes) + 1
            and ns(c["start"]) == f["start"] == o["start"]
            and ns(c["end"]) == f["T"]["at"] == o["end"]
            and c["rgb"] == o["rgb"]
            and re.fullmatch("[0-9a-f]{64}", c["rgb"])
            and f["observation"] == o["observation"],
            "different frame",
        )
        hashes.append(c["rgb"])
    mapped = set()
    for pred in raw["readings"]:
        i, src = pred["seq"], pred["source"]
        require(
            type(i) is type(src) is int and 1 <= src <= i <= len(hashes),
            "invalid frame ID",
        )
        f = analysis["frames"][i - 1]
        require(
            i not in mapped
            and type(f["entry"]) is type(pred["entry_seq"]) is int
            and 1 <= f["entry"] <= i
            and f["entry"] == pred["entry_seq"]
            and analysis["frames"][f["entry"] - 1]["E"] is not None
            and analysis["frames"][f["entry"] - 1]["E"]["at"] == ns(pred["entry"])
            and f["observation"] is not None
            and f["observation"]["source"] == src
            and (src == i) == ("forward" in f["flags"]),
            "unbound predictor",
        )
        if i == src:
            key = hashes[i - 1]
            scores = vector(pred["scores"], 29)
            cells = vector(pred["cells"], 29)
            require(
                all(type(cell) is int and 0 <= cell < 540 for cell in cells)
                and bank.setdefault(key, {"scores": scores, "cells": cells})
                == {"scores": scores, "cells": cells},
                "position or same-image output mismatch",
            )
        else:
            require(
                src in mapped
                and hashes[src - 1] in bank
                and "forward" in analysis["frames"][src - 1]["flags"],
                "missing true source",
            )
        mapped.add(i)
    require(
        mapped == {f["seq"] for f in analysis["frames"] if f["entry"] is not None},
        "missing model record",
    )
    return hashes


def command(c):
    logits = vector(c["logits"], 13)
    require(
        type(c["proposal"]) is int
        and c["proposal"] == logits.index(max(logits))
        and all(type(c[k]) is int for k in ("seq", "version", "event"))
        and ns(c["start"]) <= ns(c["end"]),
        "command mismatch",
    )
    return {
        **{k: c[k] for k in ("version", "seq", "event", "proposal", "logits")},
        "start": ns(c["start"]),
        "end": ns(c["end"]),
    }


def navigation(analysis, raw):
    commands, checks = [], {}
    for q, src in zip(analysis["queries"], raw["queries"], strict=True):
        first, last = src["first_command"], src["command"]
        sequence = [command(raw["commands"][first])]
        if first != last:
            sequence.append(command(raw["commands"][last]))
        require(
            sequence[0]["seq"] == q["source"] == src["initial_seq"]
            and sequence[0]["version"] == q["initial_version"]
            and sequence[0]["end"] == q["first_proposal"]
            and sequence[-1]["version"] == q["version"]
            and sequence[-1]["end"] <= q["ready"]
            and (len(sequence) == 2) == (q["revision"] is not None)
            and (q["reread"] == "revision") == (len(sequence) == 2)
            and (
                len(sequence) == 1
                or (
                    sequence[1]["seq"] == q["reread_source"]
                    and q["first_proposal"] <= q["revision"] <= sequence[1]["start"]
                )
            )
            and q["start"] == ns(src["start"])
            and q["end"] == ns(src["end"])
            and q["actions"] == list(range(src["first_action"], src["action_end"])),
            "different query",
        )
        commands.append(sequence)
    effects = iter(raw["effects"])
    for a, src in zip(analysis["actions"], raw["actions"], strict=True):
        require(
            a["kind"] == src["kind"] in ("open", "page", "save")
            and a["before"] == src["draft_seq" if a["kind"] == "save" else "seq"]
            and a["issue"] == ns(src["issue"])
            and a["sent"] == ns(src["sent"]),
            "different action",
        )
        for c, observed in zip(a["checks"], src["checks"], strict=True):
            e = next(effects, None)
            require(type(e) is dict, "missing effect record")
            i = c["source"]
            require(
                i == observed["seq"] and c["at"] == ns(observed["at"]),
                "different check",
            )
            if a["kind"] == "save":
                continue
            start, end = ns(e["start"]), ns(e["end"])
            require(
                analysis["calls"][c["call"]]["end"] <= start <= end <= c["at"]
                and e["raw"] == observed["raw"]
                and e["verdict"] == observed["verdict"]
                and str(i) not in checks,
                "different navigation result",
            )
            checks[str(i)] = {
                "effect": [start, end],
                "probabilities": vector(e["raw"], 3),
                "verdict": e["verdict"],
            }
    require(not list(effects), "extra effect record")
    return commands, checks


def payload(path):
    header, rows = load(path)
    bank, sessions = {}, []
    for (key, raw, old), row in zip(inputs.sessions(), rows, strict=True):
        require(all(row[k] == v for k, v in key.items()), "session mismatch")
        rgb = reader_data(row, raw, old, bank)
        commands, nav = navigation(row, raw)
        sessions.append({**row, "rgb": rgb, "commands": commands, "navigation": nav})
    require(
        len(bank) == 328
        and sum(len(s["navigation"]) for s in sessions) == 1384
        and sum(len(c) for s in sessions for c in s["commands"]) == 1104,
        "incomplete replay",
    )
    return {"sha": SHA, "report": header, "readers": bank, "sessions": sessions}


def number(x):
    if isinstance(x, Decimal):
        return float(x)  # Historical vectors only. Host clocks remain integer ns.
    raise TypeError(type(x))


def document(db):
    text = TEMPLATE.read_text("utf8")
    require(text.count(SLOT) == 1, "expected a single data block")
    raw = json.dumps(
        db, default=number, ensure_ascii=True, allow_nan=False, separators=(",", ":")
    )
    return text.replace(SLOT, raw.replace("<", r"\u003c")).encode("utf8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=archive.OUTPUT)
    option = parser.add_mutually_exclusive_group(required=True)
    option.add_argument("--output", type=Path, help="new local HTML")
    option.add_argument("--verify", type=Path, help="read-only byte check")
    args = parser.parse_args()
    path = args.output or args.verify
    require(
        path.suffix.lower() == ".html" and (not args.output or not path.exists()),
        "expected a unique HTML destination",
    )
    data = document(payload(args.source))
    if args.output:
        with path.open("xb") as dest:
            dest.write(data)
    require(path.read_bytes() == data, "different replay")
    print("HTML", len(data), sha256(data).hexdigest())


if __name__ == "__main__":
    main()
