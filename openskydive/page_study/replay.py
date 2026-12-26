"""Offline paired page viewer with all frame clocks, model evidence and owned RGB."""

import argparse
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from ..atlas import NAMES
from ..online.publication_study import fingerprint
from ..online.score import lookup
from ..paired.evidence import digest, require, run_path
from ..recall import COMMANDS
from ..stripe_study.run import frame
from . import archive, diagnostics, metrics, plan

DEST = run_path("reader-page-replay")
ZIP = "rpage01-24.zip"
MARKER = "/*EVIDENCE*/"


def session(row, index, outputs):
    """Keep original session fields, indexing only the repeated 29-class vectors."""
    readings = []
    keys = iter(index)
    for observation in row["readings"]:
        o = observation.copy()
        if o["reason"] != "cache":
            grid = next(keys)
            values = [o.pop("scores"), o.pop("cells")]
            require(outputs.setdefault(grid, values) == values, "ambiguous output")
            o["grid"] = grid
        readings.append(o)
    require(next(keys, None) is None, "extra grid")
    return {**row, "readings": readings, "dictionary": lookup(row)}


def payload(batches, result):
    table = metrics.navigations(batches)
    phase = diagnostics.phases(batches, table)
    sessions, sources, grids = {}, {}, {}
    for batch, (meta, rows, scores) in batches.items():
        for row in rows:
            run = row["run"]
            key = batch + "/" + run
            index = meta["postflight"]["grid_index"][run]
            sessions[key] = {
                **session(row, index, grids),
                "scoring": scores["runs"][run],
            }
            for capture in row["captures"]:
                sources.setdefault(capture["rgb"], batch)
    pairs = []
    for key, raw in zip(table, result["pairs"], strict=True):
        require(list(key) == raw["key"], "different replay order")
        records = {}
        for v, p in zip(table[key], phase[key], strict=True):
            arm = v["arm"]
            require(
                raw[arm]["batch"] == p["batch"]
                and raw[arm]["from_query"] == v["from_query"],
                "different path or timing in replay",
            )
            records[arm] = {
                **raw[arm],
                "hit": metrics.primary(v),
                "phase": p,
                "parts": v["first_parts"],
                "verification": v["accepted_parts"],
                "read_seqs": [r["seq"] for r in v["reads"]],
            }
        pairs.append({"key": list(key), "condition": raw["condition"], **records})
    require(len(pairs) == 528 and len(sessions) == 48, "missing page replay")
    tails = {k: diagnostics.tails(batches, k) for k in plan.ARMS}
    data = {
        "archive": archive.RAW_SHA,
        "report": archive.REPORT_SHA,
        "apps": list(NAMES),
        "commands": list(COMMANDS),
        "decision": result["decision"],
        "contrast": result["P4_vs_H"]["pooled"],
        "tails": {k: report["cases"] for k, report in tails.items()},
        "long_captures": {
            k: report["long_captures"]["cases"] for k, report in tails.items()
        },
        "sessions": sessions,
        "pairs": pairs,
        "outputs": grids,
    }
    return data, sources


def html(data):
    template = Path(__file__).with_name("viewer.html").read_text("utf8")
    require(template.count(MARKER) == 1, "missing evidence marker")
    text = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return template.replace(MARKER, text.replace("<", r"\u003c")).encode()


def build():
    batches, result = archive.study()
    data, sources = payload(batches, result)
    files = {"index.html": html(data)}
    for key, batch in sorted(sources.items()):
        frame(key, {"batch": batch})
        name = f"images/{key}.png"
        files[name] = (run_path(batch) / name).read_bytes()
    return files


def bundle(folder, files, *, create=False):
    path = folder / ZIP
    if create:
        folder.mkdir(parents=True, exist_ok=False)
        (folder / "images").mkdir()
        with ZipFile(path, "x") as z:
            for name, raw in files.items():
                with (folder / name).open("xb") as out:
                    out.write(raw)
                z.writestr(ZipInfo(name), raw, compress_type=ZIP_DEFLATED)
    require(
        {p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()}
        == {ZIP, *files},
        "unexpected replay files",
    )
    with ZipFile(path) as z:
        require(
            z.namelist() == list(files)
            and z.testzip() is None
            and all(
                z.read(k) == raw == (folder / k).read_bytes()
                for k, raw in files.items()
            ),
            "archive, HTML or image mismatch",
        )
    return {
        "zip": digest(path),
        "files": len(files),
        "inventory": fingerprint(list(files)),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--create", action="store_true")
    print(bundle(DEST, build(), **vars(parser.parse_args())))
