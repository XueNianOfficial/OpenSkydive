"""Build the offline RGB, grid and downstream comparison on the recording host."""

import argparse
import gzip
import json
from hashlib import sha256
from pathlib import Path
from statistics import median
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np

from ..atlas import NAMES
from ..online.publication_study import fingerprint
from ..overlap.disclosure import strict_json
from ..paired.evidence import digest, require, run_path
from ..relay import CLASSES
from . import archive, design, downstream, run, stripes

DEST = run_path("reader-stripes-replay")


def compact(record):
    base = record["times"][0]
    return [
        record["grid"],
        [v - base for v in record["times"]],
        [
            [
                *(
                    w[k] - base
                    for k in (
                        "start",
                        "bound_at",
                        "model_start",
                        "model_end",
                        "returned_at",
                        "end",
                    )
                ),
                w["cycles"],
                w["same_processor"],
            ]
            for w in record["workers"]
        ],
    ]


def heat(a, b):
    """Per-position maximum absolute logit difference across all 30 classes."""
    if a == b:
        return []

    def array(key):
        raw = (run.FOLDER / "grids" / (key + ".f32")).read_bytes()
        require(sha256(raw).hexdigest() == key, "wrong grid overlay")
        return (
            np.frombuffer(raw, dtype="<f4").reshape(CLASSES, 18, 30).astype(np.float64)
        )

    values = np.abs(array(a) - array(b)).max(axis=0).flatten()
    return [[i, float(v)] for i, v in enumerate(values) if v > 0]


def comparisons(groups):
    result = []
    for i in range(len(design.ARMS)):
        diffs = [row[i][1][-1] - row[0][1][-1] for row in groups]
        result.append([median(diffs), sum(v < 0 for v in diffs)])
    return result


def event_inputs(row):
    """Link each scored output to its non-cache image(s), independently of the arm."""
    origin = {
        obs["seq"]: row["captures"][obs["source"] - 1]["rgb"] for obs in row["readings"]
    }
    labels = {k: [] for k in downstream.COUNTS}
    for action in row["actions"]:
        seq = action["seq"]
        if action["kind"] != "save":
            labels["locate"].append([origin[seq], None, action["goal"]])
        first = origin[action.get("draft_seq", seq)]
        for c in action["checks"]:
            labels["effect"].append(
                [origin[c["seq"]], first, action["kind"] + " " + action["goal"]]
            )
    for event in downstream.events(row):
        if "purpose" in event:
            labels["delta"].append([origin[event["seq"]], None, event["purpose"]])
        else:
            terminal = row["actions"][event["ordinal"]]["checks"][-1]
            for name in ("gate", "candidate"):
                labels[name].append(
                    [origin[terminal["seq"]], None, event["delivery"]["result"]]
                )
    return labels


def history(batches, samples):
    """Only link data from the integrity-checked calls, without running a model."""
    require(digest(archive.RAW) == archive.RAW_SHA, "replay archive changed")
    with gzip.open(archive.RAW, "rb") as src:
        next(src)
        next(src)
        experiments = strict_json(next(src))
    result = []
    for session, row in downstream.organize(batches):
        labels = event_inputs(row)
        controls = downstream.historical(row)
        for name in labels:
            outputs = [experiments[a][session][name] for a in design.ARMS]
            for i, (info, original, *actual) in enumerate(
                zip(labels[name], controls[name], *outputs, strict=True)
            ):
                key, before, kind = info
                require(
                    key in samples and (before is None or before in samples),
                    "missing source",
                )
                # Field absence means exact agreement. A recorded abstention is null.
                changed = {
                    a: v
                    for a, v in zip(design.ARMS, actual, strict=True)
                    if v != original
                }
                result.append([key, before, session, name, i, kind, original, changed])
    require(
        len(result) == sum(downstream.COUNTS.values()), "missing downstream outcomes"
    )
    return result


def build():
    meta, calls, report = archive.study()
    batches, samples = design.records()
    cells = {}
    deltas = {}
    sources = {}
    images = {}
    for key, src in samples.items():
        run.frame(key, src)
        path = run_path(src["batch"]) / "images" / (key + ".png")
        images["images/" + key + ".png"] = path.read_bytes()
        groups = []
        for r in range(design.ROUNDS):
            records = []
            h = calls["H"][r, key]["grid"]
            for arm in design.ARMS:
                rec = calls[arm][r, key]
                grid = rec["grid"]
                if grid not in cells:
                    cells[grid] = [rec["scores"], rec["cells"]]
                pair = h + grid
                if pair not in deltas:
                    deltas[pair] = heat(h, grid)
                records.append(compact(rec))
            groups.append(records)
        sources[key] = {
            "layout": src["layout"],
            "calls": groups,
            "paired": comparisons(groups),
        }
    require(
        len(images) == 328 and len(cells) <= meta["complete"]["grids"],
        "incomplete preview",
    )
    params = {
        "arms": list(design.ARMS),
        "layouts": sources,
        "outputs": cells,
        "heat": deltas,
        "names": list(NAMES),
        "history": history(batches, samples),
        "cuts": {
            a: list(stripes.SPLITS[1 if a == "H" else int(a[1])]) for a in design.ARMS
        },
        "selection": report["selection"],
        "aggregate": {
            arm: {
                "median": report["vs_H"][arm]["median_image_delta_ms"],
                "p95": report["vs_H"][arm]["p95_delta_ms"],
                "cycles": report["vs_H"][arm]["cycles_ratio"],
                "equivalent": report["equivalent"][arm],
                "failures": report["vs_H"][arm]["failures"],
            }
            for arm in design.ARMS
        },
        "archive": archive.RAW_SHA,
    }
    template = Path(__file__).with_name("viewer.html").read_text("utf8")
    require(template.count("/*EVIDENCE*/") == 1, "replay marker")
    text = json.dumps(
        params, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).replace("<", r"\u003c")
    return {"index.html": template.replace("/*EVIDENCE*/", text).encode(), **images}


def bundle(folder, contents, *, create=False):
    path = folder / (design.NAME + ".zip")
    if create:
        folder.mkdir(parents=True, exist_ok=False)
        (folder / "images").mkdir()
        with ZipFile(path, "x") as z:
            for name, raw in contents.items():
                with (folder / name).open("xb") as out:
                    out.write(raw)
                z.writestr(ZipInfo(name), raw, compress_type=ZIP_DEFLATED)
    require(
        {p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()}
        == {path.name, *contents},
        "unexpected offline files",
    )
    with ZipFile(path) as z:
        require(
            z.namelist() == list(contents)
            and z.testzip() is None
            and all(
                z.read(k) == v == (folder / k).read_bytes() for k, v in contents.items()
            ),
            "unexpected stripe replay bytes",
        )
    return {
        "files": len(contents),
        "zip": digest(path),
        "inventory": fingerprint(list(contents)),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--create", action="store_true")
    print(bundle(DEST, build(), **vars(cli.parse_args())))
