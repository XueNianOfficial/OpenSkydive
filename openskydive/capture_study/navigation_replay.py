"""Build a paired, offline view of navigation sources on the original host."""

import argparse
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from ..online import reader_study
from ..paired.evidence import digest, load, require, run_path
from ..paired.exposure import stamp_ns
from ..paired.record import verify_rgb
from . import verification

TARGET = run_path("navigation-verification")


def query(row, response):
    q = row["queries"][response["index"]]
    start = stamp_ns(q["start"])
    actions = row["actions"][q["first_action"] : q["action_end"]]
    predictions = {p["seq"]: p for p in row["readings"]}
    frames = []

    def frame(k, role, action=None):
        f = row["captures"][k - 1]
        p = predictions.get(k)
        data = {
            "seq": k,
            "role": role,
            "rgb": f["rgb"],
            "start": stamp_ns(f["start"]) - start,
            "end": stamp_ns(f["end"]) - start,
            "prediction": None
            if not p
            else {
                field: p[field]
                for field in ("source", "generation", "scores", "cells")
                if field in p
            },
        }
        if action:
            data.update(
                goal=action["goal"],
                kind=action["kind"],
                issue=stamp_ns(action["issue"]) - start,
                sent=stamp_ns(action["sent"]) - start,
            )
            if role == "used":
                data["accepted"] = stamp_ns(action["checks"][0]["at"]) - start
                data["effect"] = action["checks"][0]["raw"]
            elif role == "previous":
                require(
                    data["start"] < data["sent"] < data["end"], "frame not in flight"
                )
            else:
                require(
                    p is None and data["sent"] <= data["start"],
                    "unexpected skipped reading",
                )
        frames.append(data)

    frame(q["initial_seq"], "initial")
    if response["reread"]:
        frame(actions[0]["seq"], "reread")
    for a, s in zip(actions, response["source_comparisons"], strict=True):
        k = s["first_eligible"]
        frame(k - 1, "previous", a)
        if k != s["used"]:
            frame(k, "skipped", a)
        frame(s["used"], "used", a)
    stages = response["stages"]
    require(
        frames[-1]["accepted"] == stages["query_to_accept"], "wrong visual endpoint"
    )
    return {
        "frames": frames,
        "first": response["first"],
        "condition": response["condition"],
        "revision": None
        if not response["revision"]
        else stages["query_to_issue"] - response["revision"]["to_issue"],
        "displaced": response["displaced"],
        "stages": stages,
        "whole": response["whole"],
        "commands": [
            {
                "event": c["event"],
                "proposal": c["proposal"],
                "logits": c["logits"],
                "end": stamp_ns(c["end"]) - start,
            }
            for c in row["commands"]
            if c["purpose"] != "receipt" and q["start"] <= c["start"] <= q["end"]
        ],
    }


def build():
    require(
        digest(verification.REPORT) == verification.REPORT_SHA
        and digest(reader_study.PROOF) == reader_study.PROOF_DIGEST,
        "changed evidence",
    )
    records = reader_study.batches(load(reader_study.PROOF))
    data = {}
    images = {}
    for name, rows in records.items():
        arm, _ = reader_study.DESIGN[name]
        for row in rows:
            for response in verification.decompose(row):
                key = f"{row['run']} · {response['index'] + 1:02d}"
                cell = data.setdefault(key, {})
                require(arm not in cell, "duplicate replay arm")
                cell[arm] = item = {"name": name, **query(row, response)}
                for f in item["frames"]:
                    rgb = f["rgb"]
                    if rgb not in images:
                        path = run_path(name) / "images" / (rgb + ".png")
                        verify_rgb(path, rgb)
                        images[rgb] = path.read_bytes()
    require(
        len(data) == 264 and all(set(c) == set("AHL") for c in data.values()),
        "incomplete paired replay",
    )
    template = (
        Path(__file__).with_name("navigation_viewer.html").read_text(encoding="utf8")
    )
    require(template.count("/*REPLAY*/") == 1, "missing replay marker")
    raw = json.dumps(
        data, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":")
    )
    html = template.replace("/*REPLAY*/", raw.replace("<", r"\u003c")).encode()
    return {
        "index.html": html,
        **{"images/" + k + ".png": images[k] for k in sorted(images)},
    }


def bundle(folder, members, *, create=False):
    target = folder / "navigation.zip"
    if create:
        folder.mkdir(exist_ok=False)
        (folder / "images").mkdir()
        with ZipFile(target, "x") as z:
            for filename, payload in members.items():
                with (folder / filename).open("xb") as f:
                    f.write(payload)
                z.writestr(ZipInfo(filename), payload, compress_type=ZIP_DEFLATED)
    with ZipFile(target) as z:
        require(
            z.namelist() == list(members)
            and z.testzip() is None
            and all(
                (folder / name).read_bytes() == payload == z.read(name)
                for name, payload in members.items()
            ),
            "changed navigation replay",
        )
    return {"files": len(members), "zip": digest(target)}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--create", action="store_true", help="write a new local copy; otherwise verify"
    )
    args = cli.parse_args()
    print(bundle(TARGET, build(), create=args.create))
