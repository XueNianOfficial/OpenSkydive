"""Private, offline action comparison. No dispatch or native capture facilities."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

from ..capture_study.snap_replay import packed
from ..overlap.disclosure import fingerprint
from ..paired.evidence import digest, require, run_path
from . import archive, inputs

DEST = run_path(inputs.NAME + "-replay")
ZIP_SHA = "df60c807b7da0b9d6705a488cb40472f1dcb25815d0531176be3fa0ba7a6ea55"


def document(rows, images, results):
    pairs = {}
    for a, r in zip(rows, results, strict=True):
        key = tuple(a["key"])
        pair = pairs.setdefault(key, {})
        require(
            a["arm"] not in pair and inputs.identity(a) == r["identity"],
            "unbound replay pair",
        )
        pair[a["arm"]] = {**a, "calls": r["calls"]}
    require(all(set(pair) == {"H", "P4"} for pair in pairs.values()), "missing peer")
    template = Path(__file__).with_name("viewer.html").read_text("utf8")
    marker = "/*OFFLINE_EVIDENCE*/"
    require(template.count(marker) == 1, "missing replay template")
    payload = {
        "pairs": [pairs[k] for k in sorted(pairs)],
        "reader": {r["rgb"]: r for r in images},
        "archive": archive.RAW,
        "page": inputs.RAW,
    }
    data = json.dumps(
        payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    )
    return template.replace(marker, data.replace("<", r"\u003c")).encode()


def build(rows, images, results):
    members = {"index.html": document(rows, images, results)}
    for key, names in inputs.gallery(rows).items():
        inputs.pixels(names[0], key)
        filename = f"images/{key}.png"
        members[filename] = (run_path(names[0]) / filename).read_bytes()
    return members


def bundle(folder, members, *, create=False):
    target = folder / (inputs.NAME + ".zip")
    require(
        "index.html" in members
        and all(
            path == "index.html"
            or (
                path.startswith("images/")
                and path.endswith(".png")
                and len(path) == 75
                and set(path[7:-4]) <= set("0123456789abcdef")
            )
            for path in members
        ),
        "invalid member",
    )
    if create:
        payload = packed(members)
        if folder == DEST:
            require(sha256(payload).hexdigest() == ZIP_SHA, "unreviewed ZIP")
        folder.mkdir(parents=True, exist_ok=False)
        (folder / "images").mkdir()
        with target.open("xb") as z:
            z.write(payload)
        for path, data in members.items():
            with (folder / path).open("xb") as sink:
                sink.write(data)
    require(
        {p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()}
        == {target.name, *members},
        "replay inventory mismatch",
    )
    with ZipFile(target) as z:
        require(
            z.namelist() == list(members)
            and z.testzip() is None
            and all(
                (folder / p).read_bytes() == z.read(p) == data
                for p, data in members.items()
            ),
            "replay content mismatch",
        )
    key = digest(target)
    if folder == DEST:
        require(key == ZIP_SHA, "changed replay ZIP")
    return {"zip": key, "inventory": fingerprint(list(members)), "files": len(members)}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--create", action="store_true")
    create = cli.parse_args().create
    require(not create or not DEST.exists(), "sealed replay already exists")
    _, rows, images, results, _ = archive.study()
    print(bundle(DEST, build(rows, images, results), create=create))
