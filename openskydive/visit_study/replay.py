"""Build the visit01 local-only comparison from preserved RGB. No browser input API."""

import argparse
import json
import re
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

from PIL import Image

from ..capture_study.snap_replay import packed
from ..overlap.disclosure import fingerprint
from ..paired.evidence import digest, require, run_path
from ..relay import HEIGHT, WIDTH
from . import archive, collect, local, plan

DEST = run_path(plan.NAME + "-replay")
ZIP_SHA = "85096fc865720dd631849f16dffe736676c21f43c534125b7747f4c449b4983e"


def document(rows, stats):
    data = json.dumps(
        {
            "archive": stats["archive_sha256"],
            "primary": stats["primary"],
            "groups": stats["comparisons"]["groups"],
            "repeat": stats["comparisons"]["repeat"],
            "labels": stats["episodes"],
            "rows": rows,
        },
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    template = Path(__file__).with_name("viewer.html").read_text("utf8")
    marker = "/*VISIT_DATA*/"
    require(template.count(marker) == 1, "missing visit template")
    return template.replace(marker, data.replace("<", r"\u003c")).encode()


def rgb_png(key, raw):
    require(
        len(raw) == HEIGHT * WIDTH * 3 and sha256(raw).hexdigest() == key,
        "unrecognized frame bytes",
    )
    buffer = BytesIO()
    with Image.frombytes("RGB", (WIDTH, HEIGHT), raw) as im:
        im.save(buffer, format="PNG", compress_level=6)
    png = buffer.getvalue()
    with Image.open(BytesIO(png)) as im:
        require(im.mode == "RGB" and im.tobytes() == raw, "changed replay image")
    return png


def build(rows, stats):
    frames = {q[k]["rgb"] for r in rows for q in r["requests"] for k in ("B", "V")}
    require(
        len(frames) == stats["independent"]["files"]["rgb"], "wrong replay coverage"
    )
    return {
        "index.html": document(rows, stats),
        **{
            f"images/{key}.png": rgb_png(key, local.read(collect.FOLDER, "rgb", key))
            for key in sorted(frames)
        },
    }


def bundle(folder, members, *, create=False):
    target = folder / (plan.NAME + ".zip")
    require(
        "index.html" in members
        and len(members) > 1
        and all(
            name == "index.html" or re.fullmatch(r"images/[0-9a-f]{64}\.png", name)
            for name in members
        ),
        "invalid offline file name",
    )
    if create:
        blob = packed(members)
        if folder.resolve() == DEST.resolve():
            require(sha256(blob).hexdigest() == ZIP_SHA, "unreviewed local ZIP")
        folder.mkdir(parents=True, exist_ok=False)
        (folder / "images").mkdir()
        with target.open("xb") as out:
            out.write(blob)
        for name, raw in members.items():
            with (folder / name).open("xb") as file:
                file.write(raw)
    require(
        {p.relative_to(folder).as_posix() for p in folder.rglob("*")}
        == {target.name, "images", *members}
        and not any(p.is_symlink() for p in folder.rglob("*")),
        "replay inventory differs",
    )
    with ZipFile(target) as z:
        require(
            z.namelist() == list(members)
            and z.testzip() is None
            and all(
                z.read(k) == data == (folder / k).read_bytes()
                for k, data in members.items()
            ),
            "changed replay bytes",
        )
    key = digest(target)
    if folder.resolve() == DEST.resolve():
        require(key == ZIP_SHA, "changed local ZIP")
    return {
        "zip": key,
        "members": len(members),
        "inventory": fingerprint(list(members)),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--create", action="store_true")
    create = cli.parse_args().create
    require(not create or not DEST.exists(), "sealed or partial replay")
    _, rows, stats = archive.study()
    print(bundle(DEST, build(rows, stats), create=create))
