"""Build once or verify the private offline timing comparison for snap04."""

import argparse
import json
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from ..overlap.disclosure import fingerprint
from ..paired.evidence import digest, require, run_path
from ..paired.exposure import stamp_ns
from ..paired.record import verify_rgb
from . import breakdown, snap_archive
from .probe import NAME

DEST = run_path(NAME + "-replay")
ZIP_SHA = "00a705985d6e318a4b4e92c11bbb031b117d5f95ca9dd146125ca8d5c2742fd9"


def document(meta, rows, stats):
    payload = []
    for r in rows:
        entry = {
            k: r[k]
            for k in (
                "run",
                "block",
                "arm",
                "duration_ms",
                "seed",
                "kind",
                "switches",
                "expected_centers",
            )
        }
        entry["windows"] = [
            {
                "begin": stamp_ns(w["begin"]),
                "ack": stamp_ns(w["ack"]),
                "until": stamp_ns(w["until"]),
                "target": w["state"],
                "path": stats["diagnostics"]["events"][r["run"]][e["index"]],
                **e,
            }
            for w, e in zip(
                r["windows"], stats["events"].get(r["run"], []), strict=True
            )
        ]
        durations = breakdown.durations(
            r["captures"], r["spans"], timed=bool(r["spans"])
        )
        entry["frames"] = [
            {
                "id": f["seq"],
                "digest": f["rgb"],
                "state": meta["pixels"][str(r["seed"])][f["rgb"]]["state"],
                "start": stamp_ns(f["start"]),
                "end": stamp_ns(f["end"]),
                "duration": d,
                "request": r["spans"][f["seq"] - 1] if r["spans"] else None,
            }
            for f, d in zip(r["captures"], durations, strict=True)
        ]
        payload.append(entry)
    shell = Path(__file__).with_name("snap_viewer.html").read_text(encoding="utf8")
    require(shell.count("/*MEASUREMENTS*/") == 1, "missing timing template")
    data = json.dumps(
        {
            "rows": payload,
            "changes": stats["changes"],
            "paired": stats["paired"],
            "primary": meta["pixels"],
            "planes": meta["channels"],
            "archive": snap_archive.RAW,
        },
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return shell.replace("/*MEASUREMENTS*/", data.replace("<", r"\u003c")).encode()


def build():
    meta, rows, stats = snap_archive.study(local=True)
    members = {"index.html": document(meta, rows, stats)}
    for key in sorted({f["rgb"] for r in rows for f in r["captures"]}):
        require(
            len(key) == 64 and set(key) <= set("0123456789abcdef"),
            "invalid RGB identity",
        )
        path = f"images/{key}.png"
        verify_rgb(run_path(NAME) / path, key)
        members[path] = (run_path(NAME) / path).read_bytes()
    return members


def packed(members):
    """Pin the exact ZIP bytes before creating any files in the sealed folder."""
    buffer = BytesIO()
    with ZipFile(buffer, "w") as z:
        for name, raw in members.items():
            z.writestr(ZipInfo(name), raw, compress_type=ZIP_DEFLATED)
    return buffer.getvalue()


def bundle(folder, members, *, create=False):
    target = folder / (NAME + ".zip")
    require(
        "index.html" in members
        and all(
            name == "index.html"
            or (
                name.startswith("images/")
                and name.endswith(".png")
                and len(name[7:-4]) == 64
                and set(name[7:-4]) <= set("0123456789abcdef")
            )
            for name in members
        ),
        "invalid replay member",
    )
    if create:
        data = packed(members)
        if folder == DEST:
            require(sha256(data).hexdigest() == ZIP_SHA, "unreviewed replay bytes")
        folder.mkdir(parents=True, exist_ok=False)
        (folder / "images").mkdir()
        with target.open("xb") as z:
            z.write(data)
        for path, raw in members.items():
            with (folder / path).open("xb") as f:
                f.write(raw)
    require(
        {p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()}
        == {target.name, *members},
        "unexpected replay files",
    )
    with ZipFile(target) as z:
        require(
            z.namelist() == list(members)
            and z.testzip() is None
            and all(
                z.read(k) == v == (folder / k).read_bytes() for k, v in members.items()
            ),
            "changed replay package",
        )
    actual = digest(target)
    if folder == DEST:
        require(actual == ZIP_SHA, "changed sealed replay bytes")
    return {
        "zip": actual,
        "inventory": fingerprint(list(members)),
        "files": len(members),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--create", action="store_true", help="create the local files once"
    )
    args = cli.parse_args()
    print(bundle(DEST, build(), create=args.create))
