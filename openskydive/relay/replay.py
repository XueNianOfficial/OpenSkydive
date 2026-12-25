"""Offline traces from the isolated browser, linked by case and frame index."""

import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import cv2

from . import OUT

LIVE = OUT / "live"


def store_trial(row, images):
    dest = LIVE / str(row["case"])
    dest.mkdir(parents=True, exist_ok=True)
    for i, rgb in enumerate(images):
        if not cv2.imwrite(str(dest / f"{i}.png"), rgb[:, :, ::-1]):
            raise OSError(dest)
    (dest / "trace.json").write_text(
        json.dumps(row, ensure_ascii=False), encoding="utf8"
    )


def export(rows):
    payload = [row for row in rows if row["mode"] == "parallel" and row["actions"]]
    if not payload:
        return
    for row in payload:
        directory = LIVE / str(row["case"])
        if json.loads(
            (directory / "trace.json").read_text(encoding="utf8")
        ) != json.loads(json.dumps(row)):
            raise ValueError("mixed replay data")
        for a in row["actions"]:
            if (
                "draft_frame" in a
                and not (directory / f"{a['draft_frame']}.png").exists()
            ):
                raise FileNotFoundError(directory)
            for item in [a, *a["checks"]]:
                if not (directory / f"{item['frame']}.png").exists():
                    raise FileNotFoundError(directory)
    html = Path(__file__).with_name("viewer.html").read_text(encoding="utf8")
    (LIVE / "index.html").write_text(
        html.replace(
            "/*DATA*/", json.dumps(payload, ensure_ascii=False).replace("<", r"\u003c")
        ),
        encoding="utf8",
    )
    print(LIVE / "index.html")
    return payload


def package(rows):
    payload = export(rows)
    if not payload:
        raise ValueError("no frames to package")
    path = OUT / "Relay-14.zip"
    with ZipFile(path, "w", compression=ZIP_DEFLATED) as archive:
        archive.write(LIVE / "index.html", "index.html")
        for row in payload:
            case = int(row["case"])
            indices = {
                int(item[key])
                for act in row["actions"]
                for item in [act, *act["checks"]]
                for key in ("frame", "draft_frame")
                if key in item
            }
            for i in sorted(indices):
                rel = f"{case}/{i}.png"
                if not (LIVE / rel).resolve().is_relative_to(LIVE.resolve()):
                    raise ValueError(rel)
                archive.write(LIVE / rel, rel)
    with ZipFile(path) as archive:
        if archive.testzip() is not None:
            raise ValueError("corrupt replay")
        print(path, len(payload), "cases", len(archive.namelist()) - 1, "frames")


if __name__ == "__main__":
    from . import ROOT

    package(
        json.loads(
            (ROOT / "research" / "relay_results.json").read_text(encoding="utf8")
        )["trials"]
    )
