"""Package an offline pulse comparison. Embed only verified formal records."""

import argparse
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from ..paired.evidence import require, run_path
from .consumption_archive import NAME, study


def page(name, rows, events):
    data = {"name": name, "trials": rows, "events": events}
    payload = json.dumps(
        data, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    )
    html = (
        Path(__file__).with_name("consumption_viewer.html").read_text(encoding="utf8")
    )
    require(html.count("/*STUDY*/") == 1, "missing data slot")
    return html.replace("/*STUDY*/", payload.replace("<", r"\u003c")).encode("utf8")


def bundle(name, folder, rows, events, package):
    html = page(name, rows, events)
    keys = {c["rgb"] for r in rows for c in r["captures"]}
    require(
        all(len(k) == 64 and set(k) <= set("0123456789abcdef") for k in keys),
        "invalid RGB",
    )
    images = [f"images/{key}.png" for key in sorted(keys)]
    index = folder / "index.html"
    path = folder / (name + ".zip")
    require(
        all((folder / f).is_file() for f in images)
        and (not index.exists() or index.read_bytes() == html)
        and (not package or not path.exists()),
        "missing image or occupied replay path",
    )
    if not index.exists():
        with index.open("xb") as f:
            f.write(html)
    if package:
        with ZipFile(path, "x", compression=ZIP_DEFLATED) as z:
            z.writestr("index.html", html)
            for image in images:
                z.write(folder / image, image)
    if path.is_file():
        with ZipFile(path) as z:
            require(
                z.testzip() is None
                and z.namelist() == ["index.html", *images]
                and z.read("index.html") == html
                and all(z.read(im) == (folder / im).read_bytes() for im in images),
                "altered replay or unexpected members",
            )
    return index, len(images)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--zip", action="store_true", help="Also create a new portable ZIP"
    )
    args = parser.parse_args()
    _, rows, stats = study(local=True)
    index, n = bundle(NAME, run_path(NAME), rows, stats["events"], args.zip)
    print(NAME, len(rows), "trials", n, "distinct frames", index)
