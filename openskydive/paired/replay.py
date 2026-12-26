"""Build a local, self-contained HTML + PNG replay. Only audited trials are included."""

import argparse
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from .archive import gather
from .audit import require
from .evidence import run_path


def export(name, package=False):
    folder = run_path(name)
    meta, rows, result = gather(folder)
    pulse = meta["manifest"]["suite"] == "passive-pulse"
    if pulse:
        for row in rows:
            row["review"] = [
                event for event in result["events"] if event["run"] == row["run"]
            ]
    elif result.get("partial_releases_after_eos"):
        by_id = {r["run"]: r for r in rows}
        for event in result["partial_releases_after_eos"]:
            by_id[event["run"]].setdefault("partial_releases", []).append(event)
    data = {"id": name, "suite": meta["manifest"]["suite"], "rows": rows}
    payload = json.dumps(
        data, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    )
    html = Path(__file__).with_name("viewer.html").read_text(encoding="utf8")
    require(html.count("/*TRIALS*/") == 1, "viewer placeholder")
    target = folder / "index.html"
    target.write_text(
        html.replace("/*TRIALS*/", payload.replace("<", r"\u003c")),
        encoding="utf8",
        newline="\n",
    )
    keys = {f["rgb"] for r in rows for f in r["captures"]}
    keys.update(r["final_rgb"] for r in rows if "final_rgb" in r)
    if package:
        path = folder / f"{name}.zip"
        with ZipFile(path, "x", compression=ZIP_DEFLATED) as z:
            z.write(target, "index.html")
            for key in sorted(keys):
                rel = f"images/{key}.png"
                z.write(folder / rel, rel)
        with ZipFile(path) as z:
            require(z.testzip() is None, "corrupt archive")
    print(name, len(rows), "trials", len(keys), "distinct frames", target)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ids", nargs="+")
    p.add_argument("--zip", action="store_true", help="also create a fresh offline ZIP")
    args = p.parse_args()
    for name in args.ids:
        export(name, args.zip)
