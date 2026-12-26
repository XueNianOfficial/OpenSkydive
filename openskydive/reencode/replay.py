"""Generate and verify a local bilingual comparison of all six arm contrasts."""

import argparse
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from ..paired.evidence import digest, require, run_path
from ..paired.record import verify_rgb
from . import archive, plan

SHELL = "c9c19c396de1b3b98df46047459aaa1ee153fdaad2b09e498fcc4f2efc3067b8"


def page(name, rows, stats):
    template = Path(__file__).parents[1] / "transient" / "consumption_viewer.html"
    require(digest(template) == SHELL, "unreviewed offline replay shell")
    # Retain the original responsive markup, controls and offline-only CSP.
    # No role-specific script or measurement from the earlier study is embedded.
    head, tag, _ = template.read_text(encoding="utf8").partition("<script>")
    js = Path(__file__).with_name("viewer.js").read_text(encoding="utf8")
    require(tag and "</script" not in js.lower(), "invalid offline script")
    data = {
        "name": name,
        "trials": rows,
        "events": stats["events"],
        "traces": stats["diagnostic"],
    }
    payload = json.dumps(
        data, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    )
    script = '"use strict";\nconst data=' + payload.replace("<", r"\u003c") + ";\n" + js
    return (head + tag + script + "\n</script>\n</body>\n</html>\n").encode()


def bundle(name, folder, rows, stats, package=False):
    """Create exclusively; subsequent calls verify both bytes and member names."""
    html = page(name, rows, stats)
    images = {}
    for key in sorted({f["rgb"] for r in rows for f in r["captures"]}):
        require(
            len(key) == 64 and set(key) <= set("0123456789abcdef"),
            "invalid image identity",
        )
        path = f"images/{key}.png"
        verify_rgb(folder / path, key)
        images[path] = (folder / path).read_bytes()
    index, target = folder / "index.html", folder / (name + ".zip")
    require(
        (not index.exists() or index.read_bytes() == html)
        and (not package or not target.exists()),
        "replay exists or was changed",
    )
    members = {"index.html": html, **images}
    if not index.exists():
        with index.open("xb") as out:
            out.write(html)
    if package:
        with ZipFile(target, "x", compression=ZIP_DEFLATED) as z:
            for path, data in members.items():
                z.writestr(path, data)
    if target.exists():
        with ZipFile(target) as z:
            require(
                z.namelist() == list(members)
                and z.testzip() is None
                and all(z.read(k) == v for k, v in members.items()),
                "unexpected or altered replay member",
            )
    return index, len(images)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--zip", action="store_true", help="Also create a new offline ZIP")
    args = cli.parse_args()
    _, trials, stats = archive.study(local=True)
    index, count = bundle(plan.NAME, run_path(plan.NAME), trials, stats, args.zip)
    print(plan.NAME, len(trials), "requests", count, "images", index)
