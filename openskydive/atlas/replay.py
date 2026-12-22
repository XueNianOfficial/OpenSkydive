"""Package real screenshot/action pairs. Never pick up traces left by previous runs."""

import json
from pathlib import Path

from . import CODES, NAMES, ROOT
from .agent import OFFSETS
from .evaluate import LIVE


def export():
    results = json.loads(
        (ROOT / "research" / "atlas_results.json").read_text(encoding="utf8")
    )
    runs = {}
    for row in results["checks"] + results["tasks"]:
        if not row["steps"]:
            continue
        folder = LIVE / row["name"]
        item = json.loads((folder / "run.json").read_text(encoding="utf8"))
        if item["actions"] != row["actions"] or len(item["trace"]) != len(row["steps"]):
            raise ValueError(folder)
        for i, r in enumerate(item["trace"]):
            if not (folder / f"{i:03d}.png").is_file():
                raise FileNotFoundError(folder)
            if abs(sum(r["stages"].values()) - r["ms"]) > 1e-5:
                raise ValueError("time")
        runs[row["name"]] = item
    data = {
        "runs": runs,
        "offsets": OFFSETS,
        "names": dict(zip(CODES + "X>", NAMES + ("常用", "翻页"))),
    }
    template = Path(__file__).with_name("viewer.html").read_text(encoding="utf8")
    (LIVE / "index.html").write_text(
        template.replace(
            "/*DATA*/",
            json.dumps(
                data, ensure_ascii=False, allow_nan=False, separators=(",", ":")
            ).replace("<", r"\u003c"),
        ),
        encoding="utf8",
    )
    print(len(runs), LIVE / "index.html")


if __name__ == "__main__":
    export()
