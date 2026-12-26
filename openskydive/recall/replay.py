"""Rebuild a self-contained local viewer from the isolated Edge run."""

import json
from pathlib import Path

from ..atlas import NAMES
from . import OUT


def export(folder=OUT):
    data = json.loads((folder / "browser.json").read_text(encoding="utf8"))
    data["names"] = [*NAMES, "等待"]
    base = folder / "live"
    for index, trial in enumerate(data["trials"]):
        for f in trial["frames"]:
            path = base / str(index) / f"{f['frame']}.jpg"
            if not path.is_file():
                raise FileNotFoundError(path)
    html = Path(__file__).with_name("viewer.html").read_text(encoding="utf8")
    payload = json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")
    (base / "index.html").write_text(html.replace("/*DATA*/", payload), encoding="utf8")


if __name__ == "__main__":
    export()
