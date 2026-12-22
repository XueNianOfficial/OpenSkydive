"""Export a self-contained inspector with relative, offline RGB frame links."""

import json
from pathlib import Path

from ..motor import ACTIONS
from ..motor.objects import ALPHABET
from . import OUT, VARIANTS
from .evaluate import TEST
from .vision import NAMES


def export(base=OUT / "live", seed=TEST[0][0]):
    episodes = {}
    for path in sorted(base.glob("*/episode.json")):
        if not (path.parent.name == "sessions" or f"-{seed}-" in path.parent.name):
            continue
        row = json.loads(path.read_text())
        if not row["frames"] or not row["trace"]:
            continue
        for i, item in enumerate(row["trace"]):
            if not (path.parent / f"{i:03d}.png").is_file():
                raise FileNotFoundError(path)
            if abs(item["ms"] - sum(item["timing"].values())) > 1e-5:
                raise ValueError("timing mismatch")
        episodes[path.parent.name] = row
    if not episodes:
        raise FileNotFoundError("No recorded episodes")
    data = {
        "episodes": episodes,
        "actions": ACTIONS,
        "variants": VARIANTS,
        "anchors": NAMES,
        "alphabet": ALPHABET,
    }
    page = Path(__file__).with_name("viewer.html").read_text(encoding="utf8")
    target = OUT.parent / "studio" / "live" / "index.html"
    page = page.replace(
        "../../studio/live/index.html",
        target.relative_to(base.resolve(), walk_up=True).as_posix(),
    )
    (base / "index.html").write_text(
        page.replace(
            "/*DATA*/",
            json.dumps(data, separators=(",", ":"), allow_nan=False).replace(
                "<", r"\u003c"
            ),
        ),
        encoding="utf8",
    )
    print(base / "index.html")


if __name__ == "__main__":
    export()
