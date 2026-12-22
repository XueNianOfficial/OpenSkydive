"""Package a local pre-action RGB viewer with learned gate values."""

import json
from pathlib import Path

from . import OUT


def main(base=OUT / "live"):
    data = {}
    for episode in sorted(base.glob("*/episode.json")):
        row = json.loads(episode.read_text())
        if not row["trace"]:
            continue
        for i, item in enumerate(row["trace"]):
            if not (episode.parent / f"{i:03d}.png").is_file():
                raise FileNotFoundError(episode)
        data[episode.parent.name] = {
            k: row[k]
            for k in ("seed", "external", "scenario", "trace", "complete", "layout")
        }
    if not data:
        raise FileNotFoundError("Run openskydive.motor.live first")
    html = Path(__file__).with_name("viewer.html").read_text(encoding="utf8")
    target = OUT.parent / "continuum" / "live" / "index.html"
    html = html.replace(
        "../../continuum/live/index.html",
        target.relative_to(base.resolve(), walk_up=True).as_posix(),
    )
    (base / "index.html").write_text(
        html.replace("/*DATA*/", json.dumps(data).replace("<", r"\u003c")),
        encoding="utf8",
    )


if __name__ == "__main__":
    main()
