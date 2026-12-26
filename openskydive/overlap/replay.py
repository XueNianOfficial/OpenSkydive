"""Render an offline host timeline and inspect the measured predictions on RGB."""

import argparse
import base64
import json
from hashlib import sha256
from pathlib import Path

import cv2

from ..atlas import NAMES
from ..paired.evidence import require, run_path
from ..relay.desk import render, sample
from . import SEEDS
from .study import NAME, check_study


def image(key, seed):
    rgb = render(sample(seed))[0]
    require(
        sha256(rgb).hexdigest() == key, "local rendering differs from recorded pixels"
    )
    ok, png = cv2.imencode(".png", rgb[:, :, ::-1])
    require(ok, "PNG compression failed")
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def build(name):
    require(name == NAME, "no reviewed profile set for this host study")
    data, summary, device, partial = check_study()
    folder = run_path(name)
    folder.mkdir(parents=True, exist_ok=True)
    runs = data["runs"]
    evidence = {
        "apps": list(NAMES) + ["翻页"],
        "images": [
            image(k, s) for k, s in zip(runs[0]["startup"]["rgb"], SEEDS, strict=True)
        ],
        "runs": [{k: r[k] for k in ("id", "rows", "startup")} for r in runs],
        "profiles": device["profiles"],
        "invocations": device["invocations"],
        "failure": {
            "id": partial["id"],
            "status": partial["failure"],
            "warmup_qwen": [r["qwen"] for r in partial["rows"]],
            "drained_ms": [r["drained_ms"] for r in partial["rows"]],
        },
        **summary,
    }
    page = Path(__file__).with_name("viewer.html").read_text(encoding="utf8")
    raw = json.dumps(
        evidence, allow_nan=False, ensure_ascii=False, separators=(",", ":")
    )
    require(page.count("__DATA__") == 1, "missing evidence marker")
    text = page.replace("__DATA__", raw.replace("<", "\\u003c"))
    dest = folder / "index.html"
    if dest.exists() and dest.read_text(encoding="utf8") == text:
        return dest
    with dest.open("x", encoding="utf8", newline="\n") as f:
        f.write(text)
    return dest


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name")
    print(build(p.parse_args().name))
