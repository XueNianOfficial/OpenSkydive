"""Validate raw episode totals, then export the measured results without weights."""

import json
from hashlib import sha256

from ..pixels.net import ROOT
from .evaluate import MODES, summarize
from .model import OUT


def read(name):
    return json.loads((OUT / f"{name}.json").read_text(encoding="utf-8"))


def main():
    report = {
        key: read(key)
        for key in ("training", "short", "evaluation", "retention", "check", "schedule")
    }
    report["weights_sha256"] = {
        p.name: sha256(p.read_bytes()).hexdigest()
        for p in sorted(OUT.glob("*.safetensors"))
    }
    for mode in MODES:
        rows = read(mode)
        actual = summarize(rows)
        if not actual.items() <= report["evaluation"][mode].items():
            raise ValueError(f"Inconsistent totals for {mode}")
    for experiment in ("live", "adaptive"):
        data = read(experiment)
        for arm, runs in data["rows"].items():
            if not summarize(runs).items() <= data["summary"][arm].items():
                raise ValueError(f"Inconsistent totals for {experiment} {arm}")
        report[experiment] = data["summary"]
    report["example"] = read("three_switches")[0]
    path = ROOT / "research" / "recurrent_results.json"
    path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(path)


if __name__ == "__main__":
    main()
