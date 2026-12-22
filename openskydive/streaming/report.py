"""Cross-check source rows before publishing the local stage-five summary."""

import json
from pathlib import Path

from .data import OUT
from .evaluate import MODES, summary
from .live import stats


def read(name):
    return json.loads((OUT / f"{name}.json").read_text(encoding="utf8"))


def main():
    bench = read("bench")
    result = {"training": read("training"), "bench": bench["summary"]}
    for mode in MODES:
        group = [
            r for r in bench["rows"] if r["kind"] == "append" and r["mode"] == mode
        ]
        if sorted(r["index"] for r in group) != list(range(len(bench["cases"]))):
            raise ValueError("Missing or duplicated measurements")
        for band in range(3):
            s = summary([r for r in group if r["band"] == band])
            expected = bench["summary"][mode][band]
            if json.loads(json.dumps(s)) != expected:
                raise ValueError((mode, band))
    for name in ("live", "guarded"):
        data = read(name)
        for mode, rows in data["rows"].items():
            if stats(rows) != data["summary"][mode]:
                raise ValueError((name, mode))
        result[name] = data["summary"]
    result["example"] = data["rows"]["auto"][0]["events"]
    stress = read("stress")
    result["stress"] = stress["summary"]
    for group, rows in stress["rows"].items():
        report = stress["summary"][group]
        for label in ("pred", "issued"):
            if sum(r[label] == r["truth"] for r in rows) != report[label]["correct"]:
                raise ValueError((group, label))
    result["held_back"] = [
        r for rows in stress["rows"].values() for r in rows if r["issued"] != r["truth"]
    ]
    path = Path(__file__).resolve().parents[2] / "research" / "streaming_results.json"
    path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )
    print(path)


if __name__ == "__main__":
    main()
