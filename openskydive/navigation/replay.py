"""Build one offline comparison page from the public language-only archive."""

import argparse
import json
from pathlib import Path

from ..duplex import APP_NAMES
from ..paired.evidence import require, run_path
from . import ARMS
from .archive import archived


def review(name):
    meta, rows, report = archived(name)
    panels = {}
    for cohort, group in report.items():
        cases = {}
        for r in rows:
            if r["cohort"] != cohort:
                continue
            key, arm = r["id"], r["arm"]
            d = group[arm]["cases"][key]
            case = cases.setdefault(
                key,
                {
                    **r["request"],
                    "expected": d["expected"],
                    "label": d["label"],
                    "rows": {},
                },
            )
            case["rows"][arm] = {**r, **d}
        require(
            all(set(case["rows"]) == set(ARMS) for case in cases.values()),
            "missing comparison",
        )
        panels[cohort] = {
            "cases": dict(sorted(cases.items())),
            "arms": {
                a: {k: v for k, v in x.items() if k != "cases"}
                for a, x in group.items()
            },
        }
    return {
        "name": name,
        "apps": APP_NAMES,
        "cohorts": panels,
        "warmups": meta["warmups"],
    }


def document(data):
    template = Path(__file__).with_name("viewer.html").read_text(encoding="utf8")
    text = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    require(template.count("__NAVIGATION_EVIDENCE__") == 1, "missing data location")
    return template.replace("__NAVIGATION_EVIDENCE__", text.replace("<", "\\u003c"))


def build(name):
    data = review(name)
    folder = run_path(name)
    folder.mkdir(exist_ok=True, parents=True)
    page = folder / "index.html"
    content = document(data)
    if page.exists() and page.read_text(encoding="utf8") == content:
        return page
    with page.open("x", encoding="utf8", newline="\n") as f:
        f.write(content)
    return page


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("id")
    print(build(parser.parse_args().id))
