"""Make standalone HTML token-by-token comparisons from portable text archives."""

import argparse
import json
from pathlib import Path

from ..paired.evidence import require, run_path
from .archive import verify_portable


def replay(name):
    meta, rows, result = verify_portable(name)
    data = {
        "name": name,
        "rows": rows,
        "arms": result,
        "interrupts": meta["interrupts"],
        "startup": meta["startup"]["construction"],
    }
    text = Path(__file__).with_name("tokens.html").read_text(encoding="utf8")
    require(text.count("/*DATA*/") == 1, "missing payload")
    document = text.replace(
        "/*DATA*/",
        json.dumps(
            data, ensure_ascii=False, allow_nan=False, separators=(",", ":")
        ).replace("<", r"\u003c"),
    )
    folder = run_path(name)
    folder.mkdir(exist_ok=True, parents=True)
    target = folder / "tokens.html"
    target.write_text(document, encoding="utf8", newline="\n")
    print(name, len(rows), target)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ids", nargs="+")
    for name in p.parse_args().ids:
        replay(name)
