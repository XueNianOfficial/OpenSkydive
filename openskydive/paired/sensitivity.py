"""Remove entire paired blocks touched by a board pressure sample, after scoring."""

import argparse

from .archive import ARCHIVE, archived
from .audit import paired
from .evidence import load, require, write
from .hardware import Board


def sensitivity(rows, contrasts):
    exposed = {}
    blocks = set()
    for row in rows:
        # The preceding sample is useful for short requests with no interior sample.
        flags = [p for p in row["timings"]["board"] if Board.under_pressure(p)]
        if flags:
            exposed[row["run"]] = flags
            blocks.add((row["round"], row["case"]))
    clean = [r for r in rows if (r["round"], r["case"]) not in blocks]
    return {
        "trials": len(rows),
        "pressure_samples": exposed,
        "excluded_blocks": [list(x) for x in sorted(blocks)],
        "retained": len(clean),
        "completed_pairs": {
            contrast: {
                key: paired(clean, *contrast.split("_minus_"), key, both_succeeded=True)
                for key in ("first_action_ms", "e2e_ms", "revision_to_new_action_ms")
            }
            for contrast in contrasts
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ids", nargs="+")
    for name in p.parse_args().ids:
        _, rows, summary = archived(name)
        result = sensitivity(rows, summary["paired_all"])
        path = ARCHIVE / f"{name}-pressure.json"
        if path.exists():
            require(load(path) == result, "pressure sensitivity changed")
        else:
            write(path, result)
        print(
            name,
            result["retained"],
            "of",
            len(rows),
            "retained",
            result["excluded_blocks"],
        )
