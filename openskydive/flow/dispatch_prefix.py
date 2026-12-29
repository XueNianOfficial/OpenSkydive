"""Post-hoc observability of lost correct refresh8 decisions on new windows."""

import argparse
import gzip
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

PIN = "b02e1632c2bab6caf5f166833e81ac2db8ac1dbcbdeb9a4f5aecf2bcb7fb062f"
PAIRS = {"bounce": "move", "blink": "disable", "return": "hide"}


def reason(row, plan):
    """Keep the entire prior history, changing only this return to permanent.

    The renderer clears the preceding effect at each pop, so substituting
    only the current slot's image suffix preserves earlier observations.
    """
    origin = row["pop"]
    slot = row["slot"]
    scene = row["scene"]
    if scene not in PAIRS:
        raise ValueError("lost correct dispatch outside a transient intervention")
    due = origin + row["arms"]["refresh8"]["scheduled_ms"]
    restored = origin + sum(plan["effects"][slot])
    if not origin < restored <= due < row["stop"]:
        raise ValueError("return did not precede dispatch")
    captures = plan["timing"]["captures"]
    first = next(i for i, c in enumerate(captures) if c[0] >= origin)
    sampled = supplied = False
    for i, (start, fast, slow) in enumerate(captures):
        if start < origin or start > due:
            continue
        different = plan["images"][scene][i] != plan["images"][PAIRS[scene]][i]
        if different != (start >= restored):
            raise ValueError("unexpected contrast in the replacement prefix")
        if not different:
            continue
        sampled = True
        if row["loss"] and first == i:
            continue
        supplied = True
        if start + fast <= due or (slow is not None and start + slow <= due):
            return "distinguishable"
    if supplied:
        return "in_flight"
    return "dropped" if sampled else "no_capture"


def diagnose(data):
    plans = {
        (p["layout"]["split"], p["layout"]["index"]): p
        for p in data["design"]
        if p["split"] == "new"
    }
    counts = Counter()
    for row in data["windows"]:
        if row["split"] != "new" or row["scene"] == "twin":
            continue
        base = row["arms"]["lock8"]
        revised = row["arms"]["refresh8"]
        if base["outcome"] == "right" and revised["outcome"] != "right":
            plan = plans[row["cadence"], row["index"]]
            label = reason(row, plan)
            counts[row["scene"], revised["outcome"], label] += 1
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "archive",
        type=Path,
        nargs="?",
        default=Path("research/flow/dispatch_study.json.gz"),
    )
    args = parser.parse_args()
    data = gzip.decompress(args.archive.read_bytes())
    if sha256(data).hexdigest() != PIN:
        raise ValueError("unrecognized archive")
    tally = diagnose(json.loads(data))
    for key, count in sorted(tally.items()):
        print(*key, count)
    print("Lost correct", tally.total())


if __name__ == "__main__":
    main()
