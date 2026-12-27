"""Optional host-only diagnostics on the two areas of the recorded Relay screen.

Use the same split at row 496 as in effect01. No cropped model calls, counterfactual
actions or reclassification. Report unverified requests separately.
"""

from collections import Counter
from struct import pack, unpack

from ..paired.evidence import require
from . import archive, collect, local

ROW = 960 * 3
SPLIT = 496
SITES = 18 * 30
VALUES = SITES * 30


def changes(a, b):
    """Compare all FP32 bits, including signed zero. Each class has 540 sites."""
    require(len(a) == len(b) == 4 * VALUES, "unexpected grid dimensions")
    ai, bi = (unpack(f"<{VALUES}I", raw) for raw in (a, b))
    sites = {i for i, (x, y) in enumerate(zip(ai, bi, strict=True)) if x != y}
    af, bf = (unpack(f"<{VALUES}f", raw) for raw in (a, b))
    return (
        len(sites),
        frozenset(i % SITES for i in sites),
        max((abs(af[i] - bf[i]) for i in sites), default=0.0),
    )


def delta(a, b):
    """Read only frames that the primary byte and FP64 checks have already bound."""
    left, right = (local.read(collect.FOLDER, "rgb", f["rgb"]) for f in (a, b))
    require(len(left) == len(right) == ROW * 576, "unexpected RGB length")
    cut = SPLIT * ROW
    top = left[:cut] != right[:cut]
    bottom = left[cut:] != right[cut:]
    require((top or bottom) == (a["rgb"] != b["rgb"]), "conflicting regions")
    total, sites, peak = changes(
        *(local.read(collect.FOLDER, "grid", f["grid"]) for f in (a, b))
    )
    require(bool(total) == (a["grid"] != b["grid"]), "conflicting FP32 differences")
    return top, bottom, total, sites, peak


def inspect(rows, labels):
    """Include both B→V comparisons and the V₁→B₂ interval with no intervening action."""
    seen = {}
    table = {}
    detail = []
    for row, item in zip(rows, labels, strict=True):
        spec = row["spec"]
        require(all(item[k] == v for k, v in spec.items()), "unmatched labels")
        pairs = [
            (q["B"], q["V"], q["effect"], tag)
            for q, tag in zip(row["requests"], item["requests"], strict=True)
        ]
        pairs.append((row["requests"][0]["V"], row["requests"][1]["B"], None, None))
        for a, b, call, tag in pairs:
            key = tuple(f[k] for f in (a, b) for k in ("rgb", "grid"))
            if key not in seen:
                seen[key] = delta(a, b)
            top, bottom, items, sites, peak = seen[key]
            pooled = (
                pack("<29f", *a["scores"]) != pack("<29f", *b["scores"])
                or a["cells"] != b["cells"]
            )
            winners = len(sites.intersection([*a["cells"], *b["cells"]]))
            require(not pooled or winners > 0, "pool changed outside all winning sites")
            changed = None
            if call:
                vec = pack("<15f", *call["features"])
                changed = vec[:24] != vec[24:48]
                require(not changed or pooled, "changed input on equal scores")
            location = (
                "upper_and_lower"
                if top and bottom
                else "upper"
                if top
                else "lower"
                if bottom
                else "neither"
            )
            group = (
                "middle"
                if tag is None
                else "/".join(
                    [
                        tag["category"],
                        "ready" if tag["ready_before"] else "other",
                        "complete" if tag["complete"] else "incomplete",
                    ]
                )
            )
            bucket = table.setdefault(spec["goal"] + "/" + group, Counter())
            bucket.update(
                {
                    "n": 1,
                    location: 1,
                    "grid_changed": int(bool(items)),
                    "winner_site_touched": int(bool(winners)),
                    "pooled_changed": int(pooled),
                    "effect_called": int(call is not None),
                    "features_changed": int(bool(changed)),
                    "accepted": int(call is not None and call["verdict"] == "accept"),
                }
            )
            detail.append(
                {
                    "episode": spec["episode"],
                    "seq": [a["seq"], b["seq"]],
                    "group": group,
                    "region": location,
                    "changed_grid_values": items,
                    "changed_sites": len(sites),
                    "changed_rows": sorted({i // 30 for i in sites}),
                    "max_abs": peak,
                    "changed_winning_sites": winners,
                    "changed_pool": pooled,
                    "changed_features": changed,
                }
            )
    return {
        "split": SPLIT,
        "distinct_pairs": len(seen),
        "summary": dict(sorted(table.items())),
        "pairs": detail,
    }


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", nargs="?", type=Path, default=archive.ARCHIVE)
    args = cli.parse_args()
    archive.ARCHIVE = args.source
    _, rows, stats = archive.study()
    print(json.dumps(inspect(rows, stats["episodes"]), allow_nan=False, indent=2))
