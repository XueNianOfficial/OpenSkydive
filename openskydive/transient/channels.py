"""Sensitivity test: require the error and separation bounds for each R/G/B plane.

The primary evaluator uses the aggregate of all channel values at each site.
Read local pixels a second time and derive the per-plane residuals independently.
"""

from collections import Counter
from hashlib import sha256

import cv2
import numpy as np

from ..paired.evidence import require
from ..relay import HEIGHT, WIDTH
from ..relay.desk import Scene, render
from .pixels import SIDE

N = SIDE * SIDE


def residuals(rgb, normal, centers):
    def crop(image, index):
        x, y = centers[index]
        r = SIDE // 2
        out = image[y - r : y + r, x - r : x + r]
        require(out.shape == (SIDE, SIDE, 3), "invalid diagnostic site")
        return out.astype(np.int32)

    return [
        [
            np.abs(crop(rgb, index) - crop(normal, index ^ state))
            .sum(axis=(0, 1))
            .tolist()
            for state in (0, 1)
        ]
        for index in (0, 1)
    ]


def read_channels(trials, folder):
    result = {}
    for row in trials:
        seed = row["seed"]
        if str(seed) in result:
            continue
        normal, buttons, _ = render(Scene(seed, tick=1))
        centers = [buttons[k] for k in "AB"]
        by_rgb = result[str(seed)] = {}
        for key in sorted(
            {f["rgb"] for r in trials if r["seed"] == seed for f in r["captures"]}
        ):
            require(
                len(key) == 64 and set(key) <= set("0123456789abcdef"),
                "unknown image identity",
            )
            bgr = cv2.imread(str(folder / "images" / (key + ".png")), cv2.IMREAD_COLOR)
            require(
                bgr is not None and bgr.shape == (HEIGHT, WIDTH, 3),
                "invalid original PNG",
            )
            rgb = np.ascontiguousarray(bgr[:, :, ::-1])
            require(sha256(rgb).hexdigest() == key, "wrong PNG for per-plane check")
            by_rgb[key] = residuals(rgb, normal, centers)
    return result


def adjudicate(errors):
    require(
        type(errors) is list
        and len(errors) == 2
        and all(
            type(site) is list
            and len(site) == 2
            and all(
                type(values) is list
                and len(values) == 3
                and all(type(n) is int and 0 <= n <= 255 * N for n in values)
                for values in site
            )
            for site in errors
        ),
        "invalid channel residuals",
    )
    for s in (0, 1):
        if all(
            site[s][k] <= 8 * N and site[1 - s][k] - site[s][k] >= 10 * N
            for site in errors
            for k in range(3)
        ):
            return s
    return None


def states(pixels, channels):
    require(
        type(channels) is dict and channels.keys() == pixels.keys(),
        "incomplete layout residuals",
    )
    output = {}
    for seed, entries in pixels.items():
        require(
            type(channels[seed]) is dict and channels[seed].keys() == entries.keys(),
            "incomplete image residuals",
        )
        output[seed] = {}
        for key, p in entries.items():
            values = channels[seed][key]
            state = adjudicate(values)
            require(
                [[sum(v) for v in site] for site in values] == p["site_l1_sums"]
                and (state is None or state == p["state"]),
                "channel residuals disagree with pooled evidence",
            )
            output[seed][key] = {**p, "state": state}
    return output


def sensitivity(rows, pixels, per_channel, primary, alternate):
    """Full denominators, separate unknowns and every discordant window."""
    different = {}
    for r in rows:
        run = r["run"]
        for a, b in zip(primary["events"][run], alternate["events"][run], strict=True):
            if a != b:
                different.setdefault(run, []).append(b)
    totals = Counter()
    for row in rows:
        seed = str(row["seed"])
        for c in row["captures"]:
            totals["captures"] += 1
            for name, source in (("pooled", pixels), ("per_channel", per_channel)):
                totals[name + "_unknown"] += int(
                    source[seed][c["rgb"]]["state"] is None
                )
    return {
        "formal": dict(totals),
        "unknown_including_warmup": sorted(
            k
            for values in per_channel.values()
            for k, v in values.items()
            if v["state"] is None
        ),
        "groups": {
            k: {f: g[f] for f in ("windows", "strict", "visible")}
            for k, g in alternate["groups"].items()
        },
        "decision": alternate["decision"],
        "pairs": alternate["pairs"],
        "different_windows": different,
    }
