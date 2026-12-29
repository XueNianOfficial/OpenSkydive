"""Target gain under synthetic illumination, occlusion and wrong correspondences.

The renderer owns all labels. read() takes two RGB arrays. summarize() scores
the recorded outputs. This module is an offline diagnostic with no actuator.
"""

import argparse
import gzip
import json
import math
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import product
from pathlib import Path

import numpy as np

from . import pair_gain

BASE = "7121b460dcebe65a34fd28969aba036617ee3a2e"
PROTOCOL = "806abdb7299d2e33b2b30b5514284342220894aa126856039d2e7507b622a938"
ESTIMATOR = "9a48fa3ecdced3b70b396cd6fd25ef104a9bf40307480e55ef385b7572356a15"
SEEDS = range(140000000, 140000016)
TEXTURES = ("repeat", "independent")
GAINS = (0.75, 1.0)
LIGHTS = ("uniform", "step", "ramp", "lateral", "isolated")
COVERS = ("clear", "ring_half", "ring_black", "target_half", "target_full")
ARMS = ("full", "ring", "bands", "plus", "minus", "shuffle")
CENTER = (128, 160)
XS = np.arange(0, 256, 8)
YS = np.arange(0, 320, 8)
U, V = XS + 4 - CENTER[0], YS + 4 - CENTER[1]
DIST = np.maximum(np.abs(U)[None, :], np.abs(V)[:, None])
TARGET = DIST < 48
RING = (~TARGET) & (DIST < 80)
SHAPE = (len(YS), len(XS), 3)


def reference(seed, texture):
    """Four 64-pixel strips, with shared or independent signed patterns."""
    rng = np.random.Generator(np.random.PCG64(seed))
    strips = rng.integers(-3, 4, size=(4, 40, 8, 3), dtype=np.int16)
    if texture == "repeat":
        strips[1:] = strips[:1]
    elif texture != "independent":
        raise ValueError("unknown texture")
    strips *= np.array([16, 20, 25, 31], dtype=np.int16)[:, None, None, None]
    rgb = (128 + np.concatenate(strips, axis=1)).astype(np.uint8)
    rgb[TARGET] = np.tile([64, 192], 72)[:, None]
    return rgb


def render(prior, gain, enabled, light, cover):
    """Apply the specified lighting to the scene, then the cover to its pixels."""
    if gain not in GAINS or type(enabled) is not bool:
        raise ValueError("unknown gain or state")
    if light == "uniform":
        field = np.full(DIST.shape, gain)
    elif light == "step":
        field = np.where(DIST < 80, gain, 1.75 - gain)
    elif light == "ramp":
        field = gain + (1.75 - 2 * gain) * np.clip((DIST - 48) / 64, 0, 1)
    elif light == "lateral":
        field = gain + 0.2 * np.sign(U)[None, :] * np.clip((abs(U) - 48) / 80, 0, 1)
    elif light == "isolated":
        field = np.where(TARGET, gain, 1.0)
    else:
        raise ValueError("unknown illumination")
    contrast = prior.astype(np.float64) - 128
    if not enabled:
        contrast[TARGET] *= 0.75
    current = np.clip(np.rint(128 + contrast * field[..., None]), 0, 255).astype(
        np.uint8
    )
    if cover == "ring_half":
        current[RING & (U < 0)] = 128
    elif cover == "ring_black":
        current[RING] = 0
    elif cover == "target_half":
        current[TARGET & (U < 0)] = 128
    elif cover == "target_full":
        current[TARGET] = 128
    elif cover != "clear":
        raise ValueError("unknown cover")
    return current


def _colors(pixels):
    """Sorted 24-bit colors preserve RGB triples and their multiplicity."""
    channels = pixels.reshape(-1, 3).astype(np.uint32)
    return np.sort((channels[:, 0] << 16) | (channels[:, 1] << 8) | channels[:, 2])


def views(prior, current):
    """The permutations move existing samples only, keeping target pixels out."""
    yield "full", prior, current, YS, XS
    rows, cols = abs(V) < 80, abs(U) < 80
    near = np.ix_(rows, cols)
    yield "ring", prior[near], current[near], YS[rows], XS[cols]

    keep = abs(V) >= 48
    p, q, ys = prior[keep], current[keep], YS[keep]
    yield "bands", p, q, ys, XS
    colors = _colors(q)
    flat = q.reshape(-1, 3)
    for arm, donor in (
        ("plus", np.roll(q, -8, axis=1)),
        ("minus", np.roll(q, 8, axis=1)),
        ("shuffle", np.roll(flat, len(flat) // 2 + 1, axis=0).reshape(q.shape)),
    ):
        if not np.array_equal(colors, _colors(donor)):
            raise ValueError("permutation changed the observed colors")
        yield arm, p, donor, ys, XS


def backup(prior, current, ys, xs):
    """Use a separate span diagnostic only when the edge estimator abstains."""
    outside = (abs(ys + 4 - CENTER[1]) >= 48)[:, None] | (
        abs(xs + 4 - CENTER[0]) >= 48
    )[None, :]

    def span(rgb):
        low, high = np.percentile(rgb[outside], (5, 95), method="linear")
        return high - low

    old, new = span(prior), span(current)
    if old <= 0 or new <= 0:
        return None
    return float(np.clip(new / old, 0.5, 2.0))


def _contrast(rgb):
    pairs = rgb[TARGET].reshape(12, 6, 2, 3).astype(np.int16)
    return float(np.median(np.abs(pairs[:, :, 1] - pairs[:, :, 0])))


def decision(ratio, estimate):
    if ratio is None or estimate is None:
        return None
    return ratio / estimate >= 0.875


def read(prior, current):
    """Infer from the two observed arrays only. No label-dependent routing."""
    if any(
        not isinstance(a, np.ndarray) or a.dtype != np.uint8 or a.shape != SHAPE
        for a in (prior, current)
    ):
        raise ValueError("expected two 40 × 32 RGB byte grids")
    old, new = _contrast(prior), _contrast(current)
    ratio = new / old if old > 0 and new > 0 else None
    estimates = {}
    for arm, p, q, ys, xs in views(prior, current):
        gain, n = pair_gain.estimate(p, q, ys, xs, CENTER)
        span = backup(p, q, ys, xs) if gain is None else None
        estimates[arm] = {
            "gain": gain,
            "edges": n,
            "backup": span,
            "strict": decision(ratio, gain),
            "with_backup": decision(ratio, span if gain is None else gain),
        }
    return {"ratio": ratio, "arms": estimates}


def cases():
    return product(SEEDS, TEXTURES, GAINS, (False, True), LIGHTS, COVERS)


def observe():
    rows = []
    for seed, texture in product(SEEDS, TEXTURES):
        prior = reference(seed, texture)
        for g, enabled, light, cover in product(GAINS, (False, True), LIGHTS, COVERS):
            current = render(prior, g, enabled, light, cover)
            outputs = read(prior, current)
            rows.append(
                {
                    "key": [seed, texture, g, enabled, light, cover],
                    "rgb": sha256(prior.tobytes() + current.tobytes()).hexdigest(),
                    **outputs,
                }
            )
    return rows


def _score(observations):
    errors = []
    good = 0
    counts = {"correct": 0, "false_enable": 0, "false_disable": 0, "abstain": 0}
    for g, enabled, estimate, bit in observations:
        if estimate is not None:
            errors.append(abs(g - estimate))
            # 0.80 is on the boundary for 0.75. Subtraction rounds it above 0.05.
            good += int(g - 0.05 <= estimate <= g + 0.05)
        if bit is None:
            counts["abstain"] += 1
        elif bit == enabled:
            counts["correct"] += 1
        else:
            counts["false_enable" if bit else "false_disable"] += 1
    total = sum(counts.values())
    return {
        "total": total,
        "gain_returned": len(errors),
        "gain_within": good,
        "gain_wrong": len(errors) - good,
        "gain_missing": total - len(errors),
        "mae_returned": math.fsum(errors) / len(errors) if errors else None,
        **counts,
    }


def scores(rows):
    """Separate the strict path, only the fallback attempts, and their union."""
    results = {}
    for arm in ARMS:
        strict, attempts, combined = [], [], []
        for row in rows:
            g, enabled = row["key"][2:4]
            r = row["arms"][arm]
            strict.append((g, enabled, r["gain"], r["strict"]))
            if r["gain"] is None:
                attempts.append((g, enabled, r["backup"], r["with_backup"]))
                combined.append(attempts[-1])
            else:
                combined.append(strict[-1])
        results[arm] = {
            "strict": _score(strict),
            "backup_only": _score(attempts),
            "with_backup": _score(combined),
        }
    return results


def _check(row, key):
    if encode(row["key"]) != encode(key) or set(row["arms"]) != set(ARMS):
        raise ValueError("missing or reordered observation")
    ratio = row["ratio"]
    if ratio is not None and (type(ratio) is not float or not 0 < ratio <= 255):
        raise ValueError("invalid measured contrast")
    for r in row["arms"].values():
        gain, edges, span = r["gain"], r["edges"], r["backup"]
        if type(edges) is not int or edges < 0:
            raise ValueError("invalid support count")
        if gain is not None and (
            type(gain) is not float
            or not 0.5 <= gain <= 2
            or edges < 24
            or span is not None
        ):
            raise ValueError("inconsistent edge record")
        if span is not None and (type(span) is not float or not 0.5 <= span <= 2):
            raise ValueError("invalid span backup")
        if r["strict"] is not decision(ratio, gain):
            raise ValueError("inconsistent strict decision")
        if r["with_backup"] is not decision(ratio, span if gain is None else gain):
            raise ValueError("inconsistent backed decision")


def _twins(pairs):
    """Same inputs, opposite labels. Count predictions once per pair."""
    labels = {None: "abstain", False: "disabled", True: "enabled"}
    outcomes = {arm: {"strict": Counter(), "with_backup": Counter()} for arm in ARMS}
    for key in product(SEEDS, TEXTURES, COVERS):
        first, second = pairs[key]
        if any(first[k] != second[k] for k in ("rgb", "ratio", "arms")):
            raise ValueError("isolated twin mismatch")
        for arm, paths in outcomes.items():
            for path, c in paths.items():
                c[labels[first["arms"][arm][path]]] += 1
    return {"pairs": len(pairs), "predictions": outcomes}


def gates(groups, primary, hidden):
    repeat = groups["repeat/uniform/clear"]
    correspondence = {
        "bands": 100 * repeat["bands"]["strict"]["gain_within"] >= 99 * 64
    }
    for arm in ("plus", "minus"):
        correspondence[arm] = 100 * repeat[arm]["strict"]["gain_wrong"] >= 90 * 64
    support = {}
    for texture, diag in primary.items():
        full, ring = (diag[arm]["strict"] for arm in ("full", "ring"))
        clear = groups[f"{texture}/uniform/clear"]
        support[texture] = {
            "uniform": all(
                clear[arm]["strict"]["gain_within"]
                == clear[arm]["strict"]["correct"]
                == 64
                for arm in ("full", "ring")
            ),
            "more_accurate_gains": ring["gain_within"] > full["gain_within"],
            "retains_correct": 100 * ring["correct"] >= 99 * full["correct"],
            "no_extra_false_enables": ring["false_enable"] <= full["false_enable"],
        }
    hidden_ok = all(
        hidden[arm][path]["abstain"] == 640
        for arm in ARMS
        for path in ("strict", "with_backup")
    )
    return {
        "correspondence": correspondence,
        "support": support,
        "target_full": hidden_ok,
    }


def summarize(rows):
    strata, visible, pairs = defaultdict(list), defaultdict(list), defaultdict(list)
    hidden = []
    for key, row in zip(cases(), rows, strict=True):
        _check(row, key)
        seed, texture, g, enabled, light, cover = key
        strata[f"{texture}/{light}/{cover}"].append(row)
        if cover == "target_full":
            hidden.append(row)
        elif light != "isolated":
            visible[texture].append(row)
        if light == "isolated" and (g, enabled) in ((0.75, True), (1.0, False)):
            pairs[seed, texture, cover].append(row)
    groups = {k: scores(v) for k, v in strata.items()}
    primary = {k: scores(v) for k, v in visible.items()}
    covered = scores(hidden)
    return {
        "groups": groups,
        "primary": primary,
        "target_full": covered,
        "isolated_twins": _twins(pairs),
        "gates": gates(groups, primary, covered),
    }


def encode(value):
    return json.dumps(
        value, allow_nan=False, sort_keys=True, separators=(",", ":")
    ).encode()


def run():
    protocol = (
        Path(__file__).resolve().parents[2] / "research/FLOW_GAIN_CONTROLS_PROTOCOL.md"
    )
    for path, pin in ((protocol, PROTOCOL), (Path(pair_gain.__file__), ESTIMATOR)):
        if sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != pin:
            raise ValueError(f"changed {path.name}")
    rows = observe()
    return {
        "schema": 1,
        "base": BASE,
        "protocol_sha256": PROTOCOL,
        "estimator_sha256": ESTIMATOR,
        "key": ["seed", "texture", "target_gain", "enabled", "light", "cover"],
        "rows": rows,
        **summarize(rows),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--output", type=Path)
    action.add_argument("--verify", type=Path)
    args = parser.parse_args()
    report = run()
    raw = encode(report)
    if args.output:
        with args.output.open("xb") as f:
            f.write(gzip.compress(raw, mtime=0))
    elif gzip.decompress(args.verify.read_bytes()) != raw:
        raise ValueError("gain controls replay mismatch")
    print(
        "observations",
        len(report["rows"]),
        "uncompressed SHA256",
        sha256(raw).hexdigest(),
    )
    print(json.dumps(report["gates"], sort_keys=True))
    for texture in TEXTURES:
        for arm in ("full", "ring"):
            print(texture, arm, report["primary"][texture][arm]["strict"])


if __name__ == "__main__":
    main()
