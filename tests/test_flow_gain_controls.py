"""Independent scalar controls for the synthetic gain study.

Pytest checks a representative subset against scalar edge arithmetic.
Executing this module directly checks every archived input and output.
"""

import gzip
import json
from collections import Counter, defaultdict
from decimal import Decimal
from functools import lru_cache
from hashlib import sha256
from itertools import product
from pathlib import Path
from statistics import median

import numpy as np
import pytest

from openskydive.flow import gain_controls as study

PATH = Path(__file__).resolve().parents[1] / "research/flow/gain_controls.json.gz"
PIN = "8de7f6758578085f7281fc51e2be3953389aaec42bbaa6eb3cef2225924d6125"


@lru_cache(None)
def archive():
    raw = gzip.decompress(PATH.read_bytes())
    assert sha256(raw).hexdigest() == PIN
    return json.loads(raw)


@lru_cache(None)
def _draws(seed):
    return (
        np.random.Generator(np.random.PCG64(seed))
        .integers(-3, 4, (4, 40, 8, 3), dtype=np.int16)
        .tolist()
    )


def pixels(seed, texture, gain, enabled, light, cover):
    """Rebuild bytes one site at a time using independent integer grid indices."""
    draws = _draws(seed)
    before, after = [], []
    for y, x in product(range(40), range(32)):
        strip = x // 8 if texture == "independent" else 0
        level = (16, 20, 25, 31)[x // 8]
        d = max(abs(8 * x - 124), abs(8 * y - 156))
        target = d < 48
        if target:
            old = [192 if x % 2 else 64] * 3
        else:
            old = [128 + level * c for c in draws[strip][y][x % 8]]
        g = gain
        if light == "step" and d >= 80:
            g = 1.75 - gain
        if light == "ramp":
            g += (1.75 - 2 * gain) * min(64, max(0, d - 48)) / 64
        if light == "lateral":
            g += (0.2 if x >= 16 else -0.2) * (max(0, abs(8 * x - 124) - 48) / 80)
        if light == "isolated" and not target:
            g = 1.0
        if target and not enabled:
            g *= 0.75
        current = [round(128 + g * (c - 128)) for c in old]
        if target and (cover == "target_full" or cover == "target_half" and x < 16):
            current = [128] * 3
        if 48 <= d < 80:
            if cover == "ring_black":
                current = [0] * 3
            if cover == "ring_half" and x < 16:
                current = [128] * 3
        before.append(old)
        after.append(current)
    return before, after


@lru_cache(None)
def _plan(arm):
    """Map each visible reference index to its actual donor, then find edges."""
    sites = {}
    bands = [i for i in range(1280) if not 14 <= i // 32 < 26]
    for i in range(1280):
        y, x = divmod(i, 32)
        if 10 <= x < 22 and 14 <= y < 26:
            continue
        if arm == "ring" and not (6 <= x < 26 and 10 <= y < 30):
            continue
        if arm in ("bands", "plus", "minus", "shuffle") and i not in bands:
            continue
        if arm in ("plus", "minus"):
            sites[i] = 32 * y + (x + (8 if arm == "plus" else -8)) % 32
        elif arm == "shuffle":
            sites[i] = bands[(bands.index(i) - 449) % 896]
        else:
            sites[i] = i
    links = []
    for i, donor in sites.items():
        y, x = divmod(i, 32)
        for step, axis in ((1, x), (32, y)):
            if axis % 8 != 7 and i + step in sites:
                links.append((i, i + step, donor, sites[i + step]))
    return sites, links


def _span100(image, indices):
    # Linear p95 minus p5, on a scale of 100 with no rounding.
    values = sorted(v for i in indices for v in image[i])

    def percentile(q):
        j, w = divmod(q * (len(values) - 1), 100)
        return (100 - w) * values[j] + w * values[j + 1]

    return percentile(95) - percentile(5)


def scalar(arm, p, q):
    sites, links = _plan(arm)
    slopes = []
    for a, b, u, v in links:
        ratios = []
        for k in range(3):
            dx = p[b][k] - p[a][k]
            if abs(dx) >= 32 and 1 <= q[u][k] <= 254 and 1 <= q[v][k] <= 254:
                ratios.append((q[v][k] - q[u][k]) / dx)
        if ratios:
            slopes.append(median(ratios))
    n = len(slopes)
    if n >= 24:
        g = median(slopes)
        mad = median(abs(v - g) for v in slopes)
        if 0.5 <= g <= 2 and mad <= g * 0.1 + 1e-12:
            return n, g, None
    old, new = _span100(p, sites.keys()), _span100(q, sites.values())
    return n, None, min(2, max(0.5, new / old)) if old and new else None


def check_row(row):
    p, q = pixels(*row["key"])
    raw = bytes(c for image in (p, q) for site in image for c in site)
    assert sha256(raw).hexdigest() == row["rgb"], row["key"]

    def contrast(rgb):
        return median(
            abs(rgb[i][k] - rgb[i + 1][k])
            for y in range(14, 26)
            for i in range(32 * y + 10, 32 * y + 22, 2)
            for k in range(3)
        )

    ratio = contrast(q) / contrast(p) or None
    assert row["ratio"] == ratio
    for arm, out in row["arms"].items():
        n, g, backup = scalar(arm, p, q)
        assert (n, g) == (out["edges"], out["gain"]), (row["key"], arm)
        if backup is None:
            assert out["backup"] is None
        else:
            assert abs(out["backup"] - backup) < 1e-12
        for key, estimate in (("strict", g), ("with_backup", g or backup)):
            expected = None if not ratio or not estimate else ratio >= 0.875 * estimate
            assert out[key] is expected, (row["key"], arm, key)


@pytest.mark.parametrize(
    "index", [0, 6, 12, 18, 24, 175, 181, 187, 193, 199, 2350, 3199]
)
def test_scalar_controls(index):
    check_row(archive()["rows"][index])


def test_grid_and_counts():
    report = archive()
    keys = product(
        range(140000000, 140000016),
        ("repeat", "independent"),
        (0.75, 1.0),
        (False, True),
        ("uniform", "step", "ramp", "lateral", "isolated"),
        ("clear", "ring_half", "ring_black", "target_half", "target_full"),
    )
    arms = {"full", "ring", "bands", "plus", "minus", "shuffle"}
    for key, row in zip(keys, report["rows"], strict=True):
        assert list(key) == row["key"]
        assert set(row["arms"]) == arms
    assert len({row["rgb"] for row in report["rows"]}) == 2336
    assert len(report["groups"]) == 50
    for arms in report["groups"].values():
        for paths in arms.values():
            assert paths["strict"]["total"] == paths["with_backup"]["total"] == 64
            assert paths["backup_only"]["total"] == paths["strict"]["gain_missing"]
            for c in paths.values():
                assert c["gain_within"] + c["gain_wrong"] == c["gain_returned"]
                assert c["gain_returned"] + c["gain_missing"] == c["total"]
                fields = ("correct", "false_enable", "false_disable", "abstain")
                assert sum(c[k] for k in fields) == c["total"]
    rebuilt = study.summarize(report["rows"])
    assert all(study.encode(report[k]) == study.encode(v) for k, v in rebuilt.items())


def test_independent_counts_and_errors():
    report = archive()
    subsets = defaultdict(list)
    for row in report["rows"]:
        _, texture, _, _, light, cover = row["key"]
        subsets["groups", f"{texture}/{light}/{cover}"].append(row)
        if cover == "target_full":
            subsets["target_full", None].append(row)
        elif light != "isolated":
            subsets["primary", texture].append(row)
    assert len(subsets) == 53
    for (split, group), rows in subsets.items():
        result = report[split] if group is None else report[split][group]
        for arm, paths in result.items():
            for path, expected in paths.items():
                bits, errors = Counter(), []
                for row in rows:
                    g, enabled = row["key"][2:4]
                    read = row["arms"][arm]
                    if path == "backup_only" and read["gain"] is not None:
                        continue
                    estimate = read["gain"]
                    if path != "strict" and estimate is None:
                        estimate = read["backup"]
                    if estimate is not None:
                        errors.append(abs(Decimal(str(estimate)) - Decimal(str(g))))
                    if estimate is None or row["ratio"] is None:
                        bits["abstain"] += 1
                    elif (row["ratio"] >= 0.875 * estimate) == enabled:
                        bits["correct"] += 1
                    else:
                        bits["false_disable" if enabled else "false_enable"] += 1
                assert bits.total() == expected["total"]
                for key in ("correct", "abstain", "false_enable", "false_disable"):
                    assert bits[key] == expected[key]
                assert len(errors) == expected["gain_returned"]
                bad = sum(e > Decimal("0.05") for e in errors)
                assert bad == expected["gain_wrong"]
                assert len(errors) - bad == expected["gain_within"]
                if errors:
                    mae = float(sum(errors) / len(errors))
                    assert abs(mae - expected["mae_returned"]) < 1e-12
                else:
                    assert expected["mae_returned"] is None


def test_scrambling_is_only_a_permutation_and_excludes_the_target():
    p = study.reference(140000005, "repeat")
    q = study.render(p, 0.75, True, "ramp", "ring_half")
    selections = list(study.views(p, q))
    counts = Counter(map(tuple, selections[2][2].reshape(-1, 3)))
    for name, before, after, ys, xs in selections[2:]:
        sites, _ = _plan(name)
        assert sum(counts.values()) == len(sites) == 896
        assert not set(ys) & set(range(112, 208, 8))
        assert Counter(map(tuple, after.reshape(-1, 3))) == counts
        np.testing.assert_array_equal(before, selections[2][1])
        expected = q.reshape(-1, 3)[list(sites.values())]
        np.testing.assert_array_equal(after.reshape(-1, 3), expected)


def test_only_two_arrays_reach_inference(monkeypatch):
    p = study.reference(140000004, "independent")
    q = study.render(p, 1.0, True, "lateral", "ring_half")
    p.flags.writeable = q.flags.writeable = False
    expected = study.read(p, q)
    for attr in (
        "reference",
        "render",
        "summarize",
        "LIGHTS",
        "GAINS",
        "COVERS",
        "TEXTURES",
    ):
        monkeypatch.setattr(study, attr, None)
    assert study.read(p, q) == expected
    for bad in (p[:, :-1], p.astype(float), None):
        with pytest.raises(ValueError):
            study.read(bad, q)


@pytest.mark.parametrize("texture", study.TEXTURES)
def test_target_contrast_never_enters_edge_or_backup_gains(texture):
    p = study.reference(140000011, texture)
    q = study.render(p, 0.75, True, "ramp", "ring_half")
    first = study.read(p, q)
    p[14:26, 10:22] = 255
    q[14:26, 10:22] = 0
    second = study.read(p, q)
    assert first["ratio"] == 0.75 and second["ratio"] is None
    for arm in study.ARMS:
        for key in ("gain", "edges", "backup"):
            assert first["arms"][arm][key] == second["arms"][arm][key]
        assert second["arms"][arm]["with_backup"] is None


def test_contrast_and_gain_tolerance_inclusive_boundaries():
    assert study.decision(0.875, 1.0)
    assert not study.decision(0.87499, 1.0)
    assert study.decision(None, 1.0) is study.decision(1.0, None) is None
    c = study._score((0.75, True, g, True) for g in (0.70, 0.80, 0.69999, 0.80001))
    assert c["gain_within"] == c["gain_wrong"] == 2


def test_span_backup_clips_and_abstains_on_one_flat_grid():
    lo = np.zeros(study.SHAPE, dtype=np.uint8)
    lo[:, ::2] = 32
    hi = lo * 4
    flat = np.full_like(lo, 128)
    axes = (study.YS, study.XS)
    assert study.backup(lo, hi, *axes) == 2.0
    assert study.backup(hi, lo, *axes) == 0.5
    assert study.backup(flat, hi, *axes) is study.backup(lo, flat, *axes) is None


def test_valid_but_wrong_slopes_survive_the_original_checks():
    report = archive()
    repeat = report["groups"]["repeat/uniform/clear"]
    other = report["groups"]["independent/uniform/clear"]
    assert repeat["bands"]["strict"]["gain_within"] == 64
    for arm, error in (("plus", "false_disable"), ("minus", "false_enable")):
        assert repeat[arm]["strict"]["gain_wrong"] == 64
        assert repeat[arm]["strict"][error] == 32
        assert repeat[arm]["backup_only"]["total"] == 0
        assert other[arm]["strict"]["gain_missing"] == 64
    for texture in (repeat, other):
        assert texture["shuffle"]["strict"]["abstain"] == 64
        assert texture["shuffle"]["backup_only"]["correct"] == 64
    counts = []
    for row in report["rows"]:
        if row["key"][1] != "repeat" or row["key"][4:] != ["uniform", "clear"]:
            continue
        arms = row["arms"]
        n = arms["bands"]["edges"]
        assert all(arms[a]["edges"] == n for a in ("plus", "minus", "shuffle"))
        counts.append(n)
    assert (len(counts), min(counts), max(counts)) == (64, 1444, 1508)


def test_support_failure_and_cover_are_retained():
    report = archive()
    for texture in study.TEXTURES:
        diag = report["primary"][texture]
        assert (
            diag["ring"]["strict"]["gain_within"]
            > diag["full"]["strict"]["gain_within"]
        )
        assert (
            diag["ring"]["strict"]["correct"] < 0.99 * diag["full"]["strict"]["correct"]
        )
        assert not report["gates"]["support"][texture]["retains_correct"]
        assert diag["ring"]["backup_only"]["gain_missing"] == 256
    for paths in report["target_full"].values():
        assert paths["strict"]["abstain"] == paths["with_backup"]["abstain"] == 640
    assert report["target_full"]["full"]["strict"]["gain_returned"] == 640


@pytest.mark.parametrize(
    ("texture", "kept", "lost", "rescued"),
    [("repeat", 400, 240, 84), ("independent", 384, 256, 80)],
)
def test_paired_retention(texture, kept, lost, rescued):
    jointly_right = to_abstention = fixed = n = 0
    for row in archive()["rows"]:
        _, kind, _, enabled, light, cover = row["key"]
        if kind != texture or light == "isolated" or cover == "target_full":
            continue
        n += 1
        a, b = (row["arms"][name]["strict"] for name in ("full", "ring"))
        jointly_right += a is b is enabled
        to_abstention += a is enabled and b is None
        fixed += a is not None and a is not enabled and b is enabled
    assert (jointly_right, to_abstention, fixed, n) == (kept, lost, rescued, 1024)


def test_counterfactuals_really_share_pixels():
    assert archive()["isolated_twins"]["pairs"] == 160
    for seed, texture in product(study.SEEDS, study.TEXTURES):
        p = study.reference(seed, texture)
        for cover in study.COVERS:
            a = study.render(p, 0.75, True, "isolated", cover)
            b = study.render(p, 1.0, False, "isolated", cover)
            np.testing.assert_array_equal(a, b)


def test_reject_incomplete_or_relabelled_results():
    rows = archive()["rows"]
    with pytest.raises(ValueError, match="zip"):
        study.summarize(rows[:1])
    with pytest.raises(ValueError, match="reordered"):
        study.summarize(rows[1:])
    for edit, message in (
        ({"gain": 0.1}, "edge record"),
        ({"backup": 0.6}, "edge record"),
        ({"edges": 23}, "edge record"),
        ({"strict": True}, "strict decision"),
        ({"with_backup": True}, "backed decision"),
    ):
        arms = dict(rows[0]["arms"])
        arms["bands"] = dict(arms["bands"], **edit)
        with pytest.raises(ValueError, match=message):
            study.summarize([dict(rows[0], arms=arms)])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run the scalar audit with assertions enabled")
    observations = archive()["rows"]
    for record in observations:
        check_row(record)
    total = sum(len(r["arms"]) for r in observations)
    print("scalar checks", len(observations), "observations", total, "arms")
