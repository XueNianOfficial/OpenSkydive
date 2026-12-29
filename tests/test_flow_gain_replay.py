"""Independent checks of the light intervention and the gain replay."""

from collections import Counter
from random import Random

import numpy as np
import pytest

from openskydive.flow import gain_replay as replay


@pytest.fixture(scope="module")
def report():
    return replay.act.load(replay.ARCHIVE.with_name("gain_replay.json.gz"))


def test_local_pixels_match_despite_other_half_changing(report):
    seeds = replay.fixtures()
    assert len(seeds) == 16 and not set(seeds) & set(replay.prior.seeds())
    assert seeds == [
        s
        for s in range(120000000, seeds[-1] + 1)
        if set("ABCD").issubset(Random(s).sample("ABCDEFGHIJKL", 12)[:6])
    ]
    assert [e["seed"] for e in report["entries"]] == seeds
    for e in report["entries"]:
        for f, side in enumerate(("left", "right")):
            pre, hit = replay.prior.render(e["seed"], e["window"], bool(f))
            raw, half, whole = replay.lights(pre, hit, 5, bool(f))
            other = slice(None, 480) if f else slice(480, None)
            np.testing.assert_array_equal(half[:, other], raw[:, other])
            assert not np.array_equal(half[:, other], whole[:, other])
            for cell in e["cells"][side]:
                x, y = replay.sensor.center(cell)
                area = np.s_[y - 48 : y + 48, x - 48 : x + 48]
                assert 480 * f <= x - 48 and x + 48 <= 480 * (f + 1)
                np.testing.assert_array_equal(half[area], whole[area])
                np.testing.assert_array_equal(
                    whole[area], np.rint(raw[area] * 0.71 + 41)
                )


def test_fallback_and_observation_only_estimation(monkeypatch):
    rng = np.random.default_rng(9)
    p = rng.integers(10, 200, (32, 32, 3), dtype=np.uint8)
    q = np.rint(p * 1.2 + 4).astype(np.uint8)
    coords = np.arange(0, 256, 8)
    obs = replay.sparse_anchor.Observation(
        (0, 0), (128, 128), coords, coords, p, q, None, None
    )
    monkeypatch.setattr(replay, "LUT", None)
    old, new, [(gain, count), _] = replay.estimate(obs)
    assert count >= 24 and gain == pytest.approx(1.2, abs=0.01)
    assert old[4, 1] == 1 and new[4, 1] == pytest.approx(gain)
    flat = np.full_like(p, 70)
    flat[10:22, 10:22] = 170
    old, new, [(gain, count), _] = replay.estimate(obs._replace(prior=flat))
    assert (gain, count) == (None, 0)
    assert old[4, 1] == old[1, 1] and new[4, 1] == new[1, 1]


def test_gate_requires_complete_separate_groups():
    groups = {
        f"{s}/{l}": replay.group(1)[0]
        for s in ("left", "right")
        for l in ("unchanged", "half", "whole")
    }
    for row in groups.values():
        for arm, c in row.items():
            c.update(total=2048, returned=2048, joint=2048 if arm == "edges" else 2047)
    assert all(replay.gate(groups).values())
    row = groups["right/half"]
    row["edges"].update(joint=-21, new_unsafe=1)
    assert not any(replay.gate(groups).values())
    row["paired"]["returned"] -= 1
    with pytest.raises(ValueError, match="incomplete"):
        replay.gate(groups)
    del groups["right/half"]
    with pytest.raises(ValueError, match="missing"):
        replay.gate(groups)


def test_baseline_replays_paired_observations(report):
    parent = replay.act.load(replay.ARCHIVE)
    assert report["heads"] == parent["heads"] and len(parent["heads"]) == 6
    assert report["parent"] == replay.PIN
    assert len(report["baseline"]) == 20480
    for new, old in zip(report["baseline"], parent["traces"], strict=True):
        assert new[:5] == old[:5]
        offset, bits, diag = new[5:]
        assert [offset, bits[1], diag[:2]] == old[5]


def test_held_out_cartesian_product_and_predictions(report):
    seen, counts = set(), Counter()
    assert report["arms"] == [
        "unit",
        "paired",
        "outside",
        "narrow",
        "edges",
        "shuffled",
    ]
    for i, f, mask, light, k, j, offset, bits, diag in report["traces"]:
        assert (
            0 <= i < 16 and 0 <= mask < 16 and 0 <= j < 4 and 0 <= f < 2 and 0 <= k < 2
        )
        assert light in ("unchanged", "half", "whole")
        seen.add((i, f, mask, light, k, j))
        assert offset == [[21, -17], [-41, -24]][k]
        assert diag[2][0] is not None and diag[3][0] is None
        assert bits[5] == bits[1]
        truth = bool(mask & (1 << j))
        for h, head in enumerate(report["heads"]):
            assert bits[4][h] is truth
            if bits[1][h] != truth:
                assert truth and f == 1 and light == "half"
                counts[head] += 1
    assert len(report["traces"]) == len(seen) == 12288
    assert [counts[h] for h in report["heads"]] == [192, 192, 192, 192, 192, 144]
    for name, run in report["runs"].items():
        assert run["gate"] == replay.gate(run["groups"])
        assert all(run["gate"].values())
        assert 2048 - run["groups"]["right/half"]["paired"]["joint"] == counts[name]
