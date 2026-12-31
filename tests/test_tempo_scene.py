"""Public development partitions only. Never instantiate a formal Deck in tests."""
from itertools import product

import numpy as np
import pytest

from openskydive.revision_memory.scenario import Episode, FIRST, WAIT
from openskydive.tempo.scene import GRID, RECEIPTS, SIZES, make_scene, past_images, target


def test_geometry_and_clock_twins():
    grid = [set(product(*axes)) for axes in GRID.values()]
    assert len(set.union(*grid)) == sum(map(len, grid))
    for split in ("train", "dev"):
        for i in range(SIZES[split]):
            a, b = (make_scene(i, 1, c, split) for c in (0, 1))
            assert a.prepared and len(a.frames) == 24
            assert a.current.shape == (3, 48, 80) and a.current.dtype == np.uint8
            assert a.layout == b.layout and np.array_equal(a.frames, b.frames)
            assert (a.layout.x, a.layout.y) in set(product(*GRID[split]))
            assert 1 <= a.lag <= 3 and 2 <= a.swap_tick <= 5 and 5 <= a.gate_tick <= 7
            assert np.array_equal(a.times_ms[[0, -1]], b.times_ms[[0, -1]])
            assert np.diff(a.times_ms).min() >= 4 and a.elapsed_ms[0] == 0
            assert np.diff(b.times_ms).min() >= 4 and b.elapsed_ms[0] == 0
            changes = [a.times_ms[list(ix)] - b.times_ms[list(ix)] for ix in a.evidence]
            assert sum(x[0] == 0 for x in changes) == 1
            assert all(np.all(x == x[0]) for x in changes)
            for r in RECEIPTS:
                assert target(a, r) + target(b, r) == 1
            reverse = make_scene(i, 2, 0, split)
            assert reverse.layout == a.layout and np.array_equal(reverse.times_ms, a.times_ms)
            assert reverse.sides == a.sides[::-1] and np.array_equal(reverse.current, a.current)


def test_history_observations_are_valid_episodes():
    counts = []
    for i in range(SIZES["dev"]):
        p = make_scene(i, 1, 0, "dev")
        finals = []
        for swap in (False, True):
            episode = Episode(p, FIRST, swap)
            np.testing.assert_array_equal(p.current, episode.rgb())
            for _ in range(7):
                episode.advance(WAIT)
            finals.append(episode.rgb())
        for band in range(3):
            before, after = past_images(i, band, "dev")
            assert before.shape == after.shape == (6, 3, 48, 80)
            assert (before == p.current).all()
            assert np.array_equal(after, past_images(i, band, "dev")[1])
            assert all(any(np.array_equal(v, f) for f in finals) for v in after)
            counts.append(sum(np.array_equal(v, finals[1]) for v in after))
    # Independent draws, not a fixed count encoding the stratum.
    assert all(len(set(group)) > 1 for group in zip(*np.reshape(counts, (-1, 3))))
    means = np.mean(np.reshape(counts, (-1, 3)), axis=0)
    assert means[0] < means[1] < means[2]


def test_reject_invalid_or_unsealed_scenes():
    for args in ((240, 1, 0), (-1, 1, 0), (0, 3, 0), (0, 1, 2), (0, 1, 0, "formal")):
        with pytest.raises(ValueError):
            make_scene(*args)
    with pytest.raises(ValueError):
        target(make_scene(0, 1, 0), 2)
    with pytest.raises(ValueError):
        past_images(0, 3)
