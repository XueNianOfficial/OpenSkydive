"""Independent renderer and clock checks for interruptible source memory."""

import itertools
from dataclasses import replace

import numpy as np
import pytest

from openskydive.flow import source_scene as scenes
from openskydive.flow.source_memory import Hit


def test_historical_and_held_out_coordinates_have_no_intersection(tmp_path):
    cases = scenes.layouts()
    old, new = cases[:32], cases[32:]
    assert len(old) == len(new) == 32
    assert {a.seed for a in new} == set(range(130000000, 130000032))
    assert not {a.seed for a in old} & {a.seed for a in new}
    assert {p for a in old for p in a.centers}.isdisjoint(
        {p for a in new for p in a.centers}
    )
    assert old[0].centers == ((52, 76), (28, 76), (28, 52), (84, 76))
    for layout in cases:
        assert len(set(layout.centers + (scenes.SPARE,))) == 5
    other = tmp_path / "bank.json"
    other.write_bytes(scenes.BANK.read_bytes() + b" ")
    with pytest.raises(ValueError, match="bank"):
        scenes.layouts(other)


def test_status_change_does_not_modify_glyph_or_leak_through_fast_reader():
    a = ("A", (50, 72))
    b = ("B", (160, 64))
    lit = scenes.render(((*a, True), (*b, True)))
    disabled = scenes.render(((*a, False), (*b, True)))
    assert np.array_equal(lit[66:79, 44:57], disabled[66:79, 44:57])
    assert np.count_nonzero((lit != disabled).any(axis=-1)) == 22
    assert scenes.read(lit, "fast") == scenes.read(disabled, "fast")
    assert scenes.read(lit, "slow") == scenes.read(lit, "fast")
    assert scenes.read(disabled, "slow") == (Hit("B", 160, 64),)
    with pytest.raises(ValueError):
        scenes.read(lit, "oracle")
    with pytest.raises(ValueError):
        scenes.read(lit.astype(float), "fast")
    with pytest.raises(ValueError):
        scenes.render(((*a, True), (*a, False)))


def test_detector_finds_disabled_and_duplicate_targets_at_any_valid_slot():
    for layout in scenes.layouts():
        t = scenes.clock(layout.index)
        for i in (0, 1):
            key = t.restored[i]
            start = t.commands[i + 4].at
            for scene, n_fast, n_slow in (
                ("steady", 1, 1),
                ("moved", 1, 1),
                ("covered", 0, 0),
                ("disabled", 1, 0),
                ("duplicate", 2, 2),
                ("absent", 0, 0),
            ):
                tiles, _ = scenes.state(layout, t, scene, start)
                rgb = scenes.render(tuple(reversed(tiles)))
                for channel, expected in (("fast", n_fast), ("slow", n_slow)):
                    hits = [h for h in scenes.read(rgb, channel) if h.target == key]
                    assert len(hits) == expected
                    if scene == "moved":
                        assert (hits[0].x, hits[0].y) == scenes.SPARE


def test_clock_is_paired_and_uses_distinct_sources_and_late_returns():
    layout = scenes.layouts()[0]
    for i in range(32):
        t = scenes.clock(i)
        times = [c.at for c in t.commands] + [t.end]
        assert all(80 <= b - a <= 144 for a, b in itertools.pairwise(times))
        assert t.restored == (t.commands[2].target, t.commands[0].target)
        cap = t.captures
        assert all(3 <= f <= 7 and (s is None or 15 <= s <= 27) for _, f, s in cap)
        assert all(b[0] - a[0] in (8, 12, 16) for a, b in itertools.pairwise(cap))
        assert all((a[2] is None) == (b[2] is None) for a, b in zip(cap, cap[3:]))
        ordinary, _, lost = scenes.stream(layout, t, "steady", "normal")
        assert not lost and not any(r.replay for r in ordinary)
        delayed, _, lost = scenes.stream(layout, t, "steady", "stress")
        assert len(lost) == 6 and not set(lost) & {r.frame.source for r in delayed}
        assert any(
            a.frame.source > b.frame.source for a, b in itertools.pairwise(delayed)
        )
        assert [r.at for r in delayed] == sorted(r.at for r in delayed)
        assert all(e.at < t.end and e.at >= e.frame.start for e in delayed)
        for e in delayed:
            if e.replay:
                assert replace(e, at=e.at - 41, replay=False) in delayed
        for at in times[4:6]:
            current = [n for n, (s, _, _) in enumerate(cap) if s >= at]
            assert set(current[:3]).issubset(lost)
            assert cap[current[3]][0] >= at + 24


@pytest.mark.parametrize(
    "scene,limit", [("disabled", 40), ("covered", 32), ("twin", 40)]
)
def test_actionable_boundary_is_half_open(scene, limit):
    layout = scenes.layouts()[-1]
    t = scenes.clock(layout.index)
    start = t.commands[4].at
    goal = t.restored[0]
    assert goal not in scenes.state(layout, t, scene, start + limit - 1)[1]
    assert goal in scenes.state(layout, t, scene, start + limit)[1]
    with pytest.raises(ValueError):
        scenes.state(layout, t, scene, t.end)
