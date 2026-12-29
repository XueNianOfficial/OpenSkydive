"""Positive, negative, and ambiguous pixels under the matched clocks."""

from collections import Counter

import numpy as np
import pytest

from openskydive.flow import source_scene as base
from openskydive.flow import source_status_scene as scene
from openskydive.flow.source_memory import Hit


def test_new_positions_but_matched_commands_and_interventions():
    cases = scene.design()
    known = {s.centers for s in base.layouts()}
    assert len(cases) == len({c.layout.centers for c in cases}) == 64
    for i, (old, new) in enumerate(zip(cases[::2], cases[1::2], strict=True)):
        assert old.layout.centers in known and new.layout.centers not in known
        assert old.layout.seed != new.layout.seed == 140000000 + i
        assert old.timing == new.timing == base.clock(25000 + i)
        assert old.effects == new.effects
        assert all(d in scene.DURATIONS and 8 <= m <= 36 for d, m in new.effects)
        assert all(cmd.target is None for cmd in new.timing.commands[4:])


@pytest.mark.parametrize(
    ("red", "green", "on"),
    [
        (0, 128, False),
        (97, 129, True),
        (98, 129, False),
        (255, 153, False),
        (160, 160, False),
    ],
)
def test_exact_colour_thresholds_signed_arithmetic_and_all_22_pixels(red, green, on):
    rgb = np.zeros((40, 40, 3), dtype=np.uint8)
    hits = (Hit("B", 20, 20),)
    rgb[27:29, 15:26] = (0, 200, 17)
    assert scene.enabled(rgb, hits) == hits
    for y in (27, 28):
        for x in range(15, 26):
            rgb[y, x] = (red, green, 17)
            assert bool(scene.enabled(rgb, hits)) == on
            rgb[y, x] = (0, 200, 17)
    rgb[26, 14:27] = (255, 0, 0)
    assert scene.enabled(rgb, hits) == hits


@pytest.mark.parametrize(("x", "y"), [(4, 12), (35, 12), (24, 32), (11, -1)])
def test_no_vacuous_positive_on_empty_or_clipped_patch(x, y):
    rgb = np.full((40, 40, 3), [0, 255, 0], dtype=np.uint8)
    assert not scene.enabled(rgb, (Hit("C", x, y),))


@pytest.mark.parametrize("slot", (0, 1))
def test_truth_transitions_at_each_return_and_twin_indistinguishability(slot):
    for case in scene.design()[::9]:
        t = case.timing
        start = t.commands[slot + 4].at
        duration, move = case.effects[slot]
        key = t.restored[slot]
        default, live = scene.world(case, "steady", start)
        for name in ("disabled", "masked", "twin"):
            tiles, action = scene.world(case, name, start + duration - 1)
            assert key not in action
            assert (tiles == default) == (name == "twin")
            assert scene.world(case, name, start + duration) == (default, live)
            rgb = scene.raster(tiles, name == "masked")
            fast = base.read(rgb, "fast")
            assert len(fast) == 4
            assert len(scene.enabled(rgb, fast)) == (4 if name == "twin" else 3)
            assert base.read(rgb, "slow") == scene.enabled(rgb, fast)
        assert scene.world(case, "late", start + move - 1) == (default, live)
        assert scene.world(case, "late", start + move)[1][key] == base.SPARE


@pytest.mark.parametrize(("loss", "link"), scene.PLANS)
def test_delivery_counts_by_original_id_including_losses_and_replay(loss, link):
    case = scene.design()[4]
    t = case.timing
    plan = scene.schedule(t, loss, link)
    assert tuple(sorted(plan)) == plan
    missing = {
        i
        for c in t.commands[4:]
        for i in [k for k, (s, _, _) in enumerate(t.captures) if s >= c.at][:loss]
    }
    assert len(missing) == 2 * loss
    expected = Counter()
    for i, (start, fast, slow) in enumerate(t.captures):
        if i in missing:
            continue
        ready = start + fast + 2
        if i % 5 == 4 and link in ("delay", "both"):
            ready += 31
        if ready < t.end:
            expected[ready, i, "fast", False] += 1
        if i % 7 == 6 and link in ("both", "replay") and ready + 41 < t.end:
            expected[ready + 41, i, "fast", True] += 1
        if slow is not None and start + slow < t.end:
            expected[start + slow, i, "slow", False] += 1
    assert expected == Counter(plan)
    obs = scene.frames(case, "disabled")
    raw, marked = (scene.deliver(t, obs, plan, mode) for mode in (False, True))
    for a, b in zip(raw, marked, strict=True):
        assert a.at == b.at and a.replay == b.replay
        assert a.frame.source == b.frame.source and a.frame.start == b.frame.start
        if a.frame.channel == "slow":
            assert a == b
        else:
            assert set(b.frame.hits) <= set(a.frame.hits)


@pytest.mark.parametrize(
    ("n", "name"), [(True, "both"), (-1, "replay"), (4, "both"), (1, "unknown")]
)
def test_invalid_schedule(n, name):
    with pytest.raises(ValueError):
        scene.schedule(base.clock(0), n, name)
