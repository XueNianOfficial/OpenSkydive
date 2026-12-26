"""No simulator slots in the paired monitor or its evaluation."""

from collections import Counter
from math import exp

import pytest

from openskydive.flow import continuous_monitor as cm
from openskydive.flow import continuous_scene as cs
from openskydive.flow.evidence import MASKS


def camera(track, scene=None, table=MASKS):
    if scene is None:
        scene = cs.Scene((0.0, 10500.5, 17000.25), (1, 0, 1), ())
    return cs.Camera(track, scene, table)


def test_real_time_edges_and_blackout_end():
    scene = cs.Scene((0.0, 8.1, 8.6, 9.1), (0, 1, 0, 1), ((8, 8.3),))
    assert scene.first(0, 8.3, 1) is None
    assert scene.first(0, 9, 1) == 8.3
    assert scene.mask(8.3) == 1
    assert scene.mask(8.6) == 0
    assert scene.first(8.7, 9.1, 1) is None
    assert scene.first(8.7, 9.2, 1) == 9.1
    assert scene.first(0, 20, 2) is None


def test_alternate_clock_must_be_newer_and_delivered_before_cutoff():
    main = camera([(1000, 10000)])

    def draw(arm, track):
        return cm.monitor(arm, main, camera(track), 10000, 1000, 1)

    assert draw("side", [(1000, 12000)]) is None
    assert draw("side", [(12000, 18001)]) is None
    assert draw("side", [(12000, 18000)]) == [12000, 18000, False]
    assert draw("reserve", [(12000, 16001)]) is None
    assert draw("reserve", [(12000, 16000)]) == [12000, 16000, False]
    assert draw("post", [(10000, 13000)]) is None
    assert draw("post", [(10001, 13000)]) == [10001, 13000, True]
    assert draw("side", [(12000, 15000), (2000, 16000)]) == [12000, 15000, False]
    assert draw("side", [(1000, 16000), (12000, 16000)]) == [12000, 16000, False]
    assert draw("immediate", []) == [10000, 12000, True]
    assert draw("late", []) == [16000, 18000, False]


def test_future_mutation_does_not_change_monitor():
    primary = camera([(1000, 10000)])
    other = camera([(12000, 17000), (17000, 18001)])
    mutated = camera(
        [(12000, 17000), (17000, 20000)],
        cs.Scene((0.0, 10500.5, 16001.0), (1, 0, 1), ()),
    )
    for arm in cm.ARMS:
        assert cm.monitor(arm, primary, other, 10000, 1000, 1) == cm.monitor(
            arm, primary, mutated, 10000, 1000, 1
        )


def test_veto_uses_predicted_bit_and_not_the_truth():
    primary = camera([(1000, 10000)])
    table = MASKS.copy()
    table[0, 0] = True
    side = camera([(12000, 13500)], table=table)
    assert not side.scene.mask(12000)
    assert cm.monitor("side", primary, side, 10000, 1000, 1)[2]


def test_cancel_tie_wins_even_for_same_goal():
    primary = camera([(1000, 10000)])
    side = camera([(12000, 13500)])
    totals, checks = cm.evaluate(
        [primary],
        [side],
        [{0: (), 18000: ()}],
        [{0: 1, 18000: 1}],
        [[0, 0, 10000, 1000, 1]],
    )
    assert not checks
    assert all(row["cancel"] == row["missing"] == 1 for row in totals.values())


def test_false_veto_does_not_create_a_new_proposal():
    primary = camera([(1000, 10000)])
    side = camera([(12000, 13500)])
    totals, checks = cm.evaluate(
        [primary], [side], [{0: ()}], [{0: 1}], [[0, 0, 10000, 1000, 1]]
    )
    assert len(checks) == 1
    assert totals["direct"]["correct"] == 1
    assert totals["side"]["veto_correct"] == totals["side"]["veto_timely"] == 1
    assert totals["side"].get("correct", 0) == 0


def test_resume_discards_pre_command_drawings():
    main = camera([(10, 20), (30, 40), (50, 60)])
    signal = (0, 0, 1, 0, 0, 0, 0, 1)
    data, times, sources = cs.pack([main], [{40: signal}])
    assert times.tolist() == [[20, 40, 60]]
    assert sources.tolist() == [[10, -1, 50]]
    assert not data[0, 1, :4].any() and data[0, 1, 11]


def test_jitter_does_not_unpair_initial_bindings():
    commands = list(cs.commands())
    assert len(commands) == 64
    for (a, g, h), (b, q, j) in zip(commands[::2], commands[1::2], strict=True):
        assert a[0] != b[0] and g.keys() == q.keys() and h == j
        assert all(a[t] == b[t] for t in a if t)
        assert all(g[t] != q[t] for t in g)
        assert all(i < k for i, k in zip(list(a), list(a)[1:]))


@pytest.mark.parametrize("mean", cs.MEANS)
def test_unmasked_visible_to_absent_rate_matches_renewal_law(mean):
    n = absent = 0
    for i in range(12):
        world = cs.generate(i, mean, [])
        for t in range(0, cs.HORIZON_US - 8000, 16000):
            mask = world.mask(t)
            n += mask.bit_count()
            absent += (mask & ~world.mask(t + 8000)).bit_count()
    assert abs(absent / n - 0.28 * (1 - exp(-8000 / mean))) < 0.025


def test_gate_counts_wrong_targets_and_lost_timely_actions():
    baseline = Counter(correct=100, empty=8, wrong=1, timely=10)

    def passed(**kw):
        return cm.gate({"direct": baseline, "side": Counter({**baseline, **kw})})

    assert passed(correct=99, empty=7)
    assert not passed(correct=98, empty=7)
    assert not passed(empty=7, wrong=2)
    assert not passed(empty=6, timely=9)
