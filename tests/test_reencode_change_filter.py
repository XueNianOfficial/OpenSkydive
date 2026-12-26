"""Synthetic checks of request-local, one-pass change and renewal selection."""

from dataclasses import replace

import pytest

from openskydive.reencode import change_filter as cf
from openskydive.reencode.source_pairs import Read


def read(seq, source=None, **changes):
    source = seq if source is None else source
    return replace(
        Read(seq, source, 0, source != seq, "A", "open", (10, 20)), **changes
    )


def test_contract_and_empty_requests():
    assert cf.MODES == ("direct", "change", "renew")
    assert cf.PERIOD_NS == 32_000_000
    for mode in cf.MODES:
        assert cf.selected(iter(()), mode) == ()


@pytest.mark.parametrize("offset", (-(10**30), 0, 10**30))
def test_renewal_uses_last_emission_at_exact_ns_boundary_with_no_drift(offset):
    period = cf.PERIOD_NS
    events = (
        (-1, read(3, 1)),  # Subscriber missed the original encoding.
        (0, read(5)),
        (0, read(7)),  # Same time and coordinates, new direct source.
        (period - 1, read(10)),
        (period, read(11, 10)),  # Cache cannot renew or postpone.
        (period, read(15)),
        (period + 1, read(16)),
        (2 * period - 1, read(19)),
        (2 * period + 7, read(22)),  # Late emission starts a new interval.
        (3 * period, read(23)),
        (3 * period + 7, read(28)),
    )

    def run(mode):
        return cf.selected(((offset + t, event) for t, event in events), mode)

    assert run("direct") == (5, 7, 10, 15, 16, 19, 22, 23, 28)
    assert run("change") == (5,)
    assert run("renew") == (5, 15, 22, 28)


def test_long_cache_only_tail_never_emits_and_next_direct_renews_once():
    end = 100 * cf.PERIOD_NS
    events = ((0, read(1)), (end, read(100, 1)))
    for mode in cf.MODES:
        assert cf.selected(events, mode) == (1,)
    resumed = events + ((end, read(200)), (end, read(300)))
    assert cf.selected(resumed, "change") == (1,)
    assert cf.selected(resumed, "renew") == (1, 200)


@pytest.mark.parametrize(
    "change",
    ({"generation": 1}, {"goal": "B"}, {"xy": (11, 20)}, {"xy": (10, 19)}),
)
def test_direct_change_and_return_restart_support_and_renewal(change):
    period = cf.PERIOD_NS
    events = (
        (0, read(1)),
        (2, read(3, **change)),
        (2, read(5, **change)),
        (7, read(9)),
        (period, read(10)),
        (period + 2, read(11)),
        (period + 7, read(12)),
    )
    assert cf.selected(events, "direct") == (1, 3, 5, 9, 10, 11, 12)
    assert cf.selected(events, "change") == (1, 3, 9)
    assert cf.selected(events, "renew") == (1, 3, 9, 12)


@pytest.mark.parametrize(
    "disagreement",
    (
        {"generation": 1},
        {"goal": "B"},
        {"xy": (11, 20)},
        {"xy": (10, 19)},
        {"kind": "missing", "xy": None},
        {"kind": "page"},
    ),
)
def test_cached_conflict_invalidates_and_matching_cache_cannot_restore(disagreement):
    events = (
        (0, read(1)),
        (1, read(2, 1, **disagreement)),
        (2, read(4, 1)),
        (3, read(8)),
        (4, read(9, 8)),
        (5, read(12)),
    )
    assert cf.selected(events, "direct") == (1, 8, 12)
    assert cf.selected(events, "change") == (1, 8)
    assert cf.selected(events, "renew") == (1, 8)


@pytest.mark.parametrize("mode", cf.MODES)
def test_cached_new_goal_cannot_seed_first_direct_for_that_goal(mode):
    events = (
        (0, read(7, 2)),
        (1, read(9)),
        (2, read(10, 9, goal="B")),
        (3, read(11, 9, goal="B")),
        (4, read(14, goal="B")),
    )
    assert cf.selected(events, mode) == (9, 14)


@pytest.mark.parametrize("kind,xy", (("missing", None), ("page", (10, 20))))
@pytest.mark.parametrize("mode", cf.MODES)
def test_non_open_clears_support_even_with_matching_coordinates(kind, xy, mode):
    events = ((0, read(4)), (0, read(5, kind=kind, xy=xy)), (0, read(8)))
    assert cf.selected(events, mode) == (4, 8)


def test_no_warm_start_second_pass_or_future_observation_needed():
    class Once:
        consumed = False

        def __iter__(self):
            assert not self.consumed
            self.consumed = True
            yield -10, read(20, 17)
            yield -5, read(22)
            yield -1, read(25)

    assert cf.selected(Once(), "change") == (22,)
    assert cf.selected(Once(), "change") == (22,)

    def prefix():
        yield -10, read(20, 17)
        yield -5, read(22)
        raise AssertionError("looked ahead")

    assert next(cf._emissions(prefix(), "renew")) == 22


@pytest.mark.parametrize("mode", ("single", "pair", None, False, 1))
def test_unknown_mode_fails_before_reading(mode):
    def stream():
        raise AssertionError("unexpected input consumption")
        yield

    with pytest.raises(ValueError):
        cf.selected(stream(), mode)


@pytest.mark.parametrize(
    "invalid",
    (
        None,
        (0,),
        (0, read(5), None),
        (0, object()),
        (True, read(5)),
        (1.0, read(5)),
        (0, read(0)),
        (0, read(True)),
        (0, read(5.0)),
        (0, read(5, 0)),
        (0, read(5, 6)),
        (0, read(5, True)),
        (0, read(5, 3.0)),
        (0, read(5, cached=True)),
        (0, read(5, 3, cached=False)),
        (0, read(5, 3, cached=1)),
        (0, read(5, cached=0)),
        (0, read(5, generation=-1)),
        (0, read(5, generation=True)),
        (0, read(5, generation=0.0)),
        (0, read(5, goal="")),
        (0, read(5, goal=" ")),
        (0, read(5, goal=1)),
        (0, read(5, kind=None)),
        (0, read(5, kind="")),
        (0, read(5, xy=None)),
        (0, read(5, xy=(1,))),
        (0, read(5, xy=(10, 20, 30))),
        (0, read(5, xy=[10, 20])),
        (0, read(5, 2, xy=(True, 20))),
        (0, read(5, 2, xy=(10, 20.0))),
        (0, read(5, 2, kind="page", xy=(None, 20))),
    ),
)
def test_malformed_observations_are_rejected_even_if_cached(invalid):
    with pytest.raises(ValueError):
        cf.selected((invalid,), "change")


@pytest.mark.parametrize("mode", cf.MODES)
@pytest.mark.parametrize(
    "last",
    (
        (5, read(7)),  # Repeated delivery after a cache.
        (6, read(6)),
        (4, read(8)),  # Earlier than the last cache but later than the direct.
        (4, read(8, 3)),
    ),
)
def test_order_checks_cover_every_delivery(mode, last):
    with pytest.raises(ValueError):
        cf.selected(((0, read(3)), (5, read(7, 3)), last), mode)
