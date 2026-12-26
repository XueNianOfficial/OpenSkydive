"""Causal controls for last-moment simulated cancellation."""

import gzip
from collections import Counter

import pytest

from openskydive.flow import cancel as c


@pytest.fixture(scope="module")
def groups():
    data = c.experiment()
    raw = c.BASE.with_name("cancel.json.gz").read_bytes()
    assert c.encode(data) == gzip.decompress(raw)
    assert data["indices"] == list(range(3, 576, 6))
    assert len(data["groups"]) == 960
    return data["groups"]


def test_only_three_clock_pairs_have_a_timely_frame(groups):
    for lag in c.LAGS:
        for tail in c.TAILS:
            on_time = lag + tail <= 4
            good = groups[f"stable/{lag}/{tail}/fresh"]
            lost = groups[f"vanish/{lag}/{tail}/live"]
            assert good["outcomes"] == ("H" if on_time else "U") * 96
            assert lost["outcomes"] == ("V" if on_time else "M") * 96
            assert good["clock"] == (160000 + lag * 1000, 164000 - tail * 1000, 164000)


def test_two_indistinguishable_pairs():
    for p in c.proposals():
        assert c.capture(p, "stable") == c.capture(p, "hidden")
        assert c.capture(p, "vanish") == c.capture(p, "rebound") == c.capture(p, "blur")
        assert c.world(p, "stable", 164000) != c.world(p, "hidden", 164000)
        assert c.world(p, "vanish", 164000) != c.world(p, "rebound", 164000)
        assert c.world(p, "blur", 160000) == c.world(p, "stable", 160000)
        assert c.world(p, "rebound", 160000) is None


def test_after_cutoff_cannot_peek():
    class Forbidden:
        def valid(self, forecast):
            raise AssertionError("undelivered image was read")

    for mode in ("live", "fresh"):
        clock = c.schedule(mode, 6, 0, True)
        expected = "unconfirmed" if mode == "fresh" else "dispatch"
        assert c.decide(mode, clock, Forbidden(), 164001) == expected
        assert c.decide(mode, clock, Forbidden(), 164000) == "revision"


def test_input_changes_win_inclusively_and_tail_is_irreversible(groups):
    for lag in c.LAGS:
        for tail in c.TAILS:
            for scene, start in c.REVISED.items():
                row = groups[f"{scene}/{lag}/{tail}/input"]
                expected = "R" if start <= 164000 - 1000 * tail else "S"
                assert row["outcomes"] == expected * 96
            assert groups[f"tie/{lag}/{tail}/sealed"]["outcomes"] == "S" * 96
            assert groups[f"stop/{lag}/{tail}/wait"]["outcomes"] == "R" * 96
    assert groups["tie/4/0/live"]["outcomes"] == "R" * 96
    assert groups["tie/2/2/live"]["outcomes"] == "V" * 96


def test_wait_only_extends_handoff_through_delivery_or_timeout(groups):
    for lag in c.LAGS:
        for tail in c.TAILS:
            for mode in ("wait", "forecast"):
                missing = groups[f"drop/{lag}/{tail}/{mode}"]
                assert missing["clock"] == (None, 172000, 172000 + 1000 * tail)
                assert missing["outcomes"] == "U" * 96
                row = groups[f"stable/{lag}/{tail}/{mode}"]
                assert row["clock"][2] == max(164000, 160000 + 1000 * (lag + tail))
                assert groups[f"shift/{lag}/{tail}/{mode}"]["outcomes"] == "V" * 96


def test_motion_continues_when_action_is_delayed(groups):
    counts = Counter(groups["stable/12/4/wait"]["outcomes"])
    assert counts["H"] and counts["M"]
    assert set(groups["stable/12/4/forecast"]["outcomes"]) == {"H", "V"}
    for scene in c.SCENES:
        for lag in c.LAGS:
            for tail in c.TAILS:
                waited = groups[f"{scene}/{lag}/{tail}/wait"]
                if waited["clock"][2] < 176000:
                    assert waited == groups[f"{scene}/{lag}/{tail}/forecast"]


def test_current_pixels_not_enough_for_unseen_disappearance(groups):
    for lag in c.LAGS:
        for tail in c.TAILS:
            for mode in c.MODES:
                a = groups[f"stable/{lag}/{tail}/{mode}"]
                b = groups[f"hidden/{lag}/{tail}/{mode}"]
                assert a["clock"] == b["clock"]
                assert a["outcomes"].replace("H", "M") == b["outcomes"]


def test_fail_closed_if_fresh_frame_cannot_establish_landing():
    assert not c.Evidence(None, (9, 9), (9, 9)).valid(True)
    assert not c.Evidence((9, 9), None, (9, 9)).valid(False)
    assert not c.Evidence((9, 9), (9, 9), None).valid(False)
    with pytest.raises(ValueError):
        c.schedule("wait", 2, -1, True)


@pytest.mark.parametrize("mode", ["input", "live", "fresh", "wait", "forecast"])
def test_irreversible_tail_remains_vulnerable_at_any_handoff(mode):
    # Sweep a cancellation across the whole interval, including both ends.
    # Keep the visual evidence valid and independent of the command time.
    valid = c.Evidence((25, 25), (25, 25), (25, 25))
    for lag in c.LAGS:
        for tail in c.TAILS:
            clock = c.schedule(mode, lag, tail, True)
            _, cutoff, due = clock
            open_choice = c.decide(mode, clock, valid, None)
            stale = 0
            for time in range(c.PROPOSED, due + 1, 1000):
                actual = c.decide(mode, clock, valid, time)
                assert actual == ("revision" if time <= cutoff else open_choice)
                stale += int(actual == "dispatch")
            assert stale == (tail if open_choice == "dispatch" else 0)
            if cutoff < due:
                assert c.decide(mode, clock, valid, cutoff + 1) == open_choice
