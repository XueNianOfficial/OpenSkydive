"""Logical clocks and controlled readouts only. No device or input delivery."""

from dataclasses import FrozenInstanceError

import pytest

from openskydive.flow.source_memory import Frame, Hit, Memory, Proposal

A = Hit("A", 12, 34)
B = Hit("B", 56, 78)
MOVED = Hit("A", 13, 34)
STRICT = ("fresh", "double", "linked", "reset")


def bound(mode):
    memory = Memory(mode)
    memory.command(0, "bind", "A")
    return memory


def test_hold_can_fail_on_stale_replay_and_interruption():
    m = Memory("hold")
    original = Frame(0, 0, "fast", (A, B))
    assert m.observe(2, original) is None
    m.command(3, "bind", "A")
    assert m.observe(4, Frame(1, 3, "fast", ())) == Proposal("A", 12, 34, 0, 0)
    m.command(5, "push", "B")
    assert m.observe(99, original) == Proposal("B", 56, 78, 0, 0)
    m.command(100, "pop")
    new = Proposal("A", 13, 34, 2, 100)
    assert m.observe(101, Frame(2, 100, "slow", (MOVED,))) == new
    assert m.observe(102, original) == new


@pytest.mark.parametrize("mode", ("hold", *STRICT))
def test_command_stack_survives_two_interruptions_and_a_revision(mode):
    m = Memory(mode)
    hits = (A, B, Hit("C", 90, 12), Hit("D", 34, 56))
    commands = [
        ("bind", "A", "A"),
        ("push", "B", "B"),
        ("revise", "C", "C"),
        ("push", "D", "D"),
        ("pop", None, "C"),
        ("pop", None, "A"),
    ]
    for i, (op, target, expected) in enumerate(commands):
        now = i * 100
        assert m.command(now, op, target) is None
        m.observe(now + 1, Frame(2 * i, now, "slow", hits))
        result = m.observe(now + 12, Frame(2 * i + 1, now + 8, "fast", hits))
        assert result.target == expected
        assert result.source == 2 * i + 1
        assert result.start == now + 8


@pytest.mark.parametrize("mode", STRICT)
def test_new_command_invalidates_pending_fast_read_even_for_the_same_target(mode):
    m = bound(mode)
    m.observe(10, Frame(1, 8, "fast", (A,)))
    m.command(11, "revise", "A")
    assert m.observe(15, Frame(0, 0, "slow", (A,))) is None
    assert m.observe(20, Frame(2, 10, "slow", (A,))) is None


@pytest.mark.parametrize("mode", STRICT)
@pytest.mark.parametrize("age", (32, 33))
def test_newest_age_and_command_boundaries(mode, age):
    m = Memory(mode)
    m.command(1, "bind", "A")
    m.observe(2, Frame(0, 1, "slow", (A,)))
    result = m.observe(17 + age, Frame(1, 17, "fast", (A,)))
    assert result == (Proposal("A", 12, 34, 1, 17) if age == 32 else None)


@pytest.mark.parametrize("mode", ("double", "linked", "reset"))
def test_channels_and_equal_timestamps_cannot_supply_distinct_evidence(mode):
    m = bound(mode)
    slow = Frame(0, 0, "slow", (A,))
    assert m.observe(1, slow) is None
    assert m.observe(2, slow) is None
    assert m.observe(3, Frame(0, 0, "fast", (A,))) is None
    assert m.observe(4, Frame(1, 0, "fast", (A,))) is None
    assert m.observe(12, Frame(2, 8, "fast", (A,))) == Proposal("A", 12, 34, 2, 8)


@pytest.mark.parametrize("mode", STRICT)
@pytest.mark.parametrize("bad_hits", ((), (B,), (A, A), (A, MOVED)))
def test_missing_and_multi_hit_latest_are_never_accepted(mode, bad_hits):
    m = bound(mode)
    m.observe(3, Frame(0, 0, "slow", (A,)))
    assert m.observe(11, Frame(1, 8, "fast", bad_hits)) is None
    assert m.observe(17, Frame(0, 0, "fast", (A,))) is None


@pytest.mark.parametrize("mode", ("double", "linked", "reset"))
@pytest.mark.parametrize("gap", (24, 25))
def test_gaps_use_capture_times_and_include_the_boundary(mode, gap):
    m = bound(mode)
    m.observe(24, Frame(0, 0, "slow", (A,)))
    result = m.observe(29, Frame(5, gap, "fast", (A,)))
    assert result == (Proposal("A", 12, 34, 5, gap) if gap == 24 else None)


@pytest.mark.parametrize("mode", ("linked", "reset"))
@pytest.mark.parametrize("age", (64, 65))
def test_late_anchor_times_out_even_if_fast_is_fresh(mode, age):
    m = bound(mode)
    assert m.observe(25, Frame(1, 20, "fast", (A,))) is None
    assert m.observe(44, Frame(2, 40, "fast", (A,))) is None
    result = m.observe(age, Frame(0, 0, "slow", (A,)))
    assert result == (Proposal("A", 12, 34, 2, 40) if age == 64 else None)


@pytest.mark.parametrize("mode", STRICT)
def test_late_anchor_can_only_join_to_latest_fast_and_never_repeat_it(mode):
    m = bound(mode)
    latest = Frame(2, 16, "fast", (A,))
    first = m.observe(20, latest)
    expected = Proposal("A", 12, 34, 2, 16)
    assert first == (expected if mode == "fresh" else None)
    anchor = Frame(0, 0, "slow", (A,))
    joined = m.observe(23, anchor)
    assert joined == (expected if mode in ("linked", "reset") else None)
    assert m.observe(23, anchor) is None
    assert m.observe(24, latest) is None
    assert m.observe(25, Frame(1, 8, "slow", (A,))) is None


@pytest.mark.parametrize("mode", ("fresh", "double"))
def test_direct_controls_do_not_retry_a_missed_capture_on_its_second_channel(mode):
    m = bound(mode)
    m.observe(3, Frame(0, 0, "fast", (A,)))
    assert m.observe(11, Frame(1, 8, "fast", ())) is None
    assert m.observe(25, Frame(1, 8, "slow", (A,))) is None


@pytest.mark.parametrize("mode", ("linked", "reset"))
def test_two_slow_hits_need_a_current_fast_hit(mode):
    m = bound(mode)
    assert m.observe(15, Frame(0, 0, "slow", (A,))) is None
    assert m.observe(31, Frame(1, 16, "slow", (A,))) is None
    assert m.observe(32, Frame(1, 16, "fast", (A,))) == Proposal("A", 12, 34, 1, 16)


@pytest.mark.parametrize("middle", ((), (A, A), (MOVED,), (B,)))
def test_late_slow_cannot_skip_a_negative_or_ambiguous_intermediate_read(middle):
    m = bound("linked")
    assert m.observe(18, Frame(2, 16, "fast", (A,))) is None
    assert m.observe(19, Frame(1, 8, "fast", middle)) is None
    assert m.observe(20, Frame(0, 0, "slow", (A,))) is None
    assert m.observe(24, Frame(3, 22, "fast", (A,))) is None
    assert m.observe(31, Frame(2, 16, "slow", (A,))) == Proposal("A", 12, 34, 3, 22)


@pytest.mark.parametrize("mode", ("double", "linked", "reset"))
def test_one_capture_with_disagreeing_readers_is_not_support(mode):
    m = bound(mode)
    m.observe(3, Frame(0, 0, "fast", (MOVED,)))
    m.observe(16, Frame(0, 0, "slow", (A,)))
    assert m.observe(19, Frame(1, 16, "fast", (A,))) is None


@pytest.mark.parametrize("mode", ("linked", "reset"))
def test_cross_command_anchor_is_the_only_difference(mode):
    m = bound(mode)
    m.observe(6, Frame(0, 0, "slow", (A,)))
    m.command(8, "push", "B")
    m.observe(11, Frame(1, 8, "fast", (A, B)))
    m.command(13, "pop")
    result = m.observe(20, Frame(2, 16, "fast", (A,)))
    assert result == (Proposal("A", 12, 34, 2, 16) if mode == "linked" else None)
    assert m.observe(32, Frame(2, 16, "slow", (A,))) is None
    assert m.observe(35, Frame(3, 32, "fast", (A,))) == Proposal("A", 12, 34, 3, 32)


def test_interruption_does_not_hide_a_negative_for_the_parent_target():
    m = bound("linked")
    m.observe(3, Frame(0, 0, "slow", (A, B)))
    m.command(4, "push", "B")
    m.observe(10, Frame(1, 8, "fast", (B,)))
    m.command(11, "pop")
    assert m.observe(20, Frame(2, 16, "fast", (A,))) is None


def test_wrong_fast_alias_cannot_be_recalled_when_slower_read_disagrees():
    m = bound("linked")
    m.observe(16, Frame(0, 0, "slow", (A,)))
    first = m.observe(20, Frame(1, 16, "fast", (A,)))
    assert first == Proposal("A", 12, 34, 1, 16)
    # The recognizers can have identical prefixes in a visible and a disabled
    # world. The later correction blocks reuse, not the already issued proposal.
    assert m.observe(31, Frame(1, 16, "slow", ())) is None
    assert m.observe(35, Frame(2, 32, "fast", (A,))) is None


def test_history_expires_during_a_silent_interval_and_cannot_be_redated():
    m = bound("linked")
    for i in range(256):
        m.observe(i, Frame(i, i, "fast", (A,)))
    assert len(m._history) == 65
    m.command(320, "revise", "A")
    assert not m._history
    assert m.observe(321, Frame(255, 255, "fast", (A,))) is None
    with pytest.raises(ValueError):
        m.observe(321, Frame(255, 320, "slow", (A,)))


def test_invalid_clock_order_and_changed_replay_are_rejected():
    m = bound("fresh")
    first = Frame(1, 8, "fast", (A,))
    m.observe(10, first)
    for now, bad in (
        (9, first),
        (10, Frame(2, 11, "slow", (A,))),
        (10, Frame(0, 9, "slow", (A,))),
        (10, Frame(2, 7, "slow", (A,))),
        (10, Frame(1, 9, "slow", (A,))),
        (10, Frame(1, 8, "fast", (MOVED,))),
    ):
        with pytest.raises(ValueError):
            m.observe(now, bad)
    with pytest.raises(ValueError):
        m.command(9, "revise", "B")
    assert m.observe(10, first) is None
    assert m.observe(12, Frame(2, 10, "fast", (A,))) == Proposal("A", 12, 34, 2, 10)


def test_types_and_stack_underflow():
    with pytest.raises(ValueError):
        Memory("default")
    with pytest.raises(ValueError):
        Frame(0, 0, "fast", [A])
    with pytest.raises(ValueError):
        Frame(0, 0, "other", ())
    with pytest.raises(ValueError):
        Hit("A", True, 0)
    with pytest.raises(FrozenInstanceError):
        A.x = 0
    m = Memory("linked")
    for op, arg in (("push", "A"), ("revise", "A"), ("pop", None), ("bind", "E")):
        with pytest.raises(ValueError):
            m.command(0, op, arg)
    m.command(0, "bind", "A")
    m.command(1, "push", "B")
    with pytest.raises(ValueError):
        m.command(2, "pop", "A")
    m.command(3, "bind", "C")
    with pytest.raises(ValueError):
        m.command(4, "pop")
    for bad in (True, -1, 3.0, "4", None):
        with pytest.raises(ValueError):
            m.command(bad, "revise", "A")
        with pytest.raises(ValueError):
            Frame(bad, 0, "slow", ())
        with pytest.raises(ValueError):
            Frame(0, bad, "slow", ())
