"""Black-box source-order, deadline and task-boundary controls for Flow.

These tests construct only public observation packets. A hidden label, used in
the last test solely for scoring, never enters an observation or command.
"""

from itertools import permutations, product

import pytest

from openskydive.flow.source_memory import Frame, Hit, Memory, Proposal


A = Hit("A", 11, 23)
OTHER = Hit("A", 12, 23)
B = Hit("B", 41, 19)
C = Hit("C", 17, 59)
D = Hit("D", 73, 48)
STRICT = ("fresh", "double", "linked", "reset")
LINKS = ("linked", "reset")


def begin(mode):
    m = Memory(mode)
    assert m.command(0, "bind", "A") is None
    return m


def expected(hit, source, start):
    return Proposal(hit.target, hit.x, hit.y, source, start)


def test_one_capture_cannot_confirm_itself_or_an_equal_time_capture():
    for mode, order, later in product(
        ("double", *LINKS), permutations(("slow", "fast")), (11, 12)
    ):
        m = begin(mode)
        first = Frame(11, 1, order[0], (A,))
        second = Frame(later, 1, order[1], (A,))
        for now, packet in enumerate((first, first, second, second), start=3):
            assert m.observe(now, packet) is None


def test_delayed_slow_can_link_a_fast_source_once_in_either_arrival_order():
    slow = Frame(11, 0, "slow", (A, B))
    fast = Frame(12, 12, "fast", (B, A))
    for mode, (earlier, later) in product(LINKS, permutations((slow, fast))):
        m = begin(mode)
        assert m.observe(18, earlier) is None
        assert m.observe(20, later) == expected(A, 12, 12)
        assert m.observe(21, fast) is None
        assert m.observe(22, slow) is None
        assert m.observe(23, Frame(12, 12, "slow", (A, B))) is None


def test_source_order_instead_of_completion_order_decides_the_chain():
    # The middle source can bridge a 32 ms gap. It must do so in source order,
    # even if the anchor is delivered last. No intermediate fast read here can
    # independently count as a proposal because it predates the new command.
    for middle, expected_link in [
        ((A,), True),
        ((A, B), True),
        ((), False),
        ((OTHER,), False),
        ((A, OTHER), False),
        ((OTHER, A), False),
        ((B,), False),
    ]:
        packets = (
            Frame(1, 0, "slow", (A,)),
            Frame(3, 16, "fast", middle),
            Frame(4, 32, "fast", (A,)),
        )
        for order in permutations(packets):
            m = begin("linked")
            assert m.command(24, "revise", "A") is None
            got = [m.observe(now, p) for now, p in enumerate(order, start=35)]
            assert got == [None, None, expected(A, 4, 32) if expected_link else None]


def test_late_anchor_cannot_reopen_a_newer_negative_or_ambiguity():
    for mode, bad in product(LINKS, ((), (B,), (A, OTHER), (OTHER,))):
        m = begin(mode)
        assert m.observe(14, Frame(2, 10, "fast", (A,))) is None
        assert m.observe(23, Frame(3, 20, "fast", bad)) is None
        assert m.observe(25, Frame(1, 0, "slow", (A,))) is None
        assert m.observe(32, Frame(4, 28, "fast", (A,))) is None
        assert m.observe(40, Frame(3, 20, "slow", (A,))) is None


def test_same_source_disagreement_can_veto_only_after_it_is_known():
    for mode in LINKS:
        slow = Frame(1, 0, "slow", (A,))
        fast = Frame(2, 10, "fast", (A,))
        negative = Frame(2, 10, "slow", ())
        before = begin(mode)
        assert before.observe(13, fast) is None
        assert before.observe(25, negative) is None
        assert before.observe(26, slow) is None
        after = begin(mode)
        assert after.observe(13, fast) is None
        first = after.observe(19, slow)
        assert first == expected(A, 2, 10)
        assert after.observe(25, negative) is None
        assert after.observe(28, Frame(3, 24, "fast", (A,))) is None
        assert first == expected(A, 2, 10)


def test_exact_limits_for_source_gap_latest_age_and_anchor_age():
    for mode in LINKS:
        # Isolate each limit. All other limits hold, including active binding.
        for gap in (24, 25):
            m = begin(mode)
            assert m.observe(18, Frame(1, 0, "slow", (A,))) is None
            got = m.observe(gap + 3, Frame(2, gap, "fast", (A,)))
            assert got == (expected(A, 2, 24) if gap == 24 else None)
        for age in (32, 33):
            m = begin(mode)
            assert m.observe(18, Frame(1, 0, "slow", (A,))) is None
            got = m.observe(16 + age, Frame(2, 16, "fast", (A,)))
            assert got == (expected(A, 2, 16) if age == 32 else None)
        for age in (64, 65):
            m = begin(mode)
            assert m.observe(20, Frame(1, 0, "slow", (A,))) is None
            assert m.observe(25, Frame(2, 20, "fast", (A,))) == expected(A, 2, 20)
            got = m.observe(age, Frame(3, 40, "fast", (A,)))
            assert got == (expected(A, 3, 40) if age == 64 else None)


def test_only_a_post_command_fast_observation_can_use_a_pre_command_anchor():
    for mode in LINKS:
        for offset in (-1, 0, 1):
            m = begin(mode)
            m.command(3, "push", "B")
            m.command(15, "pop")
            assert m.observe(17, Frame(1, 0, "slow", (A, B))) is None
            start = 15 + offset
            got = m.observe(20, Frame(2, start, "fast", (A, B)))
            eligible = mode == "linked" and offset >= 0
            assert got == (expected(A, 2, start) if eligible else None)


def test_nested_revisions_restore_correct_caller_without_replaying_old_callbacks():
    hits = (A, B, C, D)
    for mode in STRICT:
        m = begin(mode)
        for i, (op, target, active) in enumerate(
            (
                ("push", "B", B),
                ("revise", "C", C),
                ("push", "D", D),
                ("pop", None, C),
                ("pop", None, A),
                ("revise", "A", A),
            ),
            start=1,
        ):
            t = 80 * i
            source = 3 * i
            assert m.command(t, op, target) is None
            assert m.observe(t + 3, Frame(source, t - 1, "fast", hits)) is None
            anchor = Frame(source + 1, t, "slow", hits)
            got = m.observe(t + 16, anchor)
            assert got == (expected(active, source + 1, t) if mode == "fresh" else None)
            latest = Frame(source + 2, t + 16, "fast", hits)
            assert m.observe(t + 19, latest) == expected(active, source + 2, t + 16)
            assert m.observe(t + 20, latest) is None
        with pytest.raises(ValueError):
            m.command(t + 21, "pop")


def test_malformed_time_and_same_channel_payload_rewrites_are_rejected():
    for mode in STRICT:
        m = begin(mode)
        m.observe(12, Frame(10, 6, "fast", (A,)))
        for now, packet in [
            (11, Frame(11, 7, "fast", (A,))),
            (12, Frame(11, 13, "fast", (A,))),
            (12, Frame(10, 7, "slow", (A,))),
            (12, Frame(10, 6, "fast", (OTHER,))),
            (12, Frame(8, 8, "slow", (A,))),
        ]:
            with pytest.raises(ValueError):
                m.observe(now, packet)
        with pytest.raises(ValueError):
            m.command(10, "revise", "A")


def test_identical_fast_prefix_cannot_reveal_a_hidden_substitution():
    # The fast recognizer sees an identical glyph at 18 ms in two worlds.
    # A slow status read distinguishing them does not arrive until 33 ms.
    def replay(late_hits):
        m = begin("linked")
        assert m.observe(16, Frame(1, 0, "slow", (A,))) is None
        m.command(17, "revise", "A")
        first = m.observe(22, Frame(2, 18, "fast", (A,)))
        assert m.observe(33, Frame(2, 18, "slow", late_hits)) is None
        following = m.observe(37, Frame(3, 34, "fast", (A,)))
        return first, following

    stable, continued = replay((A,))
    swapped, stopped = replay(())
    assert stable == swapped == expected(A, 2, 18)
    assert continued == expected(A, 3, 34)
    assert stopped is None
    # At simulated dispatch (30 ms) only one of these indistinguishable
    # prefixes names an enabled target. Later feedback cannot fix that first.
    choices = [Hit(p.target, p.x, p.y) for p in (stable, swapped)]
    enabled = [(A,), ()]
    assert [x in valid for x, valid in zip(choices, enabled, strict=True)] == [
        True,
        False,
    ]


def test_three_dropped_captures_force_a_new_anchor_and_miss_the_deadline():
    # Use the fastest possible read time regardless of the slower controls.
    # Command arrives after the old sample and no later than the first drop.
    # Enumerate every possible 4-gap spacing and each integer command offset.
    earliest = []
    for gaps in product((8, 12, 16), repeat=4):
        next_start = sum(gaps)
        for offset in range(1, gaps[0] + 1):
            earliest.append(next_start + 3 + 8 - offset)
            assert next_start > 24
            for mode in LINKS:
                m = begin(mode)
                m.command(0, "push", "B")
                m.command(offset, "pop")
                # This old read may return after the pop. Three following
                # sources did not arrive. A replay does not close the gap.
                anchor = Frame(0, 0, "slow", (A,))
                assert m.observe(16, anchor) is None
                assert m.observe(26, anchor) is None
                fast = Frame(4, next_start, "fast", (A,))
                assert m.observe(next_start + 3, fast) is None
                # Grant an extra slow read here as a positive control for
                # recovery. The real every-third schedule can be less favorable.
                slow = Frame(4, next_start, "slow", (A,))
                assert m.observe(next_start + 15, slow) is None
                fresh = Frame(5, next_start + 16, "fast", (A,))
                assert m.observe(next_start + 19, fresh) == expected(
                    A, 5, next_start + 16
                )
    assert min(earliest) == 35
