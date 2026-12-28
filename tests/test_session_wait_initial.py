"""Hand-built clocks for the additional, independent initial-loop evidence."""

from dataclasses import replace
from unittest import TestCase

from openskydive.session_wait.initial import Cpu, Initial, Iteration, inspect_initial
from openskydive.session_wait.streams import Check, Sample, pin

OPENED = "3" * 64
S = 10**9


def row(i, at, **changes):
    return replace(Sample(i, at, 15.0, 1024.0, 20480.0, 84.5, 9.0), **changes)


class Loop:
    def __init__(self, n=30, *, reason="joint", idle=65, limit=None):
        self.board = [row(t + 1, t * S) for t in range(n + 1)]
        self.checks = []
        steps = []
        for i in range(1, n + 1):
            cpu = Cpu(i * S, i * idle, 100 * i)
            steps.append(Iteration(i, (i - 1) * S, i, True, cpu, i))
            self.checks.append(Check(i, i * S, i + 1, "cold", i, (S, idle, 100)))
        if limit is not None:
            for t in range(n + 1, limit // S + 1):
                self.board.append(row(t + 1, t * S))
            steps.append(Iteration(n + 1, limit, len(self.board), False, None, None))
        self.history = Initial(
            OPENED, Cpu(0, 0, 0), tuple(steps), reason, limit or n * S, len(self.board)
        )

    def inspect(self, **changes):
        args = {
            "opened": OPENED,
            "recorded": pin(self.history),
            "stopping": self.history.decided + 1,
        }
        return inspect_initial(
            self.history, tuple(self.board), tuple(self.checks), **(args | changes)
        )

    def edit(self, index, /, **changes):
        steps = list(self.history.steps)
        steps[index] = replace(steps[index], **changes)
        self.history = replace(self.history, steps=tuple(steps))


class InitialLoop(TestCase):
    def test_joint_boundary(self):
        result = Loop().inspect()
        self.assertTrue(result.verified)
        self.assertEqual(result.checks, 30)
        self.assertEqual(result.last_check, 30 * S)
        self.assertEqual(result.max_entry_gap, S)
        self.assertEqual(result.max_cpu_gap, S)
        self.assertEqual(result.max_check_gap, S)
        self.assertIsNone(result.first_stall)

    def test_exact_last_sleep_and_exhaustion(self):
        f = Loop(180, idle=64, reason="exhausted")
        result = f.inspect()
        self.assertTrue(result.verified)
        self.assertEqual(result.checks, 180)
        self.assertEqual(f.history.steps[-1].at, 179 * S)
        self.assertTrue(f.history.steps[-1].sleep)

    def test_remaining_one_ns_late(self):
        f = Loop(179, idle=64, limit=179 * S + 1, reason="remaining")
        self.assertTrue(f.inspect().verified)
        f.edit(-1, at=179 * S)
        with self.assertRaisesRegex(ValueError, "loop decision"):
            f.inspect()

    def test_stopped_checks_while_receiving_rows(self):
        f = Loop(30, idle=64, limit=180 * S, reason="remaining")
        result = f.inspect()
        self.assertFalse(result.verified)
        self.assertEqual(result.checks, 30)
        self.assertEqual(result.received, 181)
        self.assertEqual(result.max_check_gap, 150 * S)
        self.assertEqual(result.first_stall.at, 180 * S)

    def test_close_cannot_replace_last_loop_entry(self):
        f = Loop(30, idle=64, reason="remaining")
        with self.assertRaisesRegex(ValueError, "terminal decision"):
            f.inspect(stopping=180 * S)

    def test_overrun_distinct_from_normal_timeout(self):
        f = Loop(179, idle=64, limit=180 * S + 1, reason="late")
        result = f.inspect()
        self.assertFalse(result.verified)
        self.assertEqual(result.first_fatal.causes, ("late",))
        self.assertEqual(result.first_fatal.channel, "entry")
        f.history = replace(f.history, reason="remaining")
        with self.assertRaisesRegex(ValueError, "terminal decision"):
            f.inspect()

    def test_sleep_returns_too_late_to_admit(self):
        f = Loop(180, idle=64, reason="late")
        f.edit(-1, sample=Cpu(180 * S + 1, 180 * 64, 18000))
        f.checks[-1] = replace(f.checks[-1], at=180 * S + 1, cpu=(S + 1, 64, 100))
        f.history = replace(f.history, decided=180 * S + 1)
        result = f.inspect()
        self.assertFalse(result.verified)
        self.assertEqual(result.first_fatal.channel, "checks")
        self.assertEqual(result.first_fatal.serial, 180)

    def test_no_extra_sleep_after_budget_test(self):
        f = Loop(178, idle=64, reason="remaining", limit=179 * S + 1)
        last = replace(f.history.steps[-1], index=180)
        f.history = replace(f.history, steps=(*f.history.steps, last))
        with self.assertRaisesRegex(ValueError, "after refusal"):
            f.inspect()

    def test_no_extra_check_after_joint(self):
        with self.assertRaisesRegex(ValueError, "loop decision"):
            Loop(31).inspect()

    def test_clock_and_cursor_ties(self):
        f = Loop()
        f.edit(7, cursor=7)
        with self.assertRaisesRegex(ValueError, "loop decision"):
            f.inspect()
        f = Loop()
        f.checks[7] = replace(f.checks[7], cursor=8)
        with self.assertRaisesRegex(ValueError, "visible prefix"):
            f.inspect()

    def test_counter_disagreement_even_if_still_eligible(self):
        f = Loop()
        f.checks[15] = replace(f.checks[15], cpu=(S, 66, 100))
        with self.assertRaisesRegex(ValueError, "CPU sample"):
            f.inspect()

    def test_counter_regression_or_too_short_sleep(self):
        f = Loop()
        f.edit(4, sample=Cpu(5 * S, 0, 500))
        with self.assertRaisesRegex(ValueError, "invalid CPU change"):
            f.inspect()
        f = Loop()
        f.edit(4, at=4 * S + 1)
        with self.assertRaisesRegex(ValueError, "sleep"):
            f.inspect()

    def test_missing_reordered_or_foreign_evidence(self):
        for changes in ({"recorded": "1" * 64}, {"opened": "2" * 64}):
            with self.assertRaisesRegex(ValueError, "unbound loop"):
                Loop().inspect(**changes)
        f = Loop()
        f.edit(5, index=7)
        with self.assertRaisesRegex(ValueError, "loop decision"):
            f.inspect()
        f = Loop()
        f.checks.pop()
        with self.assertRaisesRegex(ValueError, "missing cold"):
            f.inspect()

    def test_visible_unhealthy_check_is_fatal(self):
        for values in ({"temperature": 85.0}, {"free": 12287.99}):
            f = Loop(8, reason="unhealthy")
            f.board[-1] = replace(f.board[-1], **values)
            result = f.inspect()
            self.assertFalse(result.verified)
            self.assertEqual(result.first_reset.serial, 9)
            self.assertEqual(result.first_fatal.serial, 8)
            self.assertEqual(result.first_fatal.at, 8 * S)

    def test_recovered_before_check_only_resets(self):
        f = Loop(31)
        f.board[0] = row(1, S // 2, temperature=85.0)
        f.edit(0, cursor=0)
        result = f.inspect()
        self.assertTrue(result.verified)
        self.assertEqual(result.first_reset.at, S // 2)
        self.assertIsNone(result.first_fatal)
        self.assertEqual(result.last_check, 31 * S)

    def test_unhealthy_row_after_joint_is_fatal_even_when_recovered(self):
        f = Loop()
        f.board.extend((row(32, 31 * S, temperature=85.0), row(33, 32 * S)))
        result = f.inspect(stopping=32 * S)
        self.assertEqual(result.first_fatal.at, 31 * S)
        self.assertEqual(result.first_fatal.serial, 32)
        self.assertEqual(result.first_fatal.causes, ("health",))
        self.assertEqual(result.visible_at_decision, 31)
        self.assertEqual(result.visible_at_stop, 33)

    def test_after_stop_drain_retained_but_not_visible(self):
        f = Loop()
        f.board.append(row(32, 31 * S, temperature=85.0))
        result = f.inspect()
        self.assertEqual(result.visible_at_stop, 31)
        self.assertEqual(result.received, 32)
        self.assertIsNone(result.first_fatal)

    def test_stale_check_preserves_first_fatal_guard(self):
        f = Loop(4, reason="stale")
        f.board = f.board[:1]
        f.checks = [replace(c, cursor=1) for c in f.checks]
        for index in range(4):
            f.edit(index, cursor=1)
        f.history = replace(f.history, cursor=1)
        result = f.inspect()
        self.assertEqual(result.first_fatal.causes, ("stale",))
        self.assertEqual(result.first_fatal.at, 4 * S)
        self.assertEqual(result.first_fatal.serial, 4)
        self.assertFalse(result.verified)

    def test_three_seconds_of_age_is_inclusive(self):
        f = Loop()
        self.assertIsNone(f.inspect(stopping=33 * S).first_fatal)
        stale = f.inspect(stopping=33 * S + 1).first_fatal
        self.assertEqual(stale.channel, "stopping")
        self.assertEqual(stale.at, 33 * S + 1)

    def test_first_stale_guard_precedes_subsequent_gap(self):
        f = Loop()
        f.board.append(row(32, 34 * S))
        f.checks.append(Check(31, 33 * S + 1, 31, "first", 0, old_pass=False))
        fatal = f.inspect(stopping=34 * S).first_fatal
        self.assertEqual((fatal.at, fatal.channel), (33 * S + 1, "checks"))

    def test_sustained_cpu_failure_is_not_a_board_health_event(self):
        f = Loop(180, idle=64, reason="exhausted")
        self.assertIsNone(f.inspect().first_reset)
        self.assertIsNone(f.inspect().first_fatal)
        f.board[10] = replace(f.board[10], busy=15.01, free=20479.0)
        result = f.inspect()
        self.assertEqual(result.first_reset.causes, ("busy", "space"))
        self.assertIsNone(result.first_fatal)

    def test_late_decision_cannot_turn_loop_exhaustion_into_valid_admission(self):
        f = Loop(180, idle=64, reason="exhausted")
        f.history = replace(f.history, decided=180 * S + 1)
        result = f.inspect()
        self.assertEqual(result.reason, "exhausted")
        self.assertIsNone(result.first_stall)
        self.assertFalse(result.verified)

    def test_independent_decision_cursor_and_termination_time(self):
        f = Loop()
        f.history = replace(f.history, cursor=30)
        with self.assertRaisesRegex(ValueError, "terminal decision"):
            f.inspect()
        with self.assertRaisesRegex(ValueError, "terminal decision"):
            Loop().inspect(stopping=30 * S - 1)

    def test_typed_clocks_and_intent_are_required(self):
        for args in ((True, 0, 2), (-1, 0, 1), (1, 9, 4), (1, False, 4)):
            with self.assertRaises(ValueError):
                Cpu(*args)
        f = Loop()
        for changes in (
            {"index": True},
            {"at": 0.0},
            {"cursor": False},
            {"sleep": 1},
            {"sample": None},
            {"check": None},
            {"sleep": False},
        ):
            with self.assertRaises(ValueError):
                f.edit(0, **changes)
