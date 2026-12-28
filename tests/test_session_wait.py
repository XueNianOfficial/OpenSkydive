"""Artificial integer clocks and Boolean flags only. No device or session access."""

from dataclasses import FrozenInstanceError, replace
from unittest import TestCase

from openskydive.session_wait.interval import Boundary, Guard, Interval, Row
from openskydive.session_wait.review import Intent, Witness, review

S = 10**9
EXIT = 40 * S
BASE = Boundary(1, "a" * 64, EXIT, 41, EXIT + 100 * S)


def rows(last=31):
    return tuple(Row(i * S, i + 1, True, True, True) for i in range(41 + last))


def change(board, second, **kwargs):
    index = 40 + second
    return (*board[:index], replace(board[index], **kwargs), *board[index + 1 :])


def register(second=31, *, delay=0, duration=0, origin=40):
    at = (origin + second) * S + delay
    return Guard(at, origin + second + 1, True, (), at + duration)


def record(board, guards=(), b=BASE):
    """Supply the original facts alongside a serial execution of the proposal."""
    cursor = b.cursor
    interval = Interval(b, board[:cursor])
    intent = None
    for g in guards:
        for r in board[cursor : g.cursor]:
            interval.observe(r)
        cursor = g.cursor
        if g.written is not None:
            intent = Intent(b.index, b.previous, g.cursor, g.at, g.written)
        d = interval.observe(g)
        if d.state in ("accepted", "stop"):
            break
    else:
        for r in board[cursor:]:
            if interval.observe(r).state == "stop":
                break
    return Witness(b, guards, intent), interval.finish()


def single(board, *guards, b=BASE):
    w, t = record(board, guards, b)
    return review(board, (w,), (t,), start=0, end=200 * S).waits[0]


class Qualification(TestCase):
    def test_old_interval_never_credits_a_new_run(self):
        a = rows()
        b = change(a, -1, light=False)
        left = single(a, register())
        right = single(b, register())
        self.assertEqual((left.old_span_ns, right.old_span_ns), (40 * S, 0))
        self.assertEqual(replace(left, old_span_ns=0), right)
        self.assertEqual(left.ready_cursor, 72)
        self.assertEqual(left.to_ready_ns, 31 * S)
        self.assertTrue(left.accepted)

    def test_bad_row_exactly_at_exit_is_only_in_old_interval(self):
        r = single(change(rows(), 0, space=False), register())
        self.assertIsNone(r.old_span_ns)
        self.assertEqual(r.observations, 31)
        self.assertEqual(r.resets, ())
        self.assertTrue(r.accepted)

    def test_old_gap_excludes_following_row(self):
        # Five seconds to the row at 10. The original span starts at 11.
        board = rows()
        board = board[:6] + board[10:]
        board = tuple(replace(r, cursor=i) for i, r in enumerate(board, 1))
        b = replace(BASE, cursor=37)
        r = single(board, replace(register(), cursor=68), b=b)
        self.assertEqual(r.old_span_ns, 29 * S)
        self.assertTrue(r.accepted)

    def test_all_pre_qualification_resets(self):
        board = change(rows(51), 1, light=False)
        board = change(board, 18, space=False)
        board = change(board, 20, light=False, space=False)
        result = single(board, register(51))
        self.assertEqual(
            result.resets,
            ((42, ("busy",)), (59, ("space",)), (61, ("busy", "space"))),
        )
        self.assertEqual(result.before_run_ns, 21 * S)
        self.assertEqual(result.qualifying_span_ns, 30 * S)
        self.assertEqual(result.ready_cursor, 92)
        self.assertEqual(result.after_ready_ns, 0)
        self.assertTrue(result.accepted)

    def test_do_not_count_elapsed_time_without_rows(self):
        board = rows(30)
        result = single(board, Guard(EXIT + 33 * S, len(board), True))
        self.assertEqual(result.final_span_ns, 29 * S)
        self.assertEqual(result.reasons, ("premature",))
        self.assertIsNone(result.ready_cursor)
        self.assertIsNone(result.after_ready_ns)

    def test_extra_good_rows_never_move_first_readiness(self):
        board = rows(35)
        r = single(board, register(35, delay=1, duration=2))
        self.assertEqual(r.ready_cursor, 72)
        self.assertEqual(r.observations, 35)
        self.assertEqual(r.before_run_ns, S)
        self.assertEqual(r.qualifying_span_ns, 30 * S)
        self.assertEqual(r.final_span_ns, 34 * S)
        self.assertEqual(r.after_ready_ns, 4 * S + 3)
        self.assertEqual(r.elapsed_ns, 35 * S + 3)
        self.assertEqual(r.elapsed_ns, r.to_ready_ns + r.after_ready_ns)

    def test_irregular_sampling_includes_overshoot(self):
        board = change(rows(), 31, at=EXIT + 31 * S + 17)
        w = single(board, register(delay=100, duration=99))
        self.assertEqual(w.to_ready_ns, 31 * S + 17)
        self.assertEqual(w.qualifying_span_ns, 30 * S + 17)
        self.assertEqual(w.after_ready_ns, 182)
        self.assertEqual(w.overrun_ns, 0)

    def test_gap_of_three_seconds_allowed(self):
        board = rows(0) + tuple(
            Row(EXIT + i * 3 * S, 41 + i, True, True, True) for i in range(1, 12)
        )
        result = single(board, Guard(EXIT + 36 * S, 52, True, (), EXIT + 36 * S))
        self.assertEqual(result.to_ready_ns, 33 * S)
        self.assertTrue(result.accepted)

    def test_row_after_gap_is_fatal_even_if_light(self):
        board = change(rows(1), 1, at=EXIT + 3 * S + 1)
        result = single(board)
        self.assertEqual(result.reasons, ("gap",))
        self.assertEqual(result.resets, ((42, ("gap",)),))
        self.assertIsNone(result.final_span_ns)

    def test_guard_detects_missing_board_even_without_new_row(self):
        result = single(rows(0), Guard(EXIT + 3 * S, 41), Guard(EXIT + 3 * S + 1, 41))
        self.assertEqual(result.reasons, ("gap",))
        self.assertEqual(result.observations, 0)
        self.assertFalse(result.wrote_intent)

    def test_gap_spans_exit_boundary(self):
        b = replace(BASE, at=EXIT + 2 * S)
        board = change(rows(1), 1, at=b.at + S + 1)
        self.assertEqual(single(board, b=b).reasons, ("gap",))

    def test_health_and_utilization_are_separate(self):
        board = change(rows(), 4, healthy=False, light=False, space=False)
        w = single(board)
        self.assertEqual(w.reasons, ("health", "busy", "space"))
        self.assertEqual(w.observations, 4)
        self.assertIsNone(w.to_ready_ns)
        self.assertFalse(w.accepted)

    def test_only_health_failed(self):
        w = single(change(rows(), 3, healthy=False))
        self.assertEqual(w.reasons, ("health",))
        self.assertEqual(w.elapsed_ns, 3 * S)

    def test_violation_after_first_qualifying_prefix_is_terminal(self):
        for field, reason in (
            ("light", "busy"),
            ("space", "space"),
            ("healthy", "health"),
        ):
            with self.subTest(field=field):
                w = single(change(rows(65), 32, **{field: False}))
                self.assertEqual(w.reasons, (reason, "lost"))
                self.assertEqual(w.ready_cursor, 72)
                self.assertEqual(w.to_ready_ns, 31 * S)
                self.assertEqual(w.after_ready_ns, S)
                self.assertEqual(w.observations, 32)
                self.assertIsNone(w.final_span_ns)
                self.assertFalse(w.wrote_intent)

    def test_pre_registration_faults_recorded_together(self):
        faults = ("monitor", "seal", "identity", "supervision", "budget")
        result = single(rows(), Guard(EXIT + 31 * S, 72, True, faults))
        self.assertEqual(result.reasons, faults)
        self.assertFalse(result.wrote_intent)
        self.assertFalse(result.accepted)
        self.assertEqual(result.to_ready_ns, 31 * S)

    def test_final_row_before_timeout_qualifies(self):
        board = change(rows(60), 29, light=False)
        board = change(board, 30, at=EXIT + 30 * S - 1)
        board = change(board, 60, at=EXIT + 60 * S - 1)
        w = single(board, register(60, delay=-1))
        self.assertTrue(w.accepted)
        self.assertEqual(w.elapsed_ns, 60 * S - 1)

    def test_span_first_reached_at_timeout(self):
        w = single(change(rows(60), 29, space=False))
        self.assertEqual(w.final_span_ns, 30 * S)
        self.assertEqual(w.reasons, ("timeout",))
        self.assertIsNone(w.ready_cursor)
        self.assertFalse(w.accepted)

    def test_multiple_terminal_conditions(self):
        b = replace(BASE, before=EXIT + 60 * S)
        board = change(rows(32), 32, at=EXIT + 60 * S + 25, light=False)
        w = single(board, b=b)
        self.assertEqual(w.reasons, ("timeout", "outer_limit", "gap", "busy", "lost"))
        self.assertEqual(w.overrun_ns, 25)
        self.assertEqual(w.after_ready_ns, 29 * S + 25)

    def test_watch_cannot_ignore_outer_limit(self):
        # The last row must precede the cap so the guard is the first to hit it.
        limit = EXIT + 2 * S + 1
        w = single(rows(), Guard(limit, 43), b=replace(BASE, before=limit))
        self.assertEqual(w.reasons, ("outer_limit",))
        self.assertEqual(w.final_span_ns, S)
        self.assertEqual(w.elapsed_ns, 2 * S + 1)
        self.assertEqual(w.observations, 2)
        self.assertFalse(w.wrote_intent)

    def test_limit_on_row_precedes_tied_and_later_guards(self):
        b = replace(BASE, before=EXIT + 2 * S)
        board = rows(2)
        x = Interval(b, board[:41])
        self.assertEqual(x.observe(board[41]).state, "wait")
        stopped = x.observe(board[42])
        self.assertEqual(stopped.state, "stop")
        self.assertEqual(stopped.reasons, ("outer_limit",))
        original = x.finish()
        for lag in (0, 1):
            for register_now in (False, True):
                with self.assertRaisesRegex(ValueError, "terminal decision"):
                    x.observe(Guard(b.before + lag, 43, register_now))
                self.assertEqual(x.finish(), original)
        checked = review(
            board, (Witness(b, (), None),), (original,), start=0, end=b.before
        )
        self.assertEqual(checked.waits[0].elapsed_ns, 2 * S)
        self.assertFalse(checked.waits[0].wrote_intent)

    def test_watch_a_nanosecond_before_limit_does_not_hide_next_row(self):
        b = replace(BASE, before=EXIT + 2 * S)
        guard = Guard(b.before - 1, 42)
        board = rows(2)
        witness, trace = record(board, (guard,), b)
        self.assertEqual([d.state for d in trace.decisions], ["wait", "wait", "stop"])
        self.assertEqual(trace.decisions[-1].event, board[-1])
        self.assertEqual(trace.decisions[-1].reasons, ("outer_limit",))
        w = review(board, (witness,), (trace,), start=0, end=b.before).waits[0]
        self.assertFalse(w.accepted)
        self.assertEqual(w.overrun_ns, 0)

    def test_registration_one_nanosecond_either_side_of_outer_limit(self):
        b = replace(BASE, before=EXIT + 31 * S + 1)
        for offset in (-1, 0, 1):
            at = b.before + offset
            g = Guard(at, 72, True, (), at if offset < 0 else None)
            w = single(rows(), g, b=b)
            self.assertEqual(w.ready_cursor, 72)
            self.assertIs(w.wrote_intent, offset < 0)
            self.assertIs(w.accepted, offset < 0)
            self.assertEqual(w.reasons, () if offset < 0 else ("outer_limit",))
            self.assertEqual(w.overrun_ns, max(0, offset))

    def test_exact_guard_limit_prevents_append(self):
        w = single(rows(59), Guard(EXIT + 60 * S, 100, True))
        self.assertEqual(w.reasons, ("timeout",))
        self.assertEqual(w.overrun_ns, 0)
        self.assertFalse(w.wrote_intent)

    def test_late_write_is_preserved(self):
        w = single(rows(59), register(59, delay=S - 1, duration=1))
        self.assertEqual(w.reasons, ("late_timeout",))
        self.assertEqual(w.elapsed_ns, 60 * S)
        self.assertTrue(w.wrote_intent)
        self.assertFalse(w.accepted)

    def test_late_write_exhausts_external_budget(self):
        b = replace(BASE, before=EXIT + 31 * S + 1)
        w = single(rows(), register(duration=3), b=b)
        self.assertEqual(w.reasons, ("late_outer_limit",))
        self.assertEqual(w.overrun_ns, 2)
        self.assertTrue(w.wrote_intent)

    def test_late_write_exceeds_freshness(self):
        w = single(rows(), register(delay=3 * S, duration=1))
        self.assertEqual(w.reasons, ("late_gap",))
        self.assertTrue(w.wrote_intent)

    def test_guard_at_same_timestamp_sees_row_first(self):
        r = single(rows(), Guard(EXIT + 31 * S, 72), register())
        self.assertEqual(r.ready_cursor, 72)
        self.assertTrue(r.accepted)

    def test_oracle_over_cadence_and_bursts(self):
        # Exhaust cases at three artificial cadences. Determine the first possible
        # readiness by considering every complete span, without using the recorder.
        cases = 0
        for step in (S, 2 * S, 5 * S // 2):
            n = (60 * S - 1) // step
            required = 30 * S // step
            changes = (1, 3, required - 1, required + 1, n - 2, n)
            for mask in range(64):
                bad = {i for bit, i in enumerate(changes) if (mask >> bit) & 1}
                board = rows(0) + tuple(
                    Row(EXIT + i * step, 41 + i, i not in bad, True, True)
                    for i in range(1, n + 1)
                )
                first = next(
                    (
                        i
                        for i in range(1 + required, n + 1)
                        if all(k not in bad for k in range(i - required, i + 1))
                    ),
                    None,
                )
                loss = min((i for i in bad if first and i > first), default=None)
                if loss:
                    w = single(board)
                    self.assertEqual(w.reasons, ("busy", "lost"))
                    self.assertEqual(w.elapsed_ns, loss * step)
                elif first:
                    at = EXIT + 60 * S - 1
                    w = single(board, Guard(at, 41 + n, True, (), at))
                    self.assertTrue(w.accepted)
                else:
                    w = single(board, Guard(EXIT + 60 * S, 41 + n))
                    self.assertEqual(w.reasons, ("timeout",))
                self.assertEqual(w.to_ready_ns, first * step if first else None)
                cases += 1
        self.assertEqual(cases, 192)


class History(TestCase):
    def test_incomplete_history_has_no_certificate(self):
        x = Interval(BASE, rows(0))
        with self.assertRaises(ValueError):
            x.finish()
        for r in rows()[41:]:
            x.observe(r)
        with self.assertRaises(ValueError):
            x.finish()

    def test_double_registration_invalid(self):
        x = Interval(BASE, rows(0))
        for r in rows()[41:]:
            x.observe(r)
        x.observe(register())
        receipt = x.finish()
        with self.assertRaises(ValueError):
            x.observe(register(delay=2))
        self.assertEqual(x.finish(), receipt)

    def test_cannot_resume_after_failure(self):
        x = Interval(BASE, rows(0))
        x.observe(Guard(EXIT + 1, 41, False, ("identity",)))
        with self.assertRaises(ValueError):
            x.observe(rows(1)[-1])
        with self.assertRaises(FrozenInstanceError):
            x.finish().decisions[0].state = "wait"

    def test_no_append_on_refusal(self):
        x = Interval(BASE, rows(0))
        with self.assertRaises(ValueError):
            x.observe(Guard(EXIT + 1, 41, True, (), EXIT + 2))
        with self.assertRaises(ValueError):
            x.observe(Guard(EXIT + 1, 41, True))

    def test_accepted_check_requires_write_evidence(self):
        x = Interval(BASE, rows(0))
        for r in rows()[41:]:
            x.observe(r)
        with self.assertRaises(ValueError):
            x.observe(Guard(EXIT + 31 * S, 72, True))
        with self.assertRaises(ValueError):
            x.finish()

    def test_visible_prefix_must_be_monotone_and_contiguous(self):
        for invalid in (
            Guard(EXIT - 1, 41),
            Guard(EXIT + S, 40),
            Guard(EXIT + S, 42),
            Row(EXIT, 42, True, True, True),
            Row(EXIT + S, 43, True, True, True),
        ):
            x = Interval(BASE, rows(0))
            with self.assertRaises(ValueError):
                x.observe(invalid)
            with self.assertRaises(ValueError):
                x.observe(rows(1)[-1])

    def test_no_insert_after_equal_clock_guard(self):
        x = Interval(BASE, rows(0))
        x.observe(Guard(EXIT + S, 41))
        with self.assertRaises(ValueError):
            x.observe(rows(1)[-1])

    def test_previous_exit_requires_last_visible_healthy_row(self):
        for bad in (
            (),
            rows(0)[:-1],
            change(rows(0), 0, healthy=False),
            change(rows(0), 0, at=EXIT + 1),
            change(rows(0), -1, at=EXIT),
            change(rows(0), -4, cursor=1),
        ):
            with self.assertRaises(ValueError):
                Interval(BASE, bad)
        with self.assertRaises(ValueError):
            Interval(replace(BASE, at=EXIT + 3 * S + 1), rows(0))

    def test_reject_type_coercion_and_unknown_reasons(self):
        invalid = (
            lambda: replace(BASE, index=True),
            lambda: replace(BASE, index=24),
            lambda: replace(BASE, previous="bad"),
            lambda: replace(BASE, before=-1),
            lambda: replace(BASE, cursor=0),
            lambda: replace(BASE, at=1.0),
            lambda: Row(1, 1, True, True, 1),
            lambda: Guard(1, True),
            lambda: Guard(1, 1, 1),
            lambda: Guard(1, 1, faults=("unknown",)),
            lambda: Guard(1, 1, faults=("monitor", "monitor")),
            lambda: Guard(1, 1, written=2),
            lambda: Guard(1, 1, True, (), False),
            lambda: Guard(1, 1, True, (), 0),
        )
        for case in invalid:
            with self.assertRaises(ValueError):
                case()
