"""Hand-built ledgers. Expected decisions do not come from the interval machine."""

from dataclasses import replace
from unittest import TestCase

from openskydive.session_wait.interval import Boundary, Decision, Guard, Row, Transcript
from openskydive.session_wait.review import Intent, Witness, review

S = 10**9
STEP = 3 * S
PERIOD = 16 * STEP


def set_at(seq, i, value):
    items = list(seq)
    items[i] = value
    return tuple(items)


def series(count):
    """Time since the first row is also the unbroken pre-exit duration."""
    board = tuple(Row(j * STEP, 1 + j, True, True, True) for j in range(16 * count + 1))
    witnesses, traces = [], []
    for i in range(count):
        prior = f"{i + 1:064x}"
        base, t = 16 * i + 1, PERIOD * i
        b = Boundary(i + 1, prior, t, base, t + 70 * S)
        start = Guard(t + 1, base)
        ready = Guard(t + 33 * S, base + 11)
        written = ready.at + 3
        register = Guard(ready.at + 1, ready.cursor, True, (), written)
        intent = Intent(i + 1, prior, ready.cursor, register.at, written)
        witnesses.append(Witness(b, (start, ready, register), intent))
        steps = [Decision(start, None, None, (), "wait")]
        steps.extend(
            Decision(board[base + j], STEP * j, None, (), "wait") for j in range(10)
        )
        steps.extend(
            Decision(event, 30 * S, base + 11, (), status)
            for event, status in (
                (board[base + 10], "ready"),
                (ready, "ready"),
                (register, "accepted"),
            )
        )
        traces.append(Transcript(b, t, tuple(steps)))
    return board, tuple(witnesses), tuple(traces)


class Evidence(TestCase):
    def setUp(self):
        self.board, (self.w,), (self.t,) = series(1)
        self.steps = self.t.decisions

    def verify(self, *, board=None, w=None, t=None):
        return review(
            self.board if board is None else board,
            (self.w if w is None else w,),
            (self.t if t is None else t,),
            start=0,
            end=PERIOD,
        )

    def changed(self, i, **attrs):
        d = replace(self.steps[i], **attrs)
        return replace(self.t, decisions=set_at(self.steps, i, d))

    def test_exact_row_guard_tie_and_extra_cleanup_rows(self):
        report = self.verify()
        self.assertEqual(report.elapsed_ns, 48 * S)
        self.assertEqual(report.waiting_ns, 33 * S + 3)
        self.assertEqual(report.outside_waits_ns, 15 * S - 3)
        w = report.waits[0]
        self.assertEqual(w.observations, 11)
        self.assertEqual(w.old_span_ns, 0)
        self.assertEqual(w.before_run_ns, 3 * S)
        self.assertEqual(w.qualifying_span_ns, 30 * S)
        self.assertEqual(w.after_ready_ns, 3)
        self.assertTrue(w.accepted and w.wrote_intent)
        self.assertEqual(report.waits[1:], (None,) * 22)

    def test_later_cleanup_flag_does_not_revoke_an_earlier_decision(self):
        board = set_at(self.board, 12, replace(self.board[12], healthy=False))
        self.assertEqual(self.verify(), self.verify(board=board))

    def test_missing_or_duplicate_sample_in_transcript(self):
        for i in (1, 5, 10, 11):
            for n in (0, 2):
                seq = self.steps[:i] + (self.steps[i],) * n + self.steps[i + 1 :]
                with self.assertRaises(ValueError):
                    self.verify(t=replace(self.t, decisions=seq))

    def test_missing_in_both_still_breaks_host_sequence(self):
        omitted = self.steps[:6] + self.steps[7:]
        board = self.board[:6] + self.board[7:]
        with self.assertRaises(ValueError):
            self.verify(board=board, t=replace(self.t, decisions=omitted))

    def test_wrong_flag_in_trace_or_independent_stream(self):
        for i in (1, 6, 11):
            other = replace(self.board[i], light=False)
            with self.assertRaises(ValueError):
                self.verify(t=self.changed(i, event=other))
            with self.assertRaises(ValueError):
                self.verify(board=set_at(self.board, i, other))
            # Updating both copies of a row cannot preserve the old decisions.
            with self.assertRaises(ValueError):
                self.verify(
                    board=set_at(self.board, i, other), t=self.changed(i, event=other)
                )

    def test_guard_hole(self):
        for i in (0, -2):
            steps = list(self.steps)
            del steps[i]
            with self.assertRaises(ValueError):
                self.verify(t=replace(self.t, decisions=tuple(steps)))

    def test_reordered_host_rows(self):
        board = list(self.board)
        board[2], board[3] = board[3], board[2]
        with self.assertRaises(ValueError):
            self.verify(board=tuple(board))

    def test_non_monotone_time(self):
        for at in (STEP, STEP - 1):
            row = replace(self.board[2], at=at)
            with self.assertRaises(ValueError):
                self.verify(board=set_at(self.board, 2, row))

    def test_guard_out_of_order_at_same_time(self):
        # The row and the readiness check are tied. The row must already be visible.
        steps = list(self.steps)
        steps[11], steps[12] = steps[12], steps[11]
        with self.assertRaises(ValueError):
            self.verify(t=replace(self.t, decisions=tuple(steps)))

    def test_guard_claims_only_old_samples(self):
        g = replace(self.w.guards[1], cursor=11)
        with self.assertRaises(ValueError):
            self.verify(
                w=replace(self.w, guards=set_at(self.w.guards, 1, g)),
                t=self.changed(-2, event=g),
            )

    def test_future_row_claimed_early(self):
        g = replace(self.w.guards[0], cursor=2)
        with self.assertRaises(ValueError):
            self.verify(
                w=replace(self.w, guards=set_at(self.w.guards, 0, g)),
                t=self.changed(0, event=g),
            )

    def test_nonterminal_and_early_terminal(self):
        with self.assertRaises(ValueError):
            self.verify(
                w=replace(self.w, guards=self.w.guards[:-1], intent=None),
                t=replace(self.t, decisions=self.steps[:-1]),
            )
        with self.assertRaises(ValueError):
            self.verify(t=self.changed(4, state="stop", reasons=("timeout",)))

    def test_later_decision_cannot_replace_first_stop(self):
        guard = replace(self.w.guards[0], faults=("monitor",))
        with self.assertRaises(ValueError):
            self.verify(
                w=replace(self.w, guards=set_at(self.w.guards, 0, guard)),
                t=self.changed(0, event=guard, state="stop", reasons=("monitor",)),
            )

    def test_first_qualifying_prefix_is_attributed_once(self):
        for i, value in ((10, 11), (11, None), (12, 13), (13, 11)):
            with self.assertRaises(ValueError):
                self.verify(t=self.changed(i, first_ready=value))

    def test_changed_span_or_field(self):
        with self.assertRaises(ValueError):
            self.verify(t=replace(self.t, old_span=1))
        for i, delta in ((1, None), (2, STEP - 1), (10, 30 * S), (-1, 30 * S + 1)):
            with self.assertRaises(ValueError):
                self.verify(t=self.changed(i, span=delta))
        with self.assertRaises(ValueError):
            self.verify(t=self.changed(-1, reasons=("busy",)))
        with self.assertRaises(ValueError):
            self.verify(t=self.changed(11, state="wait"))

    def test_changed_or_unverified_boundary(self):
        b = self.w.boundary
        for altered in (
            replace(b, previous="d" * 64),
            replace(b, index=2),
            replace(b, at=1),
            replace(b, before=b.before - 1),
        ):
            with self.assertRaises(ValueError):
                self.verify(t=replace(self.t, boundary=altered))
        with self.assertRaises(ValueError):
            self.verify(
                board=set_at(self.board, 0, replace(self.board[0], healthy=False))
            )

    def test_missing_or_changed_intent(self):
        intent = self.w.intent
        for other in (
            None,
            replace(intent, index=2),
            replace(intent, previous="0" * 64),
            replace(intent, cursor=11),
            replace(intent, checked=intent.checked + 1),
            replace(intent, written=intent.written + 1),
        ):
            with self.assertRaises(ValueError):
                self.verify(w=replace(self.w, intent=other))

    def test_unreported_post_write_timeout(self):
        # Even with a matching independent intent, a crossed outer bound vetoes.
        b = replace(self.w.boundary, before=self.w.intent.written)
        w = replace(self.w, boundary=b)
        with self.assertRaises(ValueError):
            self.verify(t=replace(self.t, boundary=b), w=w)
        t = self.changed(-1, state="stop", reasons=("late_outer_limit",))
        r = self.verify(t=replace(t, boundary=b), w=w).waits[0]
        self.assertTrue(r.wrote_intent)
        self.assertFalse(r.accepted)

    def test_row_enters_during_claimed_atomic_append(self):
        board = set_at(
            self.board, 12, replace(self.board[12], at=self.w.intent.written)
        )
        with self.assertRaises(ValueError):
            self.verify(board=board)

    def test_early_abort_cannot_hide_intent(self):
        g = Guard(1, 1, False, ("monitor",))
        d = Decision(g, None, None, ("monitor",), "stop")
        w = replace(self.w, guards=(g,))
        t = replace(self.t, decisions=(d,))
        with self.assertRaises(ValueError):
            self.verify(w=w, t=t)
        s = self.verify(w=replace(w, intent=None), t=t)
        self.assertEqual(s.waiting_ns, 1)
        self.assertFalse(s.waits[0].accepted)
        self.assertIsNone(s.waits[0].to_ready_ns)

    def test_ambiguous_scalar_cannot_equal_integer_or_boolean(self):
        for change in (
            lambda: self.changed(1, span=False),
            lambda: self.changed(1, first_ready=True),
            lambda: replace(self.t, old_span=False),
            lambda: replace(self.w.intent, index=True),
            lambda: replace(self.w, guards=list(self.w.guards)),
            lambda: replace(self.t, decisions=list(self.steps)),
            lambda: replace(self.w.boundary, at=0.0),
        ):
            with self.assertRaises(ValueError):
                change()


class SeriesAccounting(TestCase):
    def test_all_waits_and_receipts(self):
        s = review(*series(23), start=0, end=23 * PERIOD)
        self.assertEqual(len(s.waits), 23)
        self.assertEqual(s.elapsed_ns, 23 * PERIOD)
        self.assertEqual(s.waiting_ns, 23 * (33 * S + 3))
        self.assertEqual(s.outside_waits_ns, 23 * (15 * S - 3))
        self.assertEqual(sum(w.observations for w in s.waits), 23 * 11)
        self.assertEqual(
            [w.old_span_ns for w in s.waits], [i * PERIOD for i in range(23)]
        )

    def test_missing_waits_have_no_measured_duration(self):
        s = review(*series(0), start=0, end=10 * S)
        self.assertEqual(s.waits, (None,) * 23)
        self.assertEqual(s.waiting_ns, 0)
        self.assertEqual(s.outside_waits_ns, 10 * S)

    def test_stop_includes_its_own_wait_and_precludes_resumption(self):
        board, witnesses, traces = series(3)
        g = Guard(PERIOD + 123, 17, False, ("budget",))
        second = Witness(witnesses[1].boundary, (g,), None)
        step = Decision(g, None, None, g.faults, "stop")
        stopped = replace(traces[1], decisions=(step,))
        w = set_at(witnesses, 1, second)
        t = set_at(traces, 1, stopped)
        with self.assertRaises(ValueError):
            review(board, w, t, start=0, end=3 * PERIOD)
        s = review(board, w[:2], t[:2], start=0, end=3 * PERIOD)
        self.assertEqual(s.waiting_ns, 33 * S + 3 + 123)
        self.assertEqual(s.waits[1].elapsed_ns, 123)
        self.assertEqual(s.waits[2:], (None,) * 21)

    def test_witness_count_and_order(self):
        board, w, t = series(3)
        for witnesses, traces in (
            (w, t[:-1]),
            (w[:-1], t),
            (w[1:], t[1:]),
            (w[::-1], t[::-1]),
            ((w[0], w[2]), (t[0], t[2])),
        ):
            with self.assertRaises(ValueError):
                review(board, witnesses, traces, start=0, end=3 * PERIOD)

    def test_prior_receipt_cannot_be_reused(self):
        board, w, t = series(2)
        b = replace(w[1].boundary, previous=w[0].boundary.previous)
        second = replace(
            w[1], boundary=b, intent=replace(w[1].intent, previous=b.previous)
        )
        with self.assertRaises(ValueError):
            review(
                board,
                (w[0], second),
                (t[0], replace(t[1], boundary=b)),
                start=0,
                end=2 * PERIOD,
            )

    def test_overlap(self):
        board, w, t = series(2)
        b = replace(w[1].boundary, at=33 * S, cursor=12)
        with self.assertRaises(ValueError):
            review(
                board,
                (w[0], replace(w[1], boundary=b)),
                (t[0], replace(t[1], boundary=b)),
                start=0,
                end=2 * PERIOD,
            )

    def test_series_clocks(self):
        board, w, t = series(1)
        for start, end in ((-1, PERIOD), (True, PERIOD), (1, 0), (0, PERIOD - 1)):
            with self.assertRaises(ValueError):
                review(board, w, t, start=start, end=end)
        with self.assertRaises(ValueError):
            review(board[:12], w, t, start=0, end=33 * S + 2)
