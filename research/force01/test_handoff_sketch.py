"""Artificial board flags and integer clocks only. No host samples or model inputs."""

from collections import Counter
from dataclasses import FrozenInstanceError
from unittest import TestCase

from handoff_sketch import Handoff, Sample

S = 10**9
BEFORE = tuple(Sample(i * S) for i in range(-32, 1))
OTHER = BEFORE[:-2] + (Sample(-S, light=False), BEFORE[-1])


def fresh(before=BEFORE):
    return Handoff(before, previous_sealed=True)


def feed(sketch, *rows):
    for row in rows:
        sketch.receive(row, sketch.history[-1].cursor + 1)
    return sketch.history[-1]


def register(sketch, at, *, valid=True):
    return sketch.check(at, sketch.history[-1].cursor, conditions=valid, commit=True)


def good(start, last):
    return tuple(Sample(i * S) for i in range(start, last + 1))


def ready():
    sketch = fresh()
    feed(sketch, *good(1, 31))
    return sketch


class ArtificialHandoff(TestCase):
    def test_no_exit_row_credit(self):
        h = fresh()
        self.assertTrue(h.interval_met)
        self.assertEqual(h.initial_span, 32 * S)
        self.assertIsNone(h.history[0].span)
        self.assertEqual(feed(h, *good(1, 30)).span, 29 * S)
        self.assertEqual(h.history[-1].status, "wait")
        self.assertEqual(feed(h, Sample(31 * S)).status, "ready")

    def test_legacy_reset_changes_only_comparison(self):
        a, b = fresh(), fresh(OTHER)
        self.assertEqual((a.initial_span, b.initial_span), (32 * S, 0))
        for h in (a, b):
            feed(h, *good(1, 32))
            register(h, 32 * S)
        self.assertEqual(a.history, b.history)
        self.assertEqual(a.history[-1].qualified_at, 31 * S)

    def test_legacy_gap_row_is_excluded(self):
        h = fresh((Sample(-40 * S), *good(-30, 0)))
        self.assertEqual(h.initial_span, 29 * S)
        self.assertFalse(h.interval_met)
        self.assertEqual(feed(h, *good(1, 31)).status, "ready")

    def test_boundary_exactly_fresh(self):
        h = fresh((Sample(-3 * S),))
        self.assertEqual(h.history[0].status, "wait")
        self.assertEqual(feed(h, Sample(1)).reasons, ("gap",))

    def test_missing_seal_old_row_and_ill_health(self):
        h = Handoff((Sample(-3 * S - 1, healthy=False),), previous_sealed=False)
        self.assertEqual(h.history[0].reasons, ("seal", "gap", "health"))
        with self.assertRaises(ValueError):
            feed(h, Sample(1))

    def test_legacy_bad_final_row_not_carried(self):
        h = fresh((Sample(0, space=False),))
        self.assertIsNone(h.initial_span)
        self.assertEqual(feed(h, *good(1, 31)).qualified_at, 31 * S)

    def test_inclusive_freshness(self):
        h = fresh()
        self.assertEqual(feed(h, Sample(3 * S)).status, "wait")
        self.assertEqual(h.check(6 * S, 34, conditions=True).status, "wait")
        self.assertEqual(h.check(6 * S + 1, 34, conditions=True).reasons, ("gap",))

    def test_simultaneous_reset(self):
        h = fresh()
        row = feed(h, *good(1, 11), Sample(12 * S, light=False, space=False))
        self.assertEqual(row.reasons, ("busy", "space"))
        self.assertIsNone(row.span)
        self.assertEqual(feed(h, *good(13, 42)).status, "wait")
        self.assertEqual(feed(h, Sample(43 * S)).qualified_at, 43 * S)

    def test_preserve_each_violation(self):
        h = fresh()
        feed(h, Sample(S, light=False), Sample(2 * S, space=False))
        self.assertEqual([r.reasons for r in h.history], [(), ("busy",), ("space",)])
        self.assertEqual(feed(h, *good(3, 33)).qualified_at, 33 * S)

    def test_strict_span_boundary(self):
        h = fresh()
        feed(h, *good(1, 30))
        self.assertEqual(feed(h, Sample(31 * S - 1)).status, "wait")
        self.assertEqual(feed(h, Sample(31 * S)).status, "ready")
        self.assertEqual(register(h, 31 * S).status, "accepted")

    def test_elapsed_without_sample_never_extends_span(self):
        h = fresh()
        feed(h, *good(1, 30))
        result = h.check(33 * S, 63, conditions=True)
        self.assertEqual((result.status, result.span), ("wait", 29 * S))
        self.assertEqual(register(h, 33 * S).reasons, ("premature",))

    def test_first_qualification_is_immutable(self):
        h = ready()
        item = feed(h, *good(32, 34))
        self.assertEqual((item.span, item.qualified_at), (33 * S, 31 * S))
        self.assertEqual(register(h, 37 * S).qualified_at, 31 * S)
        with self.assertRaises(FrozenInstanceError):
            h.history[-1].qualified_at = 37 * S

    def test_timeout_exactly_at_commit(self):
        h = ready()
        feed(h, *good(32, 59))
        self.assertEqual(register(h, 60 * S).reasons, ("timeout",))

    def test_timeout_exactly_at_first_span(self):
        h = fresh()
        feed(h, *good(1, 28), Sample(29 * S, space=False), *good(30, 59))
        attempt = feed(h, Sample(60 * S))
        self.assertEqual(attempt.reasons, ("timeout",))
        self.assertIsNone(attempt.qualified_at)

    def test_final_nanosecond(self):
        h = fresh()
        feed(h, *good(1, 28), Sample(29 * S, space=False))
        feed(h, Sample(30 * S - 1), *good(30, 59), Sample(60 * S - 1))
        self.assertEqual(register(h, 60 * S - 1).status, "accepted")

    def test_duplicate_commit_forbidden(self):
        h = ready()
        self.assertEqual(register(h, 31 * S + 1).status, "accepted")
        with self.assertRaises(ValueError):
            register(h, 31 * S + 2)

    def test_qualified_then_busy_is_terminal(self):
        h = ready()
        self.assertEqual(feed(h, Sample(32 * S, light=False)).reasons, ("lost", "busy"))
        with self.assertRaises(ValueError):
            feed(h, Sample(33 * S))

    def test_qualified_then_stale(self):
        self.assertEqual(register(ready(), 34 * S + 1).reasons, ("gap",))

    def test_changed_identity(self):
        self.assertEqual(
            register(ready(), 31 * S, valid=False).reasons, ("conditions",)
        )

    def test_lost_monitor_during_wait(self):
        h = fresh()
        self.assertEqual(h.check(1, 33, conditions=False).status, "stop")
        with self.assertRaises(ValueError):
            register(h, 31 * S)

    def test_first_row_is_late(self):
        h = fresh()
        self.assertEqual(feed(h, Sample(3 * S + 1)).reasons, ("gap",))

    def test_busy_is_not_an_excuse_to_ignore_health(self):
        h = fresh()
        row = feed(h, Sample(S, light=False, space=False, healthy=False))
        self.assertEqual(row.reasons, ("busy", "space", "health"))
        self.assertEqual(row.status, "stop")

    def test_late_unhealthy_row_after_qualification(self):
        h = ready()
        item = feed(h, Sample(61 * S, space=False, healthy=False))
        self.assertEqual(item.reasons, ("timeout", "gap", "lost", "space", "health"))

    def test_hole_in_rows(self):
        h = fresh()
        self.assertEqual(h.receive(Sample(1), 35).reasons, ("history",))

    def test_hide_new_row_before_commit(self):
        h = ready()
        self.assertEqual(
            h.check(31 * S + 1, 65, conditions=True, commit=True).reasons, ("history",)
        )

    def test_reuse_old_prefix(self):
        h = ready()
        self.assertEqual(
            h.check(31 * S + 1, 63, conditions=True, commit=True).reasons, ("history",)
        )

    def test_duplicate_boundary(self):
        self.assertEqual(feed(fresh(), Sample(0)).reasons, ("history",))

    def test_no_late_insert_after_watch(self):
        h = fresh()
        h.check(S, 33, conditions=True)
        self.assertEqual(feed(h, Sample(S)).reasons, ("history",))

    def test_clock_reversal(self):
        h = ready()
        self.assertEqual(register(h, 31 * S - 1).reasons, ("history",))

    def test_bad_starting_history(self):
        invalid = ((), (Sample(1),), (Sample(0), Sample(0)), (Sample(0), Sample(-1)))
        for values in invalid:
            with self.assertRaises(ValueError):
                fresh(values)

    def test_not_numeric_flags(self):
        with self.assertRaises(ValueError):
            Sample(True)
        with self.assertRaises(ValueError):
            Sample(0, space=1)
        with self.assertRaises(ValueError):
            fresh().check(1, 33, conditions=0)
        with self.assertRaises(ValueError):
            fresh().receive(Sample(S), True)

    def test_all_early_and_late_masks(self):
        # Independent oracle: at one-second cadence a 30 s span requires 31
        # consecutive good rows. Any later reset vetoes a deferred commitment.
        totals = Counter()
        for mask in range(64):
            times = (1, 12, 28, 29, 31, 47)
            bad = {n for i, n in enumerate(times) if mask & (1 << i)}
            first = next(
                (n for n in range(31, 60) if bad.isdisjoint(range(n - 30, n + 1))),
                None,
            )
            lost = min((n for n in bad if first and n > first), default=None)
            outcome = "lost" if lost else "accepted" if first else "timeout"
            for before in (BEFORE, OTHER):
                h = fresh(before)
                for i in range(1, 60):
                    event = feed(h, Sample(i * S, light=i not in bad))
                    if event.status == "stop":
                        break
                if lost:
                    self.assertEqual(
                        (event.at, event.reasons), (lost * S, ("lost", "busy"))
                    )
                elif first:
                    self.assertEqual(register(h, 59 * S + 1).status, "accepted")
                else:
                    self.assertEqual(
                        h.check(60 * S, 92, conditions=True).reasons, ("timeout",)
                    )
                self.assertEqual(
                    h.history[-1].qualified_at, first * S if first else None
                )
                totals[outcome] += 1
        # 29 or 31 prevents any timely qualification. With neither set, a
        # violation at 47 blocks the run after 28 or revokes earlier readiness.
        self.assertEqual(totals, {"timeout": 104, "accepted": 16, "lost": 8})
