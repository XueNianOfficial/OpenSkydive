"""Construct the raw clocks, decisions and session claims by hand, without Interval."""

from dataclasses import replace
from unittest import TestCase

from test_session_wait_streams import record

from openskydive.session_wait.accounting import Evidence, Session, reconcile
from openskydive.session_wait.interval import Boundary, Decision, Guard, Row, Transcript
from openskydive.session_wait.review import Intent
from openskydive.session_wait.streams import Check, Closing, Opening, Sample, pin

S = 10**9
ARMS = "FCFCCFFCCFCFFCFCCFFCCFCF"


class Example:
    """One row per second, a 12-second child, then a fresh 31-second wait."""

    def __init__(self, n=1, *, reset=False, stop=None):
        self.entry = Opening("a" * 64, 9 * S, 2600 * S)
        self.outcome = "child_incomplete"
        self.board = []
        self.checks = []
        self.claims = []
        self.children = []
        self.traces = []
        self.sample(0)
        for t in range(1, 31):
            self.sample(t)
            self.check("cold", t, t * S, cpu=(S, 65, 100))
        self.check(
            "first", 0, 30 * S + 1, old_ns=30 * S, old_pass=True, written=30 * S + 2
        )
        self.claims.append(Intent(0, self.entry.manifest, 31, 30 * S + 1, 30 * S + 2))
        self.stopping = 30 * S + 5
        for i in range(n):
            t = 30 + i * 43
            for sec in range(t + 1, t + 13):
                self.sample(sec, busy=15.01 if reset and sec == t + 11 else 15.0)
            exit_at = (t + 12) * S
            job = Session(
                f"P{i // 2 + 1:02d}{ARMS[i]}",
                self.claims[-1],
                f"{i + 1:064x}",
                t * S + 3,
                (t + 1) * S,
                (t + 11) * S,
                (t + 11) * S + 1,
                (t + 11) * S + 2,
                exit_at - 1,
            )
            self.children.append(job)
            self.check(
                "exit",
                i,
                exit_at,
                previous=job.receipt,
                old_ns=0 if reset else exit_at,
                old_pass=not reset,
            )
            if i == 23:
                self.outcome = "finish"
                self.check(
                    "finish", 0, exit_at + 1, cpu=(exit_at + 1 - 30 * S, 55, 100)
                )
                self.stopping = exit_at + 5
                break
            self.wait(i + 1, t + 12, reset, stop if i == n - 1 else None)

    def sample(self, second, **changes):
        original = Sample(
            len(self.board) + 1, second * S, 15.0, 9.5, 20480.0, 84.9, 6.0
        )
        self.board.append(replace(original, **changes))

    def check(self, phase, index, at, **kwargs):
        item = Check(len(self.checks) + 1, at, len(self.board), phase, index, **kwargs)
        self.checks.append(item)
        return item

    def wait(self, index, t, reset, stop):
        at = t * S
        old = 0 if reset else at
        prior = self.children[-1].receipt
        b = Boundary(index, prior, at, len(self.board), self.entry.before)
        steps = []
        if stop != "before_probe":
            self.check("probe", index, at + 1, old_ns=old, old_pass=not reset)
            steps.append(Decision(Guard(at + 1, b.cursor), None, None, (), "wait"))
        if stop == "before_probe":
            self.sample(t + 1, temperature=85.0)
            row = Row(at + S, b.cursor + 1, True, True, False)
            steps.append(Decision(row, None, None, ("health",), "stop"))
            self.stopping = at + S + 1
            self.outcome = "handoff_stop"
        else:
            ready = b.cursor + 31
            for j in range(1, 32):
                self.sample(t + j)
                event = Row(at + j * S, b.cursor + j, True, True, True)
                steps.append(
                    Decision(
                        event,
                        (j - 1) * S,
                        ready if j == 31 else None,
                        (),
                        "ready" if j == 31 else "wait",
                    )
                )
            live = at + 31 * S
            self.check("watch", index, live)
            steps.append(Decision(Guard(live, ready), 30 * S, ready, (), "ready"))
            if stop == "lost":
                self.sample(t + 32, free=20479.0)
                row = Row(live + S, ready + 1, True, False, True)
                steps.append(Decision(row, None, ready, ("space", "lost"), "stop"))
                self.stopping = live + S + 5
                self.outcome = "handoff_stop"
            else:
                written = live + (3 * S + 1 if stop == "late" else 2)
                self.check("register", index, live + 1, written=written)
                self.claims.append(Intent(index, prior, ready, live + 1, written))
                last = Guard(live + 1, ready, True, (), written)
                reasons = ("late_gap",) if stop else ()
                state = "stop" if stop else "accepted"
                steps.append(Decision(last, 30 * S, ready, reasons, state))
                self.stopping = written + 2
                if stop:
                    self.outcome = "handoff_stop"
        self.traces.append(Transcript(b, old, tuple(steps)))

    def pack(self):
        raw, a = record("board", self.board)
        checks, b = record("checks", self.checks)
        closing = Closing(
            pin(self.entry),
            a,
            b,
            self.outcome,
            self.stopping,
            self.stopping + 4,
            True,
            True,
            True,
            True,
        )
        proof = Evidence(
            closing, tuple(self.claims), tuple(self.children), tuple(self.traces)
        )
        return proof, raw, checks

    def result(self, **overrides):
        proof, raw, checks = self.pack()
        pins = {
            "opened": pin(self.entry),
            "closed": pin(proof.closing),
            "sealed": pin(proof),
        }
        return reconcile(self.entry, proof, raw, checks, **(pins | overrides))


class EntireSeries(TestCase):
    def test_all_24_and_23_handoffs(self):
        e = Example(24)
        a = e.result()
        self.assertEqual(a.outcome, "finish")
        self.assertEqual((a.cold_checks, a.joint_ns), (30, 30 * S))
        self.assertEqual(len(a.starts), 24)
        self.assertEqual(len(a.shadows), 23)
        self.assertEqual(a.durations.elapsed_ns, 1031 * S + 9)
        self.assertEqual(a.durations.waiting_ns, 23 * (31 * S + 2))
        self.assertEqual(a.durations.outside_waits_ns, 318 * S - 37)
        self.assertIsNone(a.first_failed_probe)
        for i, w in enumerate(a.durations.waits):
            self.assertEqual(w.index, i + 1)
            self.assertEqual(w.observations, 31)
            self.assertEqual(w.before_run_ns, S)
            self.assertEqual(w.qualifying_span_ns, 30 * S)
            self.assertEqual(w.after_ready_ns, 2)
            self.assertEqual(w.old_span_ns, (42 + i * 43) * S)
            self.assertTrue(w.accepted and w.wrote_intent)
        for start in a.starts:
            self.assertEqual(start.to_create_ns, 1)
            self.assertEqual(start.to_resume_ns, S - 2)
            self.assertEqual(start.observations_to_resume, 1)

    def test_shadow_probes_can_all_fail_without_affecting_fresh_spans(self):
        a = Example(24, reset=True).result()
        self.assertEqual(a.outcome, "finish")
        self.assertEqual(a.first_failed_probe, 1)
        self.assertEqual(a.durations.waiting_ns, 23 * (31 * S + 2))
        names = [p.transition for p in a.shadows]
        self.assertEqual(
            [names.count(k) for k in ("FC", "CF", "FF", "CC")], [8, 8, 3, 4]
        )
        for p in a.shadows:
            self.assertFalse(p.exit_pass or p.probe_pass)
            self.assertEqual(p.probe_span_ns, 0)
            self.assertEqual(p.probe_delay_ns, 1)

    def test_final_session_must_not_follow_a_late_registration(self):
        e = Example(24)
        deadline = e.claims[-1].written
        e.entry = replace(e.entry, before=deadline)
        for i, t in enumerate(e.traces):
            e.traces[i] = replace(t, boundary=replace(t.boundary, before=deadline))
        t = e.traces[-1]
        refused = replace(t.decisions[-1], state="stop", reasons=("late_outer_limit",))
        e.traces[-1] = replace(t, decisions=(*t.decisions[:-1], refused))
        e.outcome = "handoff_stop"
        with self.assertRaisesRegex(ValueError, "session after failed handoff"):
            e.result()

    def test_incomplete_child_differs_from_missing_wait(self):
        for n in (0, 1, 3):
            e = Example(n)
            a = e.result()
            self.assertEqual(a.outcome, "child_incomplete")
            self.assertEqual(len(a.starts), n)
            self.assertEqual(len(e.claims), n + 1)
            self.assertEqual(a.durations.waiting_ns, n * (31 * S + 2))
            self.assertEqual(a.durations.waits[n:], (None,) * (23 - n))

    def test_first_fatal_row_precedes_revision_probe(self):
        e = Example(2, stop="before_probe")
        a = e.result()
        self.assertEqual(a.outcome, "handoff_stop")
        self.assertIsNone(a.shadows[1].probe_pass)
        self.assertIsNone(a.shadows[1].probe_span_ns)
        self.assertIsNone(a.shadows[1].probe_delay_ns)
        self.assertIsNone(a.first_failed_probe)
        self.assertEqual(a.durations.waits[1].reasons, ("health",))
        self.assertEqual(a.durations.waiting_ns, 32 * S + 2)

    def test_loss_after_first_qualification_no_new_intent(self):
        a = Example(3, stop="lost").result()
        w = a.durations.waits[2]
        self.assertEqual(w.reasons, ("space", "lost"))
        self.assertEqual(w.after_ready_ns, S)
        self.assertFalse(w.wrote_intent or w.accepted)
        self.assertEqual(a.durations.waiting_ns, 94 * S + 4)

    def test_late_append_retained_and_charged(self):
        e = Example(1, stop="late")
        a = e.result()
        self.assertEqual(a.outcome, "handoff_stop")
        w = a.durations.waits[0]
        self.assertTrue(w.wrote_intent)
        self.assertFalse(w.accepted)
        self.assertEqual(w.reasons, ("late_gap",))
        self.assertEqual(w.elapsed_ns, 34 * S + 1)
        e.claims.pop()
        with self.assertRaises(ValueError):
            e.result()

    def test_changed_board_and_summary_still_need_original_pin(self):
        e = Example(1)
        seal = pin(e.pack()[0])
        e.board[-1] = replace(e.board[-1], power=5.0)
        with self.assertRaises(ValueError):
            e.result(sealed=seal)

    def test_closed_count_cannot_infer_completion(self):
        for e, name in (
            (Example(1), "finish"),
            (Example(1), "handoff_stop"),
            (Example(1, stop="lost"), "child_incomplete"),
            (Example(24), "child_incomplete"),
        ):
            e.outcome = name
            with self.assertRaises(ValueError):
                e.result()

    def test_incomplete_finish_or_expired_total_time(self):
        e = Example(24)
        e.checks[-1] = replace(e.checks[-1], cpu=(1, 0, 1))
        with self.assertRaises(ValueError):
            e.result()
        e.checks.pop()
        with self.assertRaises(ValueError):
            e.result()
        e = Example(24)
        e.stopping = 2700 * S
        with self.assertRaises(ValueError):
            e.result()


class InitialScreen(TestCase):
    def test_fifteen_eligible_cpu_intervals_are_required_at_one_check(self):
        e = Example(0)
        e.checks[14] = replace(e.checks[14], cpu=(S, 64, 100))
        self.assertEqual(e.result().joint_ns, 30 * S)
        e.checks[15] = replace(e.checks[15], cpu=(S, 64, 100))
        with self.assertRaises(ValueError):
            e.result()

    def test_cpu_inclusive_interval_boundaries(self):
        for dt in (900_000_000, 1_250_000_000, 899_999_999, 1_250_000_001):
            e = Example(0)
            e.checks[-2] = replace(e.checks[-2], cpu=(dt, 65, 100))
            if 900_000_000 <= dt <= 1_250_000_000:
                self.assertEqual(e.result().joint_ns, 30 * S)
            else:
                with self.assertRaises(ValueError):
                    e.result()

    def test_gap_during_initial_screen_excludes_next_row(self):
        e = Example(0)
        e.board = [
            replace(item, serial=i + 1)
            for i, item in enumerate(e.board[:1] + e.board[4:])
        ]
        e.checks = [replace(c, cursor=max(1, c.cursor - 3)) for c in e.checks]
        e.checks[-1] = replace(e.checks[-1], old_ns=25 * S, old_pass=False)
        with self.assertRaises(ValueError):
            e.result()

    def test_second_joint_check_after_admission_is_refused(self):
        e = Example(0)
        e.checks[-1] = Check(31, 30 * S + 1, 31, "cold", 31, cpu=(S, 65, 100))
        with self.assertRaisesRegex(ValueError, "repeated initial"):
            e.result()

    def test_initial_timeout_and_no_session(self):
        e = Example(0)
        e.checks.pop()
        e.claims.clear()
        for t in range(31, 181):
            e.sample(t)
            e.check("cold", t, t * S, cpu=(S, 64, 100))
        e.checks[29] = replace(e.checks[29], cpu=(S, 64, 100))
        e.stopping = 180 * S + 5
        e.outcome = "cold_limit"
        a = e.result()
        self.assertEqual(a.cold_checks, 180)
        self.assertIsNone(a.joint_ns)
        self.assertEqual(a.durations.waiting_ns, 0)
        self.assertEqual(a.durations.waits, (None,) * 23)

    def test_false_early_timeout(self):
        e = Example(0)
        e.checks.pop()
        e.checks[-1] = replace(e.checks[-1], cpu=(S, 64, 100))
        e.claims.clear()
        e.outcome = "cold_limit"
        with self.assertRaises(ValueError):
            e.result()

    def test_first_recheck_after_new_busy_row(self):
        e = Example(0)
        e.sample(31, busy=15.0001)
        e.checks.pop()
        e.check("first", 0, 31 * S, old_pass=False)
        e.claims.clear()
        e.stopping = 31 * S + 4
        e.outcome = "first_stop"
        self.assertEqual(e.result().first_stop, ("cold",))

    def test_failed_first_guard_and_late_initial_intent(self):
        e = Example(0)
        e.outcome = "first_stop"
        e.entry = replace(e.entry, before=e.claims[0].written)
        self.assertEqual(e.result().first_stop, ("late_outer_limit",))
        e.checks[-1] = replace(e.checks[-1], written=None, faults=("identity",))
        e.claims.clear()
        self.assertEqual(e.result().first_stop, ("identity",))

    def test_missing_initial_check_or_intent(self):
        e = Example(0)
        e.claims.clear()
        with self.assertRaises(ValueError):
            e.result()
        e.checks.pop()
        with self.assertRaises(ValueError):
            e.result()

    def test_cold_cannot_change_index_or_cpu_time_origin(self):
        for change in ({"index": 3}, {"cpu": (4 * S + 1, 65, 100)}):
            e = Example(0)
            e.checks[0] = replace(e.checks[0], **change)
            with self.assertRaises(ValueError):
                e.result()


class Reconciliation(TestCase):
    def test_shadow_pass_cannot_substitute_for_30_fresh_seconds(self):
        e = Example()
        t = e.traces[0]
        d = replace(t.decisions[0], span=42 * S, first_ready=43, state="ready")
        e.traces[0] = replace(t, decisions=(d, *t.decisions[1:]))
        with self.assertRaises(ValueError):
            e.result()

    def test_separate_legacy_values_and_pass_flags(self):
        for i in (30, 31, 32):
            for fields in ({"old_pass": False}, {"old_ns": 0}, {"old_ns": None}):
                e = Example()
                e.checks[i] = replace(e.checks[i], **fields)
                with self.assertRaisesRegex(ValueError, "historical shadow"):
                    e.result()

    def test_exact_tie_has_to_include_the_new_row(self):
        e = Example()
        watch = e.checks[-2]
        e.checks[-2] = replace(watch, cursor=watch.cursor - 1)
        with self.assertRaisesRegex(ValueError, "visible row count"):
            e.result()

    def test_skipped_guard_or_probe(self):
        for i in (32, 33):
            e = Example()
            del e.checks[i]
            e.checks = [replace(c, serial=j) for j, c in enumerate(e.checks, 1)]
            with self.assertRaises(ValueError):
                e.result()

    def test_wrong_guard_index_or_phase(self):
        for fields in (
            {"index": 2},
            {"phase": "probe", "old_ns": 73 * S, "old_pass": True},
        ):
            e = Example()
            e.checks[-2] = replace(e.checks[-2], **fields)
            with self.assertRaises(ValueError):
                e.result()

    def test_forged_nonfatal_resource_flag_is_visible(self):
        for fields in ({"busy": 15.1}, {"free": 20479.99}, {"temperature": 85.0}):
            e = Example()
            e.board[55] = replace(e.board[55], **fields)
            with self.assertRaises(ValueError):
                e.result()

    def test_intermediate_unhealthy_sample_during_child(self):
        e = Example(reset=True)
        e.board[36] = replace(e.board[36], free=12287.0)
        with self.assertRaisesRegex(ValueError, "continuous monitoring"):
            e.result()

    def test_historical_busy_sample_during_child_is_allowed(self):
        e = Example(reset=True)
        e.board[36] = replace(e.board[36], free=12288.0)
        self.assertTrue(e.result().durations.waits[0].accepted)

    def test_row_during_registration_and_row_after_it(self):
        e = Example()
        e.sample(74, at=e.claims[-1].written)
        with self.assertRaisesRegex(ValueError, "during registration"):
            e.result()
        e.board[-1] = replace(e.board[-1], at=e.claims[-1].written + 1, busy=100.0)
        self.assertTrue(e.result().durations.waits[0].accepted)

    def test_no_earlier_wait_hidden_by_end_of_receiver(self):
        e = Example(stop="before_probe")
        e.stopping = e.board[-1].at - 1
        with self.assertRaisesRegex(ValueError, "shutdown began"):
            e.result()

    def test_different_earlier_or_unclaimed_intent(self):
        for i in (0, 1, 2):
            e = Example(2)
            e.claims[i] = replace(e.claims[i], previous="9" * 64)
            with self.assertRaises(ValueError):
                e.result()
        e = Example(1, stop="lost")
        e.claims.append(replace(e.claims[0], index=1))
        with self.assertRaises(ValueError):
            e.result()

    def test_wrong_session_order_or_seal(self):
        for fields in (
            {"name": "P01C"},
            {"receipt": "d" * 64},
            {"sealed": 42 * S + 1},
        ):
            e = Example()
            e.children[0] = replace(e.children[0], **fields)
            with self.assertRaises(ValueError):
                e.result()

    def test_child_outside_verified_lifetime(self):
        job = Example().children[0]
        for fields in (
            {"created": 30 * S},
            {"resumed": 31 * S + 1},
            {"exited": 41 * S + 2},
            {"drained": 41 * S + 3},
            {"closed": 42 * S},
            {"resumed": True},
            {"closed": 76 * S, "sealed": 76 * S},
        ):
            with self.assertRaises(ValueError):
                replace(job, **fields)

    def test_missing_transition_or_duplicated_seal(self):
        e = Example(2)
        e.traces.pop()
        with self.assertRaises(ValueError):
            e.result()
        e = Example(2)
        e.children[1] = replace(e.children[1], receipt=e.children[0].receipt)
        with self.assertRaises(ValueError):
            e.result()

    def test_orphan_check_after_last_registration(self):
        e = Example()
        e.check("watch", 1, e.stopping)
        with self.assertRaises(ValueError):
            e.result()

    def test_stale_external_manifest_digest(self):
        e = Example()
        e.entry = replace(e.entry, manifest=e.children[0].receipt)
        with self.assertRaisesRegex(ValueError, "manifest reused"):
            e.result()
