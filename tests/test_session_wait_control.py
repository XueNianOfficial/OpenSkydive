"""Drive the receiver in one thread using artificial clocks and memory sinks."""

from dataclasses import asdict
from hashlib import sha256
from io import BytesIO
from json import loads
from unittest import TestCase

from openskydive.session_wait.accounting import NAMES, Session
from openskydive.session_wait.control import Control
from openskydive.session_wait.initial import Cpu
from openskydive.session_wait.operations import Pins, inspect_operations
from openskydive.session_wait.streams import Opening, line, pin
from openskydive.session_wait.transfer import Halted, transfer

S = 10**9


def digest(raw):
    return sha256(raw).hexdigest()


def screen(samples):
    return len(samples) >= 15 and all(
        9 * S // 10 <= dt <= 5 * S // 4 and 100 * idle >= 65 * total
        for dt, idle, total in samples[-15:]
    )


class Lab:
    """Times are exact integers. No sleeping, device access, threads or files."""

    def __init__(self, before=2600 * S, *, busy=15.0, offset=0):
        self.t = 0
        self.busy = busy
        self.idle = 65
        self.delay = 0
        self.live = self.enough = True
        self.broken = None
        self.board, self.checks, self.journal = BytesIO(), BytesIO(), BytesIO()
        self.opening = Opening("a" * 64, 51 * S, before)
        self.control = Control(
            self.opening,
            now=lambda: self.t,
            alive=lambda: self.live,
            budget=lambda: self.enough,
            board=lambda b: self.send("row", b, self.board),
            checks=lambda b: self.send("check", b, self.checks),
            journal=self.operation,
        )
        self.control._lock.wait = self.unexpected_wait
        self.row(0)
        self.t += offset
        self.starts = []

    @staticmethod
    def unexpected_wait(_timeout):
        raise AssertionError("artificial input must never wait for a real event")

    def send(self, name, raw, stream):
        return stream.write(raw[:-1] if self.broken == name else raw)

    def operation(self, raw):
        name = loads(raw)[1]
        result = self.send(name, raw, self.journal)
        if name == "claim":
            self.t += self.delay
        return result

    def row(self, dt=S, *, busy=None, free=20480.0, temperature=84.0):
        self.t += dt
        self.control.receive(
            (self.busy if busy is None else busy, 30.0, free, temperature, 20.0)
        )

    def rows(self, count, **fields):
        for _ in range(count):
            self.row(**fields)

    def cpu(self):
        if self.control.phase == "final":
            self.t += 1
        return Cpu(self.t, self.t * self.idle, self.t * 100)

    def pause(self, seconds):
        self.rows(seconds)

    def admit(self):
        return self.control.admit(self.cpu, self.pause, screen)

    def first(self):
        assert self.admit().reason == "joint"
        self.t += 1
        return self.control.guard("first")

    def session(self, intent, name, healthy):
        self.starts.append(name)
        t = self.t
        self.rows(12, busy=55.0)
        assert healthy() is True
        return Session(
            name,
            intent,
            digest(name.encode()),
            t,
            t + 1,
            t + 11 * S,
            t + 11 * S + 1,
            t + 11 * S + 2,
            self.t,
        )

    def boundary(self, *, probe=True):
        assert self.first() == "admitted"
        intent = self.control.take()
        self.control.ended(self.session(intent, NAMES[0], self.control.healthy))
        if probe:
            assert self.control.guard("probe") == "watch"
        return self.t

    def validate(self, index, prior):
        if not index:
            assert prior == self.opening.manifest
            self.t += 1
        else:
            assert prior == digest(NAMES[index - 1].encode())
            if self.control.phase == "probe":
                # All rows arrive while identity is being checked outside the lock.
                self.rows(31)
        return ()

    def drive(self, validate=None, session=None, checkpoint=None):
        return transfer(
            self.control,
            cpu=self.cpu,
            sleep=self.pause,
            admitted=screen,
            validate=validate or self.validate,
            session=session or self.session,
            checkpoint=checkpoint,
        )

    def close(self, drain=0):
        self.control.stop()
        self.rows(drain, temperature=85.0)
        return self.control.close(reaped=True, joined=True, clean=True)

    def blobs(self, capture):
        board, checks, journal = (
            self.board.getvalue(),
            self.checks.getvalue(),
            self.journal.getvalue(),
        )
        refs = Pins(
            pin(self.opening),
            pin(capture),
            pin(capture.evidence.closing),
            pin(capture.initial),
            pin(capture.evidence),
            digest(journal),
            digest(board),
            digest(checks),
        )
        return {
            "opening": line(asdict(self.opening)),
            "captured": line(asdict(capture)),
            "board": board,
            "checks": checks,
            "journal": journal,
            "pins": refs,
        }

    def review(self, drain=0):
        return inspect_operations(**self.blobs(self.close(drain)))


class Admission(TestCase):
    def test_exact_initial_thresholds(self):
        lab = Lab()
        self.assertEqual(lab.first(), "admitted")
        item = lab.control.take()
        verified = lab.review()
        self.assertEqual(verified.account.joint_ns, 30 * S)
        self.assertEqual(verified.initial.checks, 30)
        self.assertEqual(verified.takes[0].at, item.written)
        self.assertEqual(verified.account.outcome, "child_incomplete")

    def test_all_checks_exhausted(self):
        lab = Lab(busy=16.0)
        self.assertEqual(lab.admit().reason, "exhausted")
        result = lab.review()
        self.assertEqual(result.account.cold_checks, 180)
        self.assertEqual(result.account.outcome, "cold_limit")
        self.assertFalse(result.takes)

    def test_insufficient_time_has_no_sample(self):
        lab = Lab(offset=1)
        lab.idle = 64
        self.assertEqual(lab.admit().reason, "remaining")
        result = lab.review()
        self.assertEqual(result.account.cold_checks, 179)
        self.assertIsNone(result.capture.initial.steps[-1].sample)
        self.assertEqual(result.initial.decided, 179 * S + 1)

    def test_brief_unhealthy_row_resets_initial_span(self):
        lab = Lab()

        def pause(_):
            if lab.t == 8 * S:
                lab.row(S // 2, temperature=85.0)
                lab.row(S // 2)
            else:
                lab.row()

        result = lab.control.admit(lab.cpu, pause, screen)
        self.assertEqual(result.last_check, 39 * S)
        self.assertEqual(result.first_reset.serial, 10)
        self.assertIsNone(result.first_fatal)

    def test_unhealthy_at_check_is_terminal(self):
        lab = Lab()
        review = lab.control.admit(lab.cpu, lambda _: lab.row(free=12287.0), screen)
        self.assertEqual(review.reason, "unhealthy")
        self.assertFalse(review.verified)
        self.assertEqual(lab.close().evidence.closing.outcome, "error")

    def test_cpu_stall_invalidates_otherwise_good_suffix(self):
        lab = Lab()

        def pause(_):
            lab.rows(4 if lab.t == 0 else 1)

        result = lab.control.admit(lab.cpu, pause, screen)
        self.assertEqual(result.reason, "joint")
        self.assertEqual(result.first_stall.at, 4 * S)
        self.assertFalse(result.verified)
        self.assertEqual(lab.control.phase, "error")

    def test_missing_row_makes_later_check_stale(self):
        lab = Lab()

        def pause(_):
            lab.t += S

        result = lab.control.admit(lab.cpu, pause, screen)
        self.assertEqual((result.reason, result.checks), ("stale", 4))
        self.assertEqual(result.first_fatal.channel, "checks")

    def test_first_guard_rechecks_current_suffix(self):
        lab = Lab()
        lab.admit()
        lab.row(busy=16.0)
        self.assertEqual(lab.control.guard("first"), "first_stop")
        self.assertEqual(lab.review().account.first_stop, ("cold",))

    def test_first_guard_retains_transient_health_failure(self):
        lab = Lab()
        lab.admit()
        lab.row(temperature=85.0)
        lab.rows(31)
        self.assertEqual(lab.control.guard("first"), "first_stop")
        review = lab.review()
        self.assertEqual(review.account.first_stop, ("continuity",))
        self.assertEqual(review.initial.first_fatal.at, 31 * S)

    def test_loss_during_unlocked_initial_review_is_retained(self):
        lab = Lab()
        confirm = lab.control._confirm

        def interrupted(history, samples, checks):
            self.assertEqual(lab.control.phase, "checking")
            lab.row(free=12287.0)
            lab.rows(31)
            return confirm(history, samples, checks)

        lab.control._confirm = interrupted
        initial = lab.admit()
        self.assertEqual(initial.visible_at_decision, 31)
        self.assertIsNone(initial.first_fatal)
        self.assertEqual(lab.control.guard("first"), "first_stop")
        result = lab.review()
        self.assertEqual(result.initial.first_fatal.serial, 32)
        self.assertEqual(result.account.first_stop, ("continuity",))
        self.assertFalse(result.takes)

    def test_first_late_append_consumes_slot(self):
        lab = Lab(before=31 * S)
        lab.delay = S - 1
        self.assertEqual(lab.first(), "first_stop")
        item = lab.review()
        self.assertEqual(item.capture.evidence.intents[0].written, 31 * S)
        self.assertEqual(item.account.first_stop, ("late_outer_limit",))
        self.assertFalse(item.takes)

    def test_identity_failure_during_first_validation(self):
        lab = Lab()

        def validate(index, prior):
            lab.validate(index, prior)
            return ("identity",)

        with self.assertRaises(Halted):
            lab.drive(validate)
        self.assertEqual(lab.review().account.first_stop, ("identity",))
        self.assertFalse(lab.starts)

    def test_monitor_failure_invalidates_receiver(self):
        lab = Lab()
        primary = OSError("pipe")
        lab.control.broken(primary)
        lab.control.broken(OSError("later"))
        with self.assertRaises(ValueError) as failure:
            lab.admit()
        self.assertIs(failure.exception.__cause__, primary)


class Transitions(TestCase):
    def test_mark_freezes_the_actual_exit_before_probe(self):
        lab = Lab()
        marks = []

        def emit(mark):
            def prefix(stream, n):
                return digest(b"".join(stream.getvalue().splitlines(True)[:n]))

            self.assertEqual(mark.check.index, len(marks))
            self.assertEqual(mark.board, prefix(lab.board, mark.check.cursor))
            self.assertEqual(mark.checks, prefix(lab.checks, mark.check.serial))
            self.assertEqual(mark.journal, prefix(lab.journal, mark.operations))
            self.assertEqual(mark.session.name, NAMES[len(marks)])
            self.assertEqual(mark.check.previous, mark.session.receipt)
            self.assertEqual(mark.initial is None, bool(marks))
            self.assertEqual(mark.handoff is not None, bool(marks))
            if len(marks) < 23:
                self.assertEqual(lab.control.phase, "watch")
                self.assertEqual(mark.check.at + 31 * S, lab.t)
            marks.append(mark)
            return True

        self.assertTrue(lab.drive(checkpoint=emit))
        self.assertEqual(len(marks), 24)
        self.assertEqual(lab.review().account.outcome, "finish")

    def test_failed_mark_stops_before_next_intent(self):
        lab = Lab()
        with self.assertRaisesRegex(ValueError, "unconfirmed exit checkpoint"):
            lab.drive(checkpoint=lambda _: False)
        self.assertEqual(lab.starts, ["P01F"])
        with self.assertRaisesRegex(ValueError, "ambiguous session prefix"):
            lab.close()
        self.assertEqual(lab.control.phase, "error")
        self.assertEqual(lab.control.diagnostic()["completed_waits"], 0)

    def test_probe_failure_survives_a_failed_checkpoint(self):
        lab = Lab()

        def validate(i, prior):
            if i:
                raise OSError("identity lost")
            return lab.validate(i, prior)

        def fail(_):
            raise KeyError("missing file")

        with self.assertRaisesRegex(OSError, "identity lost") as raised:
            lab.drive(validate, checkpoint=fail)
        self.assertIn("checkpoint: KeyError", raised.exception.__notes__[0])
        self.assertEqual(lab.review().account.outcome, "handoff_stop")

    def test_all_positions_use_fresh_intervals(self):
        lab = Lab()
        self.assertIs(lab.drive(), True)
        result = lab.review(drain=1)
        self.assertEqual(tuple(lab.starts), NAMES)
        self.assertEqual(result.account.outcome, "finish")
        self.assertEqual(len(result.takes), 24)
        self.assertEqual(result.account.durations.waiting_ns, 23 * 31 * S)
        for wait in result.account.durations.waits:
            self.assertEqual(wait.qualifying_span_ns, 30 * S)
            self.assertEqual(wait.before_run_ns, S)
            self.assertEqual(wait.after_ready_ns, 0)
        self.assertTrue(all(not s.exit_pass for s in result.account.shadows))
        self.assertTrue(all(s.probe_pass for s in result.account.shadows))
        self.assertIsNone(result.initial.first_fatal)
        self.assertEqual(result.initial.received - result.initial.visible_at_stop, 1)

    def test_guard_not_ready_at_twenty_nine(self):
        lab = Lab()
        lab.boundary()
        lab.rows(30)
        self.assertEqual(lab.control.guard("watch"), "watch")
        lab.row()
        self.assertEqual(lab.control.await_row(), "register")
        self.assertEqual(lab.control.guard("register"), "admitted")
        self.assertEqual(lab.control.take().index, 1)
        review = lab.review()
        self.assertFalse(review.account.shadows[0].probe_pass)
        self.assertEqual(review.account.first_failed_probe, 1)
        self.assertTrue(review.account.durations.waits[0].accepted)

    def test_busy_before_ready_restarts_only_interval(self):
        lab = Lab()
        lab.boundary()
        lab.rows(10)
        lab.row(busy=15.01)
        lab.rows(31)
        lab.control.guard("register")
        lab.control.take()
        wait = lab.review().account.durations.waits[0]
        self.assertEqual(wait.before_run_ns, 12 * S)
        self.assertEqual(wait.elapsed_ns, 42 * S)
        self.assertEqual(wait.resets[0][1], ("busy",))

    def test_space_after_ready_kills_pending_registration(self):
        lab = Lab()
        lab.boundary()
        lab.rows(31)
        self.assertEqual(lab.control.await_row(), "register")
        lab.row(free=20479.0)
        lab.row()
        self.assertEqual(lab.control.guard("register"), "handoff_stop")
        result = lab.review()
        wait = result.account.durations.waits[0]
        self.assertEqual(wait.reasons, ("space", "lost"))
        self.assertEqual(wait.after_ready_ns, S)
        self.assertEqual(len(result.capture.evidence.intents), 1)

    def test_lost_before_probe_keeps_missing_shadow(self):
        lab = Lab()
        lab.boundary(probe=False)
        lab.row(temperature=85.0)
        self.assertEqual(lab.control.guard("probe"), "handoff_stop")
        result = lab.review()
        self.assertIsNone(result.account.shadows[0].probe_pass)
        self.assertEqual(result.account.durations.waits[0].reasons, ("health",))
        self.assertEqual(result.initial.first_fatal.at, lab.t)

    def test_gap_in_wait_remains_fatal_after_recovery(self):
        lab = Lab()
        lab.boundary()
        lab.row(3 * S + 1)
        lab.row()
        self.assertEqual(lab.control.await_row(), "stop")
        wait = lab.review().account.durations.waits[0]
        self.assertEqual(wait.reasons, ("gap",))
        self.assertEqual(wait.observations, 1)

    def test_exact_gap_then_stale_guard(self):
        lab = Lab()
        lab.boundary()
        lab.row(3 * S)
        lab.t += 3 * S
        self.assertEqual(lab.control.guard("watch"), "watch")
        lab.t += 1
        self.assertEqual(lab.control.guard("watch"), "handoff_stop")
        result = lab.review()
        self.assertEqual(result.initial.first_fatal.channel, "checks")
        self.assertEqual(result.account.durations.waiting_ns, 6 * S + 1)

    def test_watchdog_wakes_at_first_stale_nanosecond(self):
        lab = Lab()
        lab.boundary()
        lab.t += 3 * S

        def advance(delay):
            self.assertEqual(delay, 1 / S)
            lab.t += 1

        lab.control._lock.wait = advance
        self.assertEqual(lab.control.await_row(), "watch")
        self.assertEqual(lab.control.guard("watch"), "handoff_stop")
        result = lab.review()
        self.assertEqual(result.account.durations.waiting_ns, 3 * S + 1)

    def test_outer_cutoff_beats_poll_interval(self):
        lab = Lab(before=42 * S + 3)
        lab.boundary()

        def advance(delay):
            self.assertEqual(delay, 2 / S)
            lab.t += 2

        lab.control._lock.wait = advance
        self.assertEqual(lab.control.await_row(), "watch")
        self.assertEqual(lab.control.guard("watch"), "handoff_stop")
        wait = lab.review().account.durations.waits[0]
        self.assertEqual((wait.elapsed_ns, wait.reasons), (2, ("outer_limit",)))

    def test_terminal_row_before_watchdog(self):
        lab = Lab()
        lab.boundary()
        lab.rows(60, busy=16.0)
        self.assertEqual(lab.control.guard("watch"), "handoff_stop")
        wait = lab.review().account.durations.waits[0]
        self.assertEqual(wait.reasons, ("timeout", "busy"))
        self.assertEqual(wait.elapsed_ns, 60 * S)
        self.assertIsNone(wait.before_run_ns)

    def test_actual_append_crosses_sixty_seconds(self):
        lab = Lab()
        lab.boundary()
        lab.rows(59)
        lab.delay = S
        self.assertEqual(lab.control.guard("register"), "handoff_stop")
        result = lab.review()
        wait = result.account.durations.waits[0]
        self.assertEqual(wait.reasons, ("late_timeout",))
        self.assertTrue(wait.wrote_intent)
        self.assertEqual(len(result.takes), 1)
        self.assertEqual(len(result.capture.evidence.intents), 2)

    def test_registration_exhausts_freshness(self):
        lab = Lab()
        lab.boundary()
        lab.rows(31)
        lab.delay = 3 * S + 1
        lab.control.guard("register")
        wait = lab.review().account.durations.waits[0]
        self.assertEqual(wait.reasons, ("late_gap",))
        self.assertEqual(wait.after_ready_ns, 3 * S + 1)

    def test_outer_budget_before_registration(self):
        lab = Lab(before=73 * S + 2)
        lab.boundary()
        lab.rows(31)
        lab.t += 1
        lab.control.guard("register")
        wait = lab.review().account.durations.waits[0]
        self.assertEqual(wait.reasons, ("outer_limit",))
        self.assertFalse(wait.wrote_intent)

    def test_external_faults_are_ordered(self):
        lab = Lab()
        lab.boundary()
        lab.enough = False
        lab.control.guard("watch", ("supervision",))
        result = lab.review()
        wait = result.account.durations.waits[0]
        self.assertEqual(wait.reasons, ("supervision", "budget"))
        self.assertEqual(wait.elapsed_ns, 0)

    def test_identity_throws_after_ready(self):
        lab = Lab()

        def validate(index, prior):
            if lab.control.phase == "watch":
                raise LookupError("missing prior")
            return lab.validate(index, prior)

        with self.assertRaisesRegex(LookupError, "missing prior"):
            lab.drive(validate)
        result = lab.review()
        self.assertEqual(result.account.durations.waits[0].reasons, ("supervision",))
        self.assertEqual(lab.starts, ["P01F"])

    def test_loss_during_external_validation_preempts_guard(self):
        lab = Lab()

        def validate(index, prior):
            if lab.control.phase == "watch":
                lab.row(temperature=85.0)
                return ("identity",)
            return lab.validate(index, prior)

        with self.assertRaises(Halted):
            lab.drive(validate)
        result = lab.review()
        self.assertEqual(lab.starts, ["P01F"])
        wait = result.account.durations.waits[0]
        self.assertEqual(wait.reasons, ("health", "lost"))
        self.assertFalse(wait.wrote_intent)
        self.assertEqual(result.late_validation_faults, ("identity",))

    def test_probe_exception_after_fatal_row_stays_visible(self):
        lab = Lab()

        def validate(index, prior):
            if index:
                lab.row(free=100.0)
                lab.row()
                raise OSError("prior receipt")
            return lab.validate(index, prior)

        with self.assertRaisesRegex(OSError, "prior receipt"):
            lab.drive(validate)
        result = lab.review()
        self.assertEqual(result.late_validation_faults, ("supervision",))
        self.assertIsNone(result.account.shadows[0].probe_delay_ns)
        wait = result.account.durations.waits[0]
        self.assertEqual((wait.elapsed_ns, wait.reasons), (S, ("health", "space")))

    def test_duplicate_late_fault_is_rejected(self):
        lab = Lab()
        lab.boundary(probe=False)
        lab.row(temperature=85.0)
        lab.control.guard("probe", ("identity",))
        with self.assertRaisesRegex(ValueError, "unrelated validation"):
            lab.control.guard("probe", ("identity",))

    def test_wrong_late_validation_cannot_claim_a_terminal_row(self):
        for probe, count, wrong in (
            (False, 0, "register"),
            (True, 0, "register"),
            (True, 31, "probe"),
        ):
            lab = Lab()
            lab.boundary(probe=probe)
            lab.rows(count)
            lab.row(temperature=85.0)
            with self.assertRaisesRegex(ValueError, "unrelated validation"):
                lab.control.guard(wrong, ("seal",))
            self.assertFalse(lab.control.diagnostic()["late_validation_faults"])

    def test_no_retry_after_session_raised(self):
        lab = Lab()

        def fail(_intent, name, _healthy):
            lab.starts.append(name)
            raise OSError("directory occupied")

        with self.assertRaisesRegex(OSError, "directory occupied"):
            lab.drive(session=fail)
        result = lab.review()
        self.assertEqual(result.account.outcome, "child_incomplete")
        self.assertEqual(lab.starts, ["P01F"])
        self.assertTrue(result.takes[0].released)
        self.assertFalse(result.account.starts)

    def test_release_refused_on_new_loss(self):
        lab = Lab()
        lab.first()
        lab.row(free=12287.0)
        lab.row()
        self.assertIsNone(lab.control.take())
        result = lab.review()
        self.assertFalse(result.takes[0].released)
        self.assertEqual(result.initial.first_fatal.causes, ("health", "space"))

    def test_child_health_monitor_does_not_require_idle(self):
        lab = Lab()
        lab.first()
        lab.control.take()
        lab.row(busy=100.0, free=12288.0)
        self.assertTrue(lab.control.healthy())
        lab.row(temperature=85.0)
        self.assertFalse(lab.control.healthy())
        self.assertEqual(lab.close().evidence.closing.outcome, "error")

    def test_no_duplicate_release(self):
        lab = Lab()
        lab.first()
        lab.control.take()
        with self.assertRaises(ValueError):
            lab.control.take()
        self.assertEqual(lab.control.phase, "error")

    def test_row_cannot_follow_a_tied_guard(self):
        lab = Lab()
        lab.boundary()
        lab.t += 1
        lab.control.guard("watch")
        with self.assertRaises(ValueError):
            lab.row(0)
        self.assertTrue(lab.control.diagnostic()["broken"])

    def test_claim_short_write_is_indeterminate(self):
        lab = Lab()
        lab.broken = "claim"
        with self.assertRaisesRegex(ValueError, "operation write"):
            lab.first()
        self.assertFalse(lab.control.diagnostic()["intents"])
        self.assertFalse(lab.journal.getvalue().endswith(b"\n"))
        with self.assertRaises(ValueError):
            lab.control.take()

    def test_written_short_write_keeps_intent(self):
        lab = Lab()
        lab.broken = "written"
        with self.assertRaisesRegex(ValueError, "operation write"):
            lab.first()
        self.assertEqual(lab.control.diagnostic()["intents"][0]["index"], 0)
        self.assertEqual(lab.control.phase, "error")

    def test_short_guard_and_sample_have_attempted_counts(self):
        for channel, attempted, completed in (
            ("row", "board_attempted", "received"),
            ("check", "checks_attempted", "checks_completed"),
        ):
            lab = Lab()
            lab.broken = channel
            with self.assertRaisesRegex(ValueError, "receiver write"):
                lab.admit()
            facts = lab.control.diagnostic()
            self.assertEqual(facts[attempted], facts[completed] + 1)
            self.assertTrue(facts["broken"])
