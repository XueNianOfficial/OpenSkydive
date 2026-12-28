"""Artificial worker and supervisor failures. All steps are in-memory callbacks."""

from dataclasses import FrozenInstanceError, replace
from itertools import product
from unittest import TestCase

from openskydive.session_wait.finalize import (
    HOST,
    WORKER,
    Fault,
    Finalizer,
    Progress,
    WorkerRecord,
    inspect_worker,
)
from openskydive.session_wait.streams import pin

START = "a" * 64
CHECK = "b" * 64
EXIT = "c" * 64


def exercise(finalizer, phases, failures, seen):
    def call(phase):
        def attempt(prefix):
            seen.append((phase, prefix))
            if phase in failures:
                raise failures[phase]
            return True

        return attempt

    return finalizer.run(**{k: call(k) for k in reversed(phases)})


def record(**overrides):
    return replace(
        WorkerRecord(Progress("worker", WORKER[:-1]), START, CHECK, CHECK, EXIT),
        **overrides,
    )


def inspect(value, **overrides):
    expected = {
        "start": START,
        "recorded": pin(value),
        "observed_exit": EXIT,
        "exit_code": 0,
    }
    return inspect_worker(value, **(expected | overrides))


class Finalization(TestCase):
    def check_combinations(self, role, phases):
        for mask in product((False, True), repeat=len(phases)):
            bad = [s for s, fail in zip(phases, mask, strict=True) if fail]
            faults = {s: ValueError(f"{s} failed") for s in bad}
            f = Finalizer(role)
            seen = []
            if faults:
                with self.assertRaises(ValueError) as caught:
                    exercise(f, phases, faults, seen)
                self.assertIs(caught.exception, faults[bad[0]])
                self.assertEqual(f.report.primary.phase, bad[0])
                self.assertFalse(f.report.passed)
            else:
                self.assertEqual(exercise(f, phases, faults, seen), f.report)
                self.assertTrue(f.report.passed)
                self.assertIsNone(f.report.primary)
            self.assertEqual([p for p, _ in seen], list(phases))
            self.assertEqual([e.phase for e in f.report.errors], bad)
            for i, (_, prefix) in enumerate(seen):
                self.assertEqual(prefix.attempted, phases[:i])
                self.assertFalse(prefix.passed)
                self.assertEqual(
                    [e.phase for e in prefix.errors],
                    [s for s in phases[:i] if s in bad],
                )
            for error in f.report.errors:
                self.assertEqual(error.message, f"{error.phase} failed")
                self.assertEqual(error.kind, "ValueError")
                self.assertEqual(error.frames[-1][2], "attempt")
            with self.assertRaisesRegex(ValueError, "already attempted"):
                exercise(f, phases, {}, seen)
            self.assertEqual(len(seen), len(phases))

    def test_every_worker_failure_combination(self):
        self.check_combinations(
            "worker", ("collect", "interpreter", "seal", "worker_record")
        )

    def test_every_host_failure_combination(self):
        self.check_combinations(
            "host", ("supervise", "job_record", "summary", "inputs", "host_record")
        )

    def test_collection_failure_precedes_cleanup_and_report_errors(self):
        f = Finalizer("worker")
        original = ValueError("lost admission")
        seen = []
        with self.assertRaises(ValueError) as cm:
            exercise(
                f,
                WORKER,
                {
                    "collect": original,
                    "interpreter": KeyError("final_interpreter"),
                    "seal": TimeoutError("late exit"),
                    "worker_record": OSError("write failed"),
                },
                seen,
            )
        self.assertIs(cm.exception, original)
        self.assertEqual(f.report.attempted, WORKER)
        self.assertEqual(
            [e.kind for e in f.report.errors],
            ["ValueError", "KeyError", "TimeoutError", "OSError"],
        )
        self.assertEqual(seen[-1][1].errors, f.report.errors[:-1])

    def test_interrupt_is_re_raised_after_last_attempt(self):
        for cause in (KeyboardInterrupt(), SystemExit(0), GeneratorExit()):
            f = Finalizer("worker")
            seen = []
            with self.assertRaises(type(cause)) as cm:
                exercise(f, WORKER, {"collect": cause, "seal": OSError()}, seen)
            self.assertIs(cm.exception, cause)
            self.assertEqual(f.report.attempted, WORKER)
            self.assertEqual(f.report.primary.kind, type(cause).__name__)
            self.assertFalse(f.report.passed)

    def test_unprintable_error_does_not_skip_cleanup(self):
        class Bad(Exception):
            def __str__(self):
                raise ValueError("bad message")

        cause = Bad()
        f = Finalizer("host")
        with self.assertRaises(Bad) as cm:
            exercise(f, HOST, {"supervise": cause, "inputs": Bad()}, [])
        self.assertIs(cm.exception, cause)
        self.assertEqual(f.report.attempted, HOST)
        self.assertEqual(f.report.primary.message, "<exception message unavailable>")
        self.assertEqual(len(f.report.errors), 2)

    def test_none_false_and_truthy_non_boolean_fail_closed(self):
        f = Finalizer("worker")
        with self.assertRaisesRegex(ValueError, "unconfirmed collect"):
            f.run(
                collect=lambda _: None,
                interpreter=lambda _: False,
                seal=lambda _: 1,
                worker_record=lambda _: "yes",
            )
        self.assertEqual(tuple(e.phase for e in f.report.errors), WORKER)

    def test_cannot_retry_on_reentrant_callback(self):
        f = Finalizer("worker")
        with self.assertRaisesRegex(ValueError, "already attempted"):
            f.run(
                collect=lambda _: f.run(),
                interpreter=lambda _: True,
                seal=lambda _: True,
                worker_record=lambda _: True,
            )
        self.assertEqual(f.report.attempted, WORKER)
        self.assertEqual(len(f.report.errors), 1)

    def test_missing_handler_prevents_all_work(self):
        f = Finalizer("worker")
        seen = []
        with self.assertRaisesRegex(ValueError, "all handlers"):
            f.run(collect=seen.append)
        self.assertEqual(seen, [])
        self.assertEqual(f.report, Progress("worker"))
        with self.assertRaisesRegex(ValueError, "already attempted"):
            exercise(f, WORKER, {}, seen)
        self.assertEqual(seen, [])

    def test_original_traceback_survives_multiple_failures(self):
        f = Finalizer("host")
        cause = OSError("supervisor")
        try:
            exercise(f, HOST, {"supervise": cause, "summary": ValueError()}, [])
        except OSError as exc:
            self.assertIs(exc, cause)
            tb = exc.__traceback__
            while tb.tb_next:
                tb = tb.tb_next
            frame = tb.tb_frame.f_code
            self.assertEqual(
                f.report.primary.frames[-1],
                (frame.co_filename, tb.tb_lineno, "attempt"),
            )
        else:
            self.fail("primary exception was suppressed")

    def test_duplicate_unreached_and_reordered_faults(self):
        x = Fault("collect", "Test", "one", (("example", 1, "attempt"),))
        y = replace(x, phase="interpreter")
        for errors in ((x, x), (y, x), (replace(x, phase="summary"),)):
            with self.assertRaises(ValueError):
                Progress("worker", WORKER, errors)
        with self.assertRaises(ValueError):
            Progress("worker", WORKER[:1], (y,))
        with self.assertRaises(ValueError):
            Progress("worker", ("interpreter",))
        with self.assertRaises(FrozenInstanceError):
            x.phase = "seal"


class OuterReview(TestCase):
    def test_completed_worker_needs_three_independent_matches(self):
        result = inspect(record())
        self.assertTrue(result.passed)
        self.assertIsNone(result.primary)
        self.assertEqual(result.failed, ())
        self.assertTrue(result.interpreter_matches and result.exit_matches)

    def test_first_error_still_visible_with_missing_final_interpreter(self):
        seen = []
        with self.assertRaises(ValueError):
            exercise(
                Finalizer("worker"),
                WORKER,
                {"collect": ValueError(), "interpreter": LookupError()},
                seen,
            )
        value = record(progress=seen[-1][1], final_interpreter=None)
        result = inspect(value, exit_code=1)
        self.assertEqual(result.primary, "collect")
        self.assertEqual(result.failed, ("collect", "interpreter"))
        self.assertFalse(result.passed or result.interpreter_matches)
        self.assertTrue(result.exit_matches)

    def test_two_missing_interpreters_do_not_match(self):
        for fields in (
            {"interpreter": None, "final_interpreter": None},
            {"interpreter": None},
            {"final_interpreter": None},
            {"final_interpreter": "e" * 64},
        ):
            result = inspect(record(**fields))
            self.assertFalse(result.passed or result.interpreter_matches)
            self.assertTrue(result.exit_matches)

    def test_missing_or_altered_series_exit_does_not_pass(self):
        for stored, seen in ((None, None), (EXIT, None), (None, EXIT), (CHECK, EXIT)):
            result = inspect(record(series_exit=stored), observed_exit=seen)
            self.assertFalse(result.passed or result.exit_matches)
            self.assertTrue(result.interpreter_matches)

    def test_matching_fingerprints_cannot_erase_reported_failures(self):
        for phase in WORKER[:-1]:
            failure = Fault(phase, "Error", "", (("example", 1, "hook"),))
            value = record(progress=Progress("worker", WORKER[:-1], (failure,)))
            result = inspect(value)
            self.assertFalse(result.passed)
            self.assertEqual(result.primary, phase)
            self.assertEqual(result.interpreter_matches, phase != "interpreter")
            self.assertEqual(result.exit_matches, phase != "seal")

    def test_changed_start_worker_or_missing_record(self):
        for overrides in (
            {"start": "e" * 64},
            {"recorded": CHECK},
            {"exit_code": False},
            {"observed_exit": "short"},
        ):
            with self.assertRaises(ValueError):
                inspect(record(), **overrides)
        with self.assertRaises(ValueError):
            inspect_worker(
                None, start=START, recorded=CHECK, observed_exit=EXIT, exit_code=0
            )

    def test_nonzero_and_unknown_exit_do_not_pass(self):
        for code in (1, -1, None):
            result = inspect(record(), exit_code=code)
            self.assertFalse(result.passed or result.clean_exit)

    def test_wrong_side_or_self_attested_last_write(self):
        for p in (
            Progress("host", HOST[:-1]),
            Progress("worker", WORKER[:-2]),
            Progress("worker", WORKER),
        ):
            with self.assertRaises(ValueError):
                record(progress=p)
