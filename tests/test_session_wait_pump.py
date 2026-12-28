"""Manual delivery and EOF with an in-memory pipe and a synchronous thread double."""

from dataclasses import replace
from io import BytesIO
from unittest import TestCase

from test_session_wait_control import Lab

from openskydive.session_wait.operations import inspect_operations
from openskydive.session_wait.pump import MAX_LINE, Pump, reading

GOOD = b"15, 300, 20480, 84, 9.85\r\n"


class Pipe(BytesIO):
    def __init__(self, lab, data):
        super().__init__(data)
        self.lab = lab

    def readline(self, limit):
        assert limit == MAX_LINE
        self.lab.t += 1
        return super().readline(limit)


class Sampler:
    def __init__(self, lab, data):
        self.stdout = Pipe(lab, data)
        self.status = None
        self.events = []
        self.fail = ()

    def poll(self):
        return self.status

    def action(self, name):
        self.events.append(name)
        if name in self.fail:
            raise OSError(name)

    def terminate(self):
        self.action("stop")
        self.status = 1

    def wait(self, *, timeout):
        assert timeout == 5
        self.action("wait")
        return self.status


class Manual:
    def __init__(self, *, target, name, daemon):
        assert name and daemon
        self.target = target
        self.running = self.blocked = False

    def start(self):
        self.running = True

    def is_alive(self):
        return self.running

    def join(self, *, timeout):
        assert timeout == 5
        if self.running and not self.blocked:
            self.target()
            self.running = False


def at_shutdown(data=GOOD):
    lab = Lab()
    sampler = Sampler(lab, data)
    pump = Pump(sampler)
    lab.control._alive = pump.alive
    pump.start(lab.control, thread=Manual)
    lab.first()
    lab.control.take()
    return lab, sampler, pump


class Format(TestCase):
    def test_crlf_and_lf_preserve_values(self):
        for buf in GOOD, GOOD.replace(b"\r", b""):
            self.assertEqual(reading(buf), (15.0, 300.0, 20480.0, 84.0, 9.85))

    def test_reject_partial_or_oversized_line(self):
        for buf in b"", GOOD[:-1], GOOD[:-2], GOOD.ljust(MAX_LINE - 1) + b"\n":
            with self.assertRaises(ValueError):
                reading(buf)

    def test_reject_spurious_fields_and_invalid_numbers(self):
        for buf in (
            b"15, 300, 20480, 84\n",
            b"15, 300, 20480, 84, 9, 9\n",
            b"nan, 2, 3, 4, 5\n",
            b"15, 300, [N/A], 0, 0\n",
            b"101, 1, 0, 1, 0\n",
            b"0, 0, 0, 1, 0\n",
            b"0, 0, 1, -1, 0\n",
            b"1, 1, 1, 1, " + b"9" * 320 + b"\n",
        ):
            with self.assertRaises(ValueError):
                reading(buf)


class Lifecycle(TestCase):
    def test_normal_stop_and_late_rows(self):
        lab, process, pump = at_shutdown(GOOD * 2)
        capture = pump.close()
        report = inspect_operations(**lab.blobs(capture))
        self.assertTrue(pump.shutdown.complete)
        self.assertEqual(process.events, ["stop", "wait"])
        self.assertEqual(report.initial.received, 33)
        self.assertEqual(report.initial.visible_at_stop, 31)
        self.assertFalse(pump.alive())
        self.assertTrue(process.stdout.closed)

    def test_drain_does_not_reopen_eligibility(self):
        lab, _, pump = at_shutdown(b"100, 10, 0, 90, 1\n")
        report = inspect_operations(**lab.blobs(pump.close()))
        self.assertIsNone(report.initial.first_fatal)
        self.assertEqual(report.initial.received, 32)
        self.assertEqual(report.account.outcome, "child_incomplete")

    def test_unrequested_eof_remains_an_error(self):
        lab, process, pump = at_shutdown(b"")
        pump._thread.target()
        pump._thread.running = False
        with self.assertRaisesRegex(ValueError, "before requested stop"):
            pump.close()
        self.assertEqual(pump.shutdown.errors[0][0], "receiver")
        self.assertTrue(process.stdout.closed)
        self.assertTrue(lab.control.diagnostic()["broken"])

    def test_corrupt_drain_preserves_private_bytes(self):
        lab, _, pump = at_shutdown(GOOD + b"truncated")
        with self.assertRaisesRegex(ValueError, "torn"):
            pump.close()
        self.assertEqual(pump.failure_line, b"truncated".hex())
        self.assertFalse(pump.shutdown.complete)
        self.assertTrue(lab.control.diagnostic()["broken"])

    def test_sampler_disappeared(self):
        _, process, pump = at_shutdown()
        process.status = 0
        with self.assertRaisesRegex(ValueError, "incomplete monitor"):
            pump.close()
        self.assertEqual(process.events, ["wait"])
        self.assertFalse(pump.shutdown.alive)
        self.assertFalse(pump.capture.evidence.closing.sampler_alive_at_stop)

    def test_cleanup_attempts_survive_terminate_failure(self):
        _, process, pump = at_shutdown()
        process.fail = ("stop", "wait")
        with self.assertRaisesRegex(OSError, "stop"):
            pump.close()
        self.assertEqual(process.events, ["stop", "wait"])
        self.assertTrue(process.stdout.closed)
        self.assertEqual(
            [key for key, _ in pump.shutdown.errors],
            ["terminate_sampler", "wait_sampler"],
        )
        self.assertFalse(pump.shutdown.complete)

    def test_unjoined_receiver_cannot_seal_or_close_pipe(self):
        lab, process, pump = at_shutdown()
        pump._thread.blocked = True
        with self.assertRaisesRegex(ValueError, "incomplete monitor"):
            pump.close()
        self.assertFalse(process.stdout.closed)
        self.assertFalse(lab.control.diagnostic()["closed"])
        self.assertIsNone(pump.capture)

    def test_wait_error_survives_torn_drain_and_capture_failure(self):
        _, process, pump = at_shutdown(b"truncated")
        process.fail = ("wait",)
        with self.assertRaisesRegex(OSError, "wait"):
            pump.close()
        self.assertEqual(
            [key for key, _ in pump.shutdown.errors],
            ["wait_sampler", "receiver", "capture"],
        )
        self.assertTrue(pump.shutdown.pipe_closed)
        self.assertFalse(pump.shutdown.complete)
        self.assertIsNone(pump.capture)

    def test_partial_thread_start_cannot_close_the_pipe(self):
        class Interrupted(Manual):
            def start(self):
                self.running = self.blocked = True
                raise RuntimeError("interrupted startup")

        lab = Lab()
        process = Sampler(lab, GOOD)
        pump = Pump(process)
        with self.assertRaisesRegex(RuntimeError, "interrupted startup"):
            pump.start(lab.control, thread=Interrupted)
        with self.assertRaisesRegex(ValueError, "incomplete monitor"):
            pump.close()
        self.assertFalse(process.stdout.closed)
        self.assertFalse(pump.shutdown.joined)
        self.assertIsNone(pump.capture)

    def test_unknown_thread_state_prevents_pipe_close(self):
        _, process, pump = at_shutdown()

        def state():
            raise OSError("no status")

        pump._thread.is_alive = state
        with self.assertRaisesRegex(OSError, "no status"):
            pump.close()
        self.assertFalse(process.stdout.closed)
        self.assertIsNone(pump.capture)
        self.assertIn("thread_state", [k for k, _ in pump.shutdown.errors])

    def test_other_exit_code_after_an_apparent_stop(self):
        for code in (0, 2):
            _, process, pump = at_shutdown()
            process.terminate = lambda p=process, rc=code: setattr(p, "status", rc)
            with self.assertRaisesRegex(ValueError, "incomplete monitor"):
                pump.close()
            self.assertFalse(pump.shutdown.complete)
            self.assertFalse(pump.capture.evidence.closing.receiver_clean)

    def test_shutdown_is_one_shot(self):
        lab, process, pump = at_shutdown()
        pump.close()
        with self.assertRaises(ValueError):
            pump.close()
        with self.assertRaises(ValueError):
            pump.start(lab.control, thread=Manual)
        self.assertEqual(process.events, ["stop", "wait"])

    def test_shutdown_flags_require_boolean(self):
        _, _, pump = at_shutdown()
        pump.close()
        for key in ("alive", "joined", "eof", "pipe_closed", "stop_requested"):
            with self.assertRaises(ValueError):
                replace(pump.shutdown, **{key: 1})
