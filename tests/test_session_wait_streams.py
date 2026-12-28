"""In-memory receiver examples. No sampling, timing, subprocess or disk I/O."""

from dataclasses import asdict, replace
from hashlib import sha256
from io import BytesIO
from unittest import TestCase

from openskydive.session_wait.streams import (
    Check,
    Closing,
    Opening,
    Recorder,
    Sample,
    Stamp,
    line,
    pin,
    restore,
)


def record(channel, entries):
    sink = BytesIO()
    writer = Recorder(channel, sink.write)
    for item in entries:
        writer.append(item)
    return sink.getvalue(), writer.close()


def sample(i):
    return Sample(i, i * 10, 15.0, 600.0, 20480.0, 84.0, 52.4)


class Receiver(TestCase):
    def test_append_tally_at_receiver(self):
        target = BytesIO()
        w = Recorder("board", target.write)
        data = b""
        for i in range(1, 6):
            w.append(sample(i))
            data += line(asdict(sample(i)))
            self.assertEqual(w.count, i)
            self.assertEqual(data, target.getvalue())
        self.assertEqual(
            w.close(), Stamp("board", 5, len(data), 10, 50, sha256(data).hexdigest())
        )

    def test_cannot_append_or_close_twice(self):
        w = Recorder("board", BytesIO().write)
        w.append(sample(1))
        w.close()
        with self.assertRaises(ValueError):
            w.append(sample(2))
        with self.assertRaises(ValueError):
            w.close()

    def test_send_exceptions_cannot_be_retried(self):
        def sink(_):
            raise OSError("example")

        w = Recorder("board", sink)
        with self.assertRaises(OSError):
            w.append(sample(1))
        self.assertEqual(w.count, 1)
        with self.assertRaises(ValueError):
            w.append(sample(2))
        with self.assertRaises(ValueError):
            w.close()

    def test_short_write_and_ambiguous_count(self):
        for sink in (lambda b: len(b) - 1, lambda _: True, lambda b: float(len(b))):
            w = Recorder("board", sink)
            with self.assertRaises(ValueError):
                w.append(sample(1))
            with self.assertRaises(ValueError):
                w.close()

    def test_zero_missing_repeated_and_reversed_serial(self):
        with self.assertRaises(ValueError):
            sample(0)
        for first, second in ((2, 3), (1, 1), (1, 3), (3, 2)):
            with self.assertRaises(ValueError):
                record("board", (sample(first), sample(second)))

    def test_original_times_must_strictly_increase(self):
        for at in (9, 10):
            with self.assertRaises(ValueError):
                record("board", (sample(1), replace(sample(2), at=at)))

    def test_equal_guard_times_keep_distinct_serials(self):
        g = Check(1, 10, 1, "watch", 1)
        _, stamp = record("checks", (g, replace(g, serial=2)))
        self.assertEqual(stamp.count, 2)
        with self.assertRaises(ValueError):
            record("checks", (g, replace(g, serial=2, at=9)))

    def test_no_channel_substitution(self):
        with self.assertRaises(ValueError):
            record("checks", (sample(1),))
        with self.assertRaises(ValueError):
            record("raw", ())
        with self.assertRaises(ValueError):
            Recorder("board", None)

    def test_wrong_type_and_nonfinite_readings(self):
        for key in ("busy", "used", "free", "temperature", "power"):
            for v in (True, 0, -0.01, float("inf"), float("nan"), "5"):
                with self.assertRaises(ValueError):
                    replace(sample(1), **{key: v})

    def test_out_of_range_board_input(self):
        for fields in (
            {"busy": 100.000001},
            {"free": 0.0, "used": 0.0},
            {"used": 1e308, "free": 1e308},
            {"at": True},
            {"serial": 1.0},
        ):
            with self.assertRaises(ValueError):
                replace(sample(1), **fields)

    def test_study_and_plan_scope(self):
        op = Opening("a" * 64, 0, 70)
        for fields in (
            {"study": "force01"},
            {"format": "unknown"},
            {"manifest": "F" * 64},
            {"schedule": "a" * 64},
            {"before": 2700 * 10**9 + 1},
            {"origin": False},
            {"before": 0},
        ):
            with self.assertRaises(ValueError):
                replace(op, **fields)

    def test_per_phase_check_payload(self):
        c = Check(1, 10, 1, "watch", 1)
        for fields in (
            {"serial": True},
            {"cursor": 0},
            {"index": 0},
            {"index": 24},
            {"phase": "probe"},
            {"phase": "finish", "index": 0},
            {"phase": "exit", "old_pass": True},
            {"phase": "first", "old_pass": True},
            {"phase": "launch"},
            {"previous": "a" * 64},
            {"written": 11},
            {"old_pass": False},
            {"cpu": (1, 0, 1)},
            {"faults": ("budget", "monitor")},
            {"faults": ("seal", "seal")},
            {"faults": ("cpu",)},
            {"phase": "register", "written": 9},
            {"phase": "register", "faults": ("identity",), "written": 10},
        ):
            with self.assertRaises(ValueError):
                replace(c, **fields)

    def test_cpu_validity_including_scalar_types(self):
        c = Check(1, 10, 1, "cold", 1, cpu=(1, 0, 1))
        for cpu in (None, [], (1, 0), (False, 0, 1), (1, 3, 2), (1, 0, 0), (0, 0, 1)):
            with self.assertRaises(ValueError):
                replace(c, cpu=cpu)


class RawEvidence(TestCase):
    def setUp(self):
        self.op = Opening("b" * 64, 35, 100)
        self.samples = tuple(map(sample, (1, 2, 3)))
        self.guards = (
            Check(1, 20, 2, "cold", 1, cpu=(20, 65, 100)),
            Check(2, 30, 3, "cold", 2, cpu=(10, 64, 100)),
        )
        self.board, b = record("board", self.samples)
        self.checks, c = record("checks", self.guards)
        self.end = Closing(
            pin(self.op), b, c, "cold_limit", 40, 50, True, True, True, True
        )

    def read(self, *, board=None, checks=None, end=None, **overrides):
        end = self.end if end is None else end
        pins = {"opened": pin(self.op), "closed": pin(end)}
        return restore(
            self.op,
            end,
            self.board if board is None else board,
            self.checks if checks is None else checks,
            **(pins | overrides),
        )

    def revised(self, raw, channel):
        stamp = getattr(self.end, channel)
        update = replace(stamp, size=len(raw), sha256=sha256(raw).hexdigest())
        return replace(self.end, **{channel: update})

    def test_byte_exact_restore_despite_ineligible_initial_screen(self):
        self.assertEqual(self.read(), (self.samples, self.guards))

    def test_externally_pinned_opening_and_closing(self):
        for arg in ("opened", "closed"):
            with self.assertRaises(ValueError):
                self.read(**{arg: "2" * 64})
        with self.assertRaises(ValueError):
            self.read(end=replace(self.end, opening="2" * 64))

    def test_processed_data_cannot_replace_initial_count_or_hash(self):
        first, _, last = self.samples
        shortened, stamp = record("board", (first, replace(last, serial=2)))
        with self.assertRaises(ValueError):
            self.read(board=shortened)
        with self.assertRaises(ValueError):
            self.read(
                board=shortened,
                end=replace(self.end, board=stamp),
                closed=pin(self.end),
            )

    def test_byte_mutation_below_decision_threshold(self):
        altered = self.board.replace(b"52.4", b"52.3")
        self.assertNotEqual(altered, self.board)
        with self.assertRaises(ValueError):
            self.read(board=altered)

    def test_order_or_line_changes_even_under_new_summary(self):
        first, second, third = self.board.splitlines(keepends=True)
        for data in (
            second + first + third,
            first + first + third,
            self.board.replace(b'"serial":2', b'"serial":4'),
            self.board.replace(b'"at":20', b'"at":10'),
            self.board.rstrip(b"\n"),
            self.board.replace(b"\n", b"\r\n"),
            self.board.replace(b'"busy":15.0', b'"busy":15.00'),
            self.board.replace(b'"busy":15.0', b'"busy":16.0,"busy":15.0'),
            self.board.replace(b'"temperature":84.0', b'"temperature":true'),
            self.board.replace(b'"power":52.4', b'"power":NaN'),
        ):
            with self.assertRaises(ValueError):
                self.read(board=data, end=self.revised(data, "board"))

    def test_omitted_defaults_and_extra_fields_are_refused(self):
        for data in (
            self.checks.replace(b'"faults":[],', b""),
            self.checks.replace(b'"index":1,', b'"index":1,"extra":0,'),
            self.checks.replace(b'"cpu":[', b'"other":['),
            self.checks.replace(b'"written":null', b'"written":false'),
        ):
            self.assertNotEqual(data, self.checks)
            with self.assertRaises(ValueError):
                self.read(checks=data, end=self.revised(data, "checks"))

    def test_hole_in_check_ordinals(self):
        data = self.checks.replace(b'"serial":2', b'"serial":3')
        with self.assertRaises(ValueError):
            self.read(checks=data, end=self.revised(data, "checks"))

    def test_rejected_receiver_endings(self):
        for k in (
            "sampler_alive_at_stop",
            "sampler_reaped",
            "receiver_joined",
            "receiver_clean",
        ):
            with self.assertRaises(ValueError):
                self.read(end=replace(self.end, **{k: False}))
            with self.assertRaises(ValueError):
                replace(self.end, **{k: 1})
        with self.assertRaises(ValueError):
            self.read(end=replace(self.end, outcome="error"))

    def test_misplaced_stream_endpoints(self):
        for channel in ("board", "checks"):
            stamp = getattr(self.end, channel)
            for fields in ({"first_ns": 9}, {"last_ns": 31}, {"count": 1}):
                end = replace(self.end, **{channel: replace(stamp, **fields)})
                with self.assertRaises(ValueError):
                    self.read(end=end)

    def test_rows_flushed_at_close_keep_original_times(self):
        data, stamp = record("board", (*self.samples, replace(sample(4), at=50)))
        self.assertEqual(
            self.read(board=data, end=replace(self.end, board=stamp))[0][-1].at, 50
        )
        with self.assertRaises(ValueError):
            self.read(board=data, end=replace(self.end, board=stamp, ended=49))
        with self.assertRaises(ValueError):
            self.read(end=replace(self.end, stopping=29))

    def test_swapped_channels(self):
        with self.assertRaises(ValueError):
            replace(self.end, board=self.end.checks, checks=self.end.board)
        with self.assertRaises(ValueError):
            self.read(board=self.checks, checks=self.board)

    def test_empty_stream_cannot_establish_admission(self):
        data, stamp = record("board", ())
        with self.assertRaises(ValueError):
            self.read(board=data, end=replace(self.end, board=stamp))
