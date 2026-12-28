"""Artificial examples of host observation times. No clock, device or study data."""

from bisect import bisect_right
from unittest import TestCase

from admission_span import COLD, FRESH, SECOND, lost_admission, suffix

SOURCE = "artificial_fixture"
STEP = SECOND // 4
LIFE = (31 * SECOND, 33 * SECOND, 45 * SECOND)


def flags(stop=184):
    return [[i * STEP, True, True, True] for i in range(stop + 1)]


def checkpoints(rows, final=183 * STEP):
    return [
        (at, bisect_right([r[0] for r in rows], at))
        for at in (30 * SECOND, 182 * STEP, final)
    ]


def analyze(rows, final=183 * STEP):
    return lost_admission(rows, checkpoints(rows, final), LIFE)


class ArtificialAdmission(TestCase):
    def test_busy_during_own_session_breaks_next_launch(self):
        rows = flags()
        rows[144][1] = False
        result = analyze(rows)
        self.assertEqual(result["first_launch_tail_ns"], 30 * SECOND)
        self.assertEqual(result["second_check_tail_ns"], 38 * STEP)
        self.assertEqual(result["scheduled_overlap_ns"], 10 * SECOND)
        self.assertEqual(result["lifetime_overlap_ns"], 14 * SECOND)
        self.assertEqual(result["observations_between_checks"], 63)
        self.assertEqual(
            result["resets"],
            [
                {
                    "phase": "scheduled",
                    "reasons": ["busy"],
                    "inside_lookback": True,
                    "through_session_exit_check": True,
                    "age_at_last_check_ns": 39 * STEP,
                    "relative_to_t0_ns": 3 * SECOND,
                }
            ],
        )

    def test_identical_suffix_can_come_from_a_different_reason(self):
        a, b = flags(), flags()
        a[145][1] = b[145][2] = False
        x, y = analyze(a), analyze(b)
        self.assertEqual(x["second_check_tail_ns"], y["second_check_tail_ns"])
        self.assertEqual(x["resets"][0]["reasons"], ["busy"])
        self.assertEqual(y["resets"][0]["reasons"], ["space"])

    def test_multiple_reasons_count_as_one_row(self):
        rows = flags()
        rows[140][1:] = [False, False, False]
        (reset,) = analyze(rows)["resets"]
        self.assertEqual(reset["reasons"], ["busy", "space", "health"])

    def test_last_unhealthy_check_rejected(self):
        rows = flags()
        rows[183][3] = False
        with self.assertRaisesRegex(ValueError, "unbound resource"):
            analyze(rows)

    def test_just_after_exit_observation(self):
        rows = flags()
        rows[181][1] = False
        (reset,) = analyze(rows)["resets"]
        self.assertEqual(reset["phase"], "post_exit")
        self.assertTrue(reset["through_session_exit_check"])

    def test_newest_sample_is_busy(self):
        rows = flags()
        rows[183][1] = False
        result = analyze(rows)
        self.assertIsNone(result["second_check_tail_ns"])
        (reset,) = result["resets"]
        self.assertEqual(reset["phase"], "after_check")
        self.assertFalse(reset["through_session_exit_check"])

    def test_later_sample_cannot_repair_prefix(self):
        rows = flags(400)
        rows[136][1] = False
        self.assertEqual(analyze(rows), analyze(rows[:184]))
        self.assertGreater(suffix(rows, len(rows)), COLD)

    def test_later_sample_cannot_invalidate_prefix(self):
        rows = flags()
        rows[184][1] = False
        with self.assertRaisesRegex(ValueError, "failed check"):
            analyze(rows)

    def test_exactly_three_seconds_is_contiguous(self):
        rows = flags()
        del rows[141:152]
        self.assertEqual(rows[141][0] - rows[140][0], FRESH)
        self.assertEqual(suffix(rows, len(rows)), rows[-1][0])

    def test_gap_discards_first_good_row_after_gap(self):
        rows = flags()
        del rows[141:153]
        result = analyze(rows)
        self.assertEqual(result["resets"][0]["reasons"], ["gap"])
        self.assertEqual(result["second_check_tail_ns"], (183 - 154) * STEP)

    def test_reset_just_outside_lookback(self):
        rows = flags(260)
        rows[140][1] = False
        final = 260 * STEP
        rows[140][0] -= 1
        v = analyze(rows, final)
        self.assertFalse(v["resets"][0]["inside_lookback"])
        self.assertEqual(v["second_check_tail_ns"], COLD - STEP)
        self.assertEqual(v["scheduled_overlap_ns"], 8 * SECOND)

    def test_exactly_thirty_seconds_is_enough(self):
        rows = flags(261)
        rows[140][1] = False
        self.assertEqual(suffix(rows, len(rows)), COLD)
        with self.assertRaisesRegex(ValueError, "failed check"):
            analyze(rows, 261 * STEP)

    def test_one_good_row_is_zero_time(self):
        rows = flags()
        rows[182][1] = False
        result = analyze(rows)
        self.assertEqual(result["second_check_tail_ns"], 0)
        self.assertEqual(result["resets"][0]["phase"], "boundary")

    def test_boundaries_are_not_inferred(self):
        rows = flags()
        for index in (124, 132, 172, 180, 182):
            rows[index][2] = False
        self.assertEqual(
            [x["phase"] for x in analyze(rows)["resets"]], ["boundary"] * 5
        )

    def test_only_startup_and_shutdown(self):
        rows = flags()
        for index in (121, 125, 173):
            rows[index][1] = False
        self.assertEqual(
            [x["phase"] for x in analyze(rows)["resets"]],
            ["pre_resume", "startup", "shutdown"],
        )

    def test_check_time_does_not_extend_suffix(self):
        rows = flags(260)
        rows[140][1] = False
        v = analyze(rows, 260 * STEP + 2 * SECOND)
        self.assertEqual(v["second_check_tail_ns"], COLD - STEP)
        self.assertEqual(v["latest_age_ns"], 2 * SECOND)

    def test_invalid_first_admission(self):
        rows = flags()
        rows[120][1] = False
        with self.assertRaisesRegex(ValueError, "first launch"):
            analyze(rows)

    def test_incorrect_cursor_including_future(self):
        rows = flags()
        rows[144][1] = False
        points = checkpoints(rows)
        points[-1] = (points[-1][0], len(rows))
        with self.assertRaisesRegex(ValueError, "unbound resource"):
            lost_admission(rows, points, LIFE)

    def test_clock_conflict(self):
        rows = flags()
        rows[144][1] = False
        with self.assertRaisesRegex(ValueError, "session outside"):
            lost_admission(rows, checkpoints(rows), [*LIFE[:2], 46 * SECOND])

    def test_bad_flags_and_ambiguous_clocks(self):
        for col, value in ((0, 139 * STEP), (0, True), (1, 0), (2, None), (3, 1)):
            rows = flags()
            rows[140][col] = value
            with self.assertRaisesRegex(ValueError, "invalid flag"):
                analyze(rows)
