"""CPU fixtures for V2 capture and audit. No trained weights or private test seed."""
from __future__ import annotations

import unittest

import numpy as np

from openskydive.stream_clock import arena as a
from tools.stream_clock_blind import record, schedules
from tools.stream_clock_blind_register import SEEDS, TASKS, VARIANTS
from tools.stream_clock_blind_score import (
    BASE, CLOCK, LONG, MAIN, MODES, N, by_layout, groups, paired, process, report_group,
    stack, utterances, verify_plan,
)


def fixture(timed):
    n = 7
    p = a.make_schedule(n, np.random.default_rng(351), tasks=TASKS, split="dev",
                        hold_ms=140 if timed else 0, dt_choices=(20,))
    p.objects[:] = [0, 3, 5, 30, 35]
    p.cursor0[:] = 1
    p.first[:] = 0
    p.second[:] = 1
    p.event_lag[:] = 2
    p.pause_steps[:] = 2
    rows = []
    for i in range(n):
        r = {k: getattr(p, k)[i].tolist() for k in p.__dataclass_fields__ if k not in ("task", "split")}
        r.update(task=TASKS[i], family="digit" if timed else "primary", condition="id120")
        r["commands"] = utterances(r)
        rows.append(r)
    return p, rows


def manual(rgb, words, dt, prev, state):
    # WAIT while paused; keep requesting UP after arriving.
    scripts = ("12113", "121113", "121113", "1214", "1214", "1210013", "1210013")
    t = state or 0
    x = np.zeros((len(words), 104), np.float32)
    for i, s in enumerate(scripts):
        x[i, int(s[min(t, len(s) - 1)])] = 1
        target = 0 if not t else (5 if i in (1, 2) and t >= 3 else 3)
        x[i, target + 5] = 1
    x[:, 101:] = [140, (t - 1) * 20, 160 - t * 20]
    return x, t + 1


class V2Audit(unittest.TestCase):
    def test_design_development_boards(self):
        _, plan = schedules(452, [], split="dev")
        indexes = dict(groups(plan))
        self.assertEqual(len(plan), N)
        self.assertEqual(indexes["primary"].sum(), 2240)
        self.assertEqual(indexes["timed_release"].sum(), 1280)
        self.assertEqual(indexes["extrapolation_release"].sum(), 320)
        self.assertEqual(indexes["interpolation_release"].sum(), 960)
        self.assertEqual(indexes["clock_8"].sum(), BASE)
        self.assertEqual(indexes["long_pause"].sum(), 128)
        self.assertEqual(indexes["digit_third"].sum(), 16)
        self.assertEqual(plan[MAIN]["commands"], plan[MAIN + 1]["commands"])
        self.assertEqual(plan[CLOCK]["pause_steps"], 8)
        self.assertTrue(plan[LONG + 4]["commands"][0].startswith("编号120，"))
        plan[MAIN]["dt_ms"][-1] = 9
        with self.assertRaises(ValueError):
            verify_plan(plan, [], split="dev")

    def test_unfiltered_and_guarded_actions(self):
        for timed in (True, False):
            p, rows = fixture(timed)
            for guarded in (True, False):
                h = record(p, rows, manual, guarded)
                d = process(rows, h, guarded, a._TILES)
                self.assertEqual(d["success"].sum(), 2 if timed and not guarded else 7)
                self.assertEqual(d["accepted"].sum(), 5)
                self.assertEqual(d["correct_cancel"].sum(), 2)
                self.assertEqual(d["intervened"].sum(), 5 if timed and guarded else 0)
                self.assertEqual(d["too_early"].sum(), 5 if timed and not guarded else 0)
                self.assertEqual(d["proposed_early"].sum(), 5 if timed else 0)
                if timed and guarded:
                    self.assertEqual(d["exact_success"].sum(), 5)
                    self.assertEqual(d["release_ms"][0], 140)
                    self.assertEqual(d["blocked_frames"][0], 4)
                    self.assertTrue((h["prev"][0, 5:9] == 0).all())
                    self.assertTrue((h["raw_action"][0, 4:9] == 3).all())

    def test_tampering(self):
        p, rows = fixture(True)
        for field, t, value in (("prev", 5, 3), ("action", 5, 3), ("blocked", 5, False),
                                ("raw_action", 5, 0), ("words", 0, ""), ("cursor", 0, 61),
                                ("rgb_sha", 0, ""), ("dt", 5, 120), ("target", 2, 93)):
            with self.subTest(field=field):
                h = record(p, rows, manual, True)
                h[field][0, t] = value
                with self.assertRaises(ValueError):
                    process(rows, h, True, a._TILES)

    def test_statistics_on_equal_fixtures(self):
        _, plan = schedules(913, [], split="dev")
        indexes = dict(groups(plan))
        p, rows = fixture(True)
        h = record(p, rows, manual, True)
        d = process(rows, h, True, a._TILES)
        repeated = {k: np.repeat(x[:1], N, axis=0) for k, x in d.items()}
        all_runs = stack([repeated] * len(SEEDS))
        result = report_group(all_runs, indexes)
        self.assertEqual(result["pairs"]["same_commands"], BASE * len(SEEDS))
        self.assertEqual(result["distraction"]["id120_minus_zero"]["later"], 0)
        m = by_layout(all_runs, indexes)
        comparisons = paired({mode: {v: m for v in VARIANTS} for mode in MODES})
        for scores in comparisons.values():
            self.assertTrue(all(x["lower"] == x["upper"] == 0 for x in scores.values()))

    def test_invalid_actions(self):
        rng = np.random.default_rng(26)

        def random_actions(rgb, words, dt, prev, state):
            return rng.random((len(words), 104), dtype=np.float32), None

        p, rows = schedules(827, [], split="dev")
        for guard in (True, False):
            h = record(p.subset(np.arange(128)), rows[:128], random_actions, guard)
            d = process(rows[:128], h, guard, a._TILES)
            self.assertGreater(d["invalid_down"].sum(), 0)
            self.assertGreater(d["invalid_cancel"].sum(), 0)


if __name__ == "__main__":
    unittest.main()
