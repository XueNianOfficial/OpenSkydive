"""Small development-only unit checks for the V1 recorder and the alternate scorer."""
from __future__ import annotations

import unittest

import numpy as np

from openskydive.stream_policy import arena as a
from openskydive.stream_policy.evaluate import rollout
from tools.stream_policy_blind import export, record
from tools.stream_policy_blind_score import MODES, process


def scenario():
    # Fixed, public fixture, never used by the independent benchmark.
    p = a.make_schedule(8, np.random.default_rng(17), split="dev", tasks=a.TASKS)
    p.objects[:] = [0, 3, 5, 30, 35]
    p.cursor0[:] = 1
    p.first[:] = 0
    p.second[:] = 1
    p.event_lag[:] = 2
    p.pause_steps[:] = 2
    p.dt_ms[:, 1:] = 32
    return p


def scripted(rgb, text, dt, prev, state):
    # Handwritten action traces. No calls to the teacher or access to a live Arena.
    t = state or 0
    sequences = ("12113", "121113", "121113", "1214", "1214", "1210013", "121103", "1210013")
    action = np.array([int((s + "0" * 24)[t]) for s in sequences])
    target = np.full(8, 3 if t else 0)
    if t >= 3:
        target[1:3] = 5
    return np.eye(5, dtype=np.float32)[action], np.eye(96, dtype=np.float32)[target], t + 1


def as_ids(rgb, text, dt, prev, state):
    x, z, state = scripted(rgb, text, dt, prev, state)
    return x.argmax(1), z.argmax(1), state


class BlindEvidence(unittest.TestCase):
    def test_happy_path(self):
        plan = scenario()
        h = record(plan, scripted, "full")
        data = process(export(plan), h, "full", a._TILES)
        self.assertTrue(data["success"].all())
        self.assertEqual(data["accepted"].sum(), 6)
        self.assertEqual(data["immediate_cancel"].sum(), 2)
        self.assertEqual(data["recovered"].sum(), 2)
        self.assertEqual(data["redirect_now"].sum(), 2)
        self.assertEqual(data["first_release"].sum(), 1)
        self.assertEqual(data["extra_ms"][6], 0)

    def test_all_interventions(self):
        plan = scenario()
        for mode in MODES:
            h = record(plan, scripted, mode)
            data = process(export(plan), h, mode, a._TILES)
            equiv = {"hide_cursor": "full", "constant_dt": "no_clock"}.get(mode, mode)
            reference = rollout(plan, as_ids, mode=equiv)
            for k, v in reference.items():
                np.testing.assert_array_equal(h[k], v)
            if mode == "no_state":
                self.assertEqual(data["timeout"].sum(), 8)

    def test_early_late(self):
        plan = scenario()
        for dt in (12, 52):
            plan.dt_ms[:, 1:] = dt
            h = record(plan, scripted, "full")
            data = process(export(plan), h, "full", a._TILES)
            self.assertTrue(data["accepted"][6])
            self.assertFalse(data["first_release"][6])
            if dt == 12:
                self.assertTrue(data["too_early"][6] and data["wrong_accept"][6])
            else:
                self.assertTrue(data["late"][6] and data["success"][6])
                self.assertEqual(data["extra_ms"][6], 52)

    def test_tampering(self):
        plan = scenario()
        for field, value in (("cursor", 52), ("prev", 4), ("words", ""), ("dt", 32),
                             ("rgb_sha", ""), ("action", 0), ("target", 15)):
            with self.subTest(field=field):
                h = record(plan, scripted, "full")
                h[field][0, 0] = value
                with self.assertRaises(ValueError):
                    process(export(plan), h, "full", a._TILES)

    def test_uncontrolled_actions(self):
        rng = np.random.default_rng(631)

        def sample(rgb, words, dt, prev, state):
            return (rng.random((len(words), 5), dtype=np.float32),
                    rng.random((len(words), 96), dtype=np.float32), None)

        for mode in MODES:
            p = a.make_schedule(128, rng, split="dev")
            results = process(export(p), record(p, sample, mode), mode, a._TILES)
            self.assertGreater(results["invalid_down"].sum(), 0)
            self.assertGreater(results["cancel_without_pick"].sum(), 0)


if __name__ == "__main__":
    unittest.main()
