"""Adversarial audit checks use constructed records, with no model calls or formal inputs."""
import copy
import unittest

from openskydive.revision_memory.clock_audit_onset import judge, prove_budget, trace


def synthetic():
    # Onsets -980 and -720 straddle the reference midpoint for the 1000 ms query.
    pts=[-1900, -980, -900, -720, -640] + list(range(-570,-29,30))
    assert len(pts)==24
    steps=[[0,0,0], [0,0,1,0,1], [4,1,2,1,1], [0,2,3,1,3], [4,2,4,1,3]]
    steps.extend([[0,2,4,1,3] for _ in range(19)])
    return dict(age=1000, h=1, pts=pts, span=[1,2,3,4], steps=steps,
                direction=[0,1], learned=[0]*6, uniform=[0]*6)


class TestClockOnset(unittest.TestCase):
    def test_timeline_bounds(self):
        self.assertGreater(prove_budget(), 10000)

    def test_truth_and_identity(self):
        row=synthetic()
        counts, errors, answers=judge(row)
        self.assertEqual(counts["same_event"],2)
        self.assertEqual(errors,[(80,0),(80,0)])
        self.assertTrue(all(x[0] for x in answers["onset"]))
        self.assertFalse(all(x[0] for x in answers["nearest"]))

    def test_no_event_from_background(self):
        row=synthetic()
        row["steps"][2]=[6,1,2,1,0]
        for step in row["steps"][3:]:
            step[3]=0
        *_,counts,errors=trace(row)
        self.assertEqual(counts["from_background"],1)
        self.assertEqual(counts["early_background"],1)
        self.assertGreater(errors[0][1],errors[0][0])

    def test_fake_timestamp(self):
        row=synthetic()
        row["steps"][2][0]=0
        with self.assertRaisesRegex(AssertionError,"Unjustified"):
            trace(row)

    def test_same_direction_can_hide_mistakes(self):
        row=copy.deepcopy(synthetic())
        row.update(h=0,direction=[0,0])
        _, _, answers=judge(row)
        self.assertTrue(all(x[2] for x in answers["nearest"]))
        self.assertFalse(all(x[0] for x in answers["nearest"]))

    def test_unseen_frame(self):
        row=synthetic()
        row["steps"][5]=[0,2,6,1,3]
        with self.assertRaisesRegex(AssertionError,"Bad cache"):
            trace(row)
