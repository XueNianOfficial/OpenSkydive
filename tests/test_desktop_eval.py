"""Small public-data evaluator fixtures. No corpus access, GPU, model weights or network."""
from __future__ import annotations

import unittest

import numpy as np

from tools.desktop_eval_audit import Isolation, check_prefix
from tools.desktop_eval_data import (
    UNIT, action_reference, agent_inputs, change_sums, observation, video_inputs, video_triples,
)
from tools.desktop_eval_protocol import CLASSES, SHAPE


def event(kind="click"):
    return dict(action=kind, xy_valid=kind == "click", xy=[.2, .3] if kind == "click" else [0., 0.])


def fixture():
    def row(i):
        return dict(index=i, trajectory="a", split="dev", group="x", step=i, previous_index=i-1,
                    box=[0, 0, 384, 224], history=[event()] * i, instruction=f"task{i}",
                    os="Windows", **event())
    return [row(i) for i in range(4)]


class DesktopInputs(unittest.TestCase):
    def test_current_action_not_input(self):
        batch = fixture()
        before = agent_inputs(batch)
        batch[-1].update(event("stop"))
        after = agent_inputs(batch)
        for k in before:
            np.testing.assert_array_equal(before[k], after[k])
        self.assertEqual(check_prefix(batch)["history_label_overlap"], 6)
        batch[-1]["history"][-1] = event("stop")
        with self.assertRaises(ValueError):
            check_prefix(batch)

    def test_unknown_prefix_and_controls(self):
        batch = fixture()
        batch[-1]["history"][-1] = event("unknown")
        x = agent_inputs(batch)
        self.assertTrue((x["history"][-1, -1] == 0).all())
        ref = action_reference(batch, batch, "absent")
        self.assertFalse(ref["prior_action"][-1])
        self.assertEqual(ref["transition"][-1], CLASSES.index("click"))
        np.testing.assert_allclose(ref["continue"][-1], [.2, .3])
        self.assertTrue((x["shuffle"] != x["tokens"]).any(1).all())

    def test_video_pair_never_observes_future(self):
        frames = np.zeros((4, *SHAPE), dtype=np.uint8)
        frames[1] = 4
        frames[2] = 254
        rows = [dict(index=i, group=0, video="a", step=i, previous_index=i-1,
                     split="dev", pts_s=t) for i, t in enumerate([1., 1.125, 1.300, 2.])]
        x = video_inputs(rows)
        sample = observation(frames, x, [0], "full")
        self.assertTrue((sample[0] == 4).all() and not sample[3].any())
        self.assertEqual(sample[-1][0], 125)
        frames[2] = 1
        rows[2]["pts_s"] = 1.75
        for a, b in zip(sample, observation(frames, video_inputs(rows), [0], "full"), strict=True):
            np.testing.assert_array_equal(a, b)
        frames[2] = 255
        self.assertTrue((change_sums(frames[:1], frames[2:3]) == UNIT).all())
        rows[2]["previous_index"] = 0
        with self.assertRaises(ValueError):
            video_triples(rows)

    def test_three_differing_bits_are_detected(self):
        index = Isolation()
        image = np.zeros((28, 48), np.uint8)
        index.index("train", 0, image)
        almost = image.copy()
        almost[:2] += 1
        with self.assertRaises(ValueError):
            index.index("test", (1 << 96) | (1 << 64) | (1 << 32), almost)
        index.index("test", 15, almost)
