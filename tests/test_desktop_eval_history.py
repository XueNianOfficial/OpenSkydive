"""Counterfactual fixed-screen fixtures for the separate history appendix."""
from __future__ import annotations

import unittest

import numpy as np

from tools.desktop_eval_history import (
    METRICS, capture_pairs, coverage, fixed_observations, intervals, metrics, scores,
    segments, verify_inputs,
)
from tools.desktop_eval_metrics import Cluster
from tools.desktop_eval_protocol import SHAPE


def chains():
    # Two chains from one source separated by a gap, then a singleton from another.
    index = np.array([0, 1, 2, 3, 4, 8, 9, 10, 12])
    n = len(index)
    ref = dict(index=index, has_previous=np.array([0, 1, 1, 1, 1, 0, 1, 1, 0], bool),
               group=np.array([0] * 8 + [1]), source=np.array([0] * 8 + [1]),
               label=np.zeros(n, np.int64), valid=np.ones(n, bool), point=np.full((n, 2), .25))
    batch = [dict(index=j, step=j, previous_index=j-1 if ref["has_previous"][i] else -1,
                  trajectory=ref["source"][i], group=ref["group"][i], instruction="example",
                  split="dev") for i, j in enumerate(index)]
    return np.zeros((13, *SHAPE), dtype=np.uint8), fixed_observations(batch, ref), ref


def policy(feed):
    # Human labels are clicks. A self-fed mistaken type prediction perpetuates itself.
    history = feed[2]
    label = np.where(history[:, -1, 0] == 1, 0, 5)
    return dict(logits=np.eye(9, dtype=np.float32)[label], point=np.full((len(label), 2), .25))


class HistoryAppendix(unittest.TestCase):
    def test_resets_and_coverage(self):
        frames, obs, ref = chains()
        start, length, depth = segments(ref)
        np.testing.assert_array_equal(start, [0, 5, 8])
        np.testing.assert_array_equal(length, [5, 3, 1])
        np.testing.assert_array_equal(depth, [0, 1, 2, 3, 4, 0, 1, 2, -1])
        masks, c = coverage(ref)
        self.assertEqual(c["singletons"], 1)
        self.assertEqual(c["retained"], 8)
        self.assertEqual(masks["3+"].sum(), 2)
        self.assertFalse(any(v["sufficient"] for v in c["depth"].values()))
        trace = capture_pairs(frames, obs, ref, policy)
        self.assertFalse(trace["seen"][5].any())
        labels, points = verify_inputs(ref, trace)
        _, first = metrics(ref, labels, points)
        self.assertEqual(first["output"]["never"], 0)
        self.assertEqual(first["action"]["by_depth"]["1"]["first"], 2)
        self.assertEqual(first["action"]["by_depth"]["2"]["at_risk"], 0)

    def test_no_hidden_teacher_or_current_target(self):
        frames, obs, ref = chains()
        a = capture_pairs(frames, obs, ref, policy)
        ref["label"][2] = 5
        ref["valid"][2] = False
        b = capture_pairs(frames, obs, ref, policy)
        verify_inputs(ref, b)
        np.testing.assert_array_equal(a["logits"][:, 1], b["logits"][:, 1])
        np.testing.assert_array_equal(a["logits"][:3], b["logits"][:3])
        self.assertFalse(np.array_equal(a["logits"][3, 0], b["logits"][3, 0]))
        b["seen"][3, 1] = b["seen"][3, 0]
        with self.assertRaises(ValueError):
            verify_inputs(ref, b)

    def test_pair_means(self):
        frames, obs, ref = chains()
        trace = capture_pairs(frames, obs, ref, policy)
        y, xy = verify_inputs(ref, trace)
        values = metrics(ref, y, xy)[0]
        sample = np.repeat(values[1:2], 36, axis=0)
        stats = intervals(scores(sample, Cluster("agentnet", np.arange(36) % 12, 80)))
        self.assertEqual(tuple(stats), METRICS)
        self.assertEqual(stats["delta_acc"]["lower"], -1.)
        self.assertEqual(stats["delta_joint05"]["upper"], -1.)
        self.assertIsNone(stats["predicted_point_drift"]["estimate"])


if __name__ == "__main__":
    unittest.main()
