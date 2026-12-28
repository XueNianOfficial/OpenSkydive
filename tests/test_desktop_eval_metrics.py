"""Hand-computable fixtures for offline desktop scores and data isolation."""
from __future__ import annotations

import unittest

import numpy as np

from tools.desktop_eval_capture import record, source_batches
from tools.desktop_eval_data import UNIT, agent_inputs, observation, video_inputs, video_reference
from tools.desktop_eval_latency import BLOCK, COUNT, STAGES, schedule, summarize
from tools.desktop_eval_metrics import (
    Cluster, action_rows, describe, detail, intervals, peak_credit, video_rows,
)
from tools.desktop_eval_protocol import AGENT, CLASSES, GRID, HOT, KEYS, SHAPE
from tools.desktop_eval_score import classification


def action_examples():
    points = np.array([[.25, .25], [.50, .50], [.75, .75], [0., 0.]])
    valid = np.array([True, True, True, False])
    return dict(label=np.array([0, 0, 1, 5]), point=points, valid=valid)


def video_examples():
    return dict(target_sum=np.array([np.full(GRID, 16 * 16 * 3 * k, np.int32)
                                     for k in (0, 1, 2, 3)]),
                past_ms=np.array([10, 800, 50, 900]),
                future_ms=np.array([800, 10, 900, 50]), last_sum=np.zeros((4, *GRID)),
                source=np.array([1, 1, 2, 3]), app=np.array(["excel", "excel", "vscode", "excel"]))


class EvaluationMetrics(unittest.TestCase):
    def test_action_and_spatial_denominators(self):
        r = action_examples()
        pred = np.array([0, 1, 1, 0])
        xy = r["point"].copy()
        xy[1] += (.06, .04)
        xy[2] += (.08, .08)
        xy[3] = 1.0
        out = describe("agentnet", action_rows(r, pred, xy))
        self.assertEqual(out["n"], 4)
        self.assertEqual(out["eligible"], 3)
        self.assertAlmostEqual(out["accuracy"], .5)
        self.assertAlmostEqual(out["balanced_accuracy"], (.5 + 1 + 0) / 3)
        self.assertAlmostEqual(out["macro_f1"], (.5 + 2/3 + 0) / 3)
        self.assertAlmostEqual(out["mae_xy"], (.05 + .08) / 3)
        self.assertAlmostEqual(out["hit05"], 1/3)
        self.assertAlmostEqual(out["hit10"], 2/3)
        self.assertAlmostEqual(out["joint10"], 1/3)
        r["valid"].fill(False)
        s = describe("agentnet", action_rows(r, pred, xy))
        self.assertIsNone(s["joint10"])
        self.assertEqual(s["accuracy"], .5)

    def test_activity_boundary_and_recording_means(self):
        ref = video_examples()
        pred = np.zeros_like(ref["target_sum"])
        raw = video_rows(ref, pred)
        x = detail("video", ref, raw, np.ones(4, bool))
        self.assertEqual(x["all"]["eligible"], 2)
        self.assertAlmostEqual(x["all"]["mae"], 1.5 / 255.)
        self.assertAlmostEqual(x["all"]["active_mae"], 2.5 / 255.)
        self.assertAlmostEqual(x["all"]["active_top34"], HOT / np.prod(GRID))
        self.assertEqual(len(x["recordings"]), 3)
        macro = x["app_recording_macro"]["excel"]["mae"]["mean"]
        self.assertAlmostEqual(macro, (.5 + 3.) / (2. * 255.))
        self.assertAlmostEqual(x["slices"]["app/excel"]["mae"], 4. / (3. * 255.))

    def test_average_rank_credit(self):
        gt = np.array([[4, 3, 3, 2], [4, 3, 3, 2], [4, 3, 3, 2]])
        y = np.array([[0, 2, 0, 1], [1, 1, 1, 1], [2, 2, 0, 0]])
        np.testing.assert_allclose(peak_credit(gt, y, 2), [.5, .5, .75])

    def test_cluster_contrast(self):
        ref = video_examples()
        raw = video_rows(ref, np.zeros_like(ref["target_sum"]))
        boot = Cluster("video", np.array([3, 3, 6, 7]), draws=100)
        self.assertEqual(boot.weights.shape, (101, 3))
        self.assertTrue((boot.weights.sum(1) == 3).all())
        self.assertEqual(boot.inverse[0], boot.inverse[1])
        stats = boot.score(raw)
        for x in intervals("video", stats - stats).values():
            self.assertEqual((x["estimate"], x["lower"], x["upper"]), (0., 0., 0.))

    def test_subcell_decoding(self):
        z = {"full/logits": np.eye(len(CLASSES))[:2], "full/cell": np.array([0, 1343]),
             "full/point": np.array([[0., 0.], [1., 1.]]),
             "full/offset": np.array([[-.5, -.5], [.5, .5]])}
        labels, _ = classification(z, "full", 2)
        np.testing.assert_array_equal(labels, [0, 1])
        z["full/offset"][0] = 0
        with self.assertRaises(ValueError):
            classification(z, "full", 2)


class CaptureControls(unittest.TestCase):
    def test_batch_order_isolated_by_source(self):
        sources = ["a"] * 4 + ["b"] * 2 + ["c"]
        groups = list(source_batches(sources, limit=2))
        for group in groups:
            self.assertEqual(len(group), len({sources[i] for i in group}))
        self.assertEqual(sorted(np.concatenate(groups)), list(range(7)))

    def test_fixed_inputs_and_no_future(self):
        batch = [dict(index=i, step=i, split="dev", trajectory="a", group="x", previous_index=i-1,
                      instruction="job" + str(i), history=[]) for i in range(3)]
        frames = np.zeros((3, *SHAPE), np.uint8)
        frames[0], frames[1], frames[2] = 21, 32, 43
        x = agent_inputs(batch)
        masks = [np.array([2]), np.array([0]), np.array([1])]
        raw = observation(frames, x, [1], "full")
        stale = observation(frames, x, [1], "stale")
        self.assertTrue((stale[0] == 21).all() and (raw[0] == 32).all())
        seen = []

        def fake(inputs, agent):
            self.assertTrue(agent)
            self.assertEqual(len(inputs), 6)
            seen.append(inputs[0][0, 0, 0, 0])
            return dict(logits=np.zeros((1, 9)), point=np.zeros((1, 2)),
                        offset=np.zeros((1, 2)), cell=np.zeros(1))

        recorded = record("agentnet", (x, masks, frames), fake)
        np.testing.assert_array_equal(recorded["index"], [0, 1, 2])
        self.assertEqual(len(seen), 3 * len(AGENT))
        self.assertEqual(seen[::len(AGENT)], [43, 21, 32])

    def test_video_labels_isolated(self):
        frames = np.zeros((3, *SHAPE), np.uint8)
        frames[2] = 255
        rows = [dict(index=i, step=i, video="v", group="g", split="dev",
                     previous_index=i-1, app="excel", pts_s=i * .1) for i in range(3)]
        ref = video_reference(rows, frames, rows, "not_present")
        self.assertTrue((ref["target_sum"] == UNIT).all())
        self.assertFalse(ref["last_sum"].any())
        inputs = video_inputs(rows)
        self.assertEqual(set(inputs), {"dt", "index", "prior"})
        self.assertEqual(inputs["dt"][0], 100.)

    def test_latency_design(self):
        order = schedule()
        self.assertEqual(order.shape, (COUNT // BLOCK, len(KEYS)))
        np.testing.assert_array_equal(order[::2], order[1::2, ::-1])
        for row in order:
            self.assertEqual(sorted(row), list(range(len(KEYS))))
        m = np.ones((len(KEYS), COUNT, len(STAGES)))
        self.assertEqual(summarize(m)[KEYS[-1]]["forward_wall"]["p95"], 1.)


if __name__ == "__main__":
    unittest.main()
