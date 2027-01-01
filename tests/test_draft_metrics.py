"""Synthetic, original-scale cases for the two-task detector comparison."""
import json
import unittest

import numpy as np

from shipdraft.evaluate import _m_as_zero
from shipdraft.metrics import Metrics
from shipdraft.vision import CLASS_NAMES, INSTANCE_NAMES


class MetricsTest(unittest.TestCase):
    def test_plc_scores_m_as_zero_without_changing_reader_inputs(self):
        labels = np.arange(len(INSTANCE_NAMES))
        scored = _m_as_zero(labels)
        self.assertEqual([INSTANCE_NAMES[i] for i in scored],
                         ["0" if name == "M" else name for name in INSTANCE_NAMES])
        np.testing.assert_array_equal(labels, np.arange(len(INSTANCE_NAMES)))
        metrics = Metrics(CLASS_NAMES)
        box = [[0, 0, 8, 8]]
        metrics.add(box, [CLASS_NAMES.index("0")], None, box, [scored[CLASS_NAMES.index("M")]], [.9], None)
        self.assertEqual(metrics.compute()["tp"], 1)

    def test_ap_and_thresholded_matches_are_distinct(self):
        metrics = Metrics(["M", "5", "8"])
        a, b = [0, 0, 10, 10], [0, 20, 10, 30]
        metrics.add([a, b], [0, 1], None, [a, a, b], [0, 0, 1], [.9, .3, .2], None)
        # A labeled negative counts as an FP, a missing detection label is skipped.
        metrics.add([], [], None, [a], [2], [.8], None)
        metrics.add(None, None, None, [a], [0], [.99], None)
        result = metrics.compute()
        self.assertEqual(result["detection_images"], 2)
        self.assertAlmostEqual(result["ap"], 1)
        self.assertAlmostEqual(result["ap50"], 1)
        self.assertIsNone(result["per_class"]["8"]["ap"])
        self.assertEqual(result["per_class"]["8"]["support"], 0)
        self.assertEqual((result["tp"], result["fp"], result["fn"]), (1, 2, 1))
        self.assertEqual(result["precision"], 1 / 3)
        self.assertEqual(result["recall"], .5)
        self.assertEqual(result, metrics.compute())
        json.dumps(result, allow_nan=False)

    def test_unseen_class_and_half_overlap(self):
        metrics = Metrics(["M", "5"])
        metrics.add([[0, 0, 4, 4], [5, 0, 9, 4]], [0, 1], None,
                    [[0, 0, 2, 4]], [0], [.5], None)
        result = metrics.compute()
        self.assertEqual(result["per_class"]["5"], dict(support=1, ap=0, ap50=0))
        self.assertAlmostEqual(result["ap50"], .5)
        self.assertAlmostEqual(result["ap"], .05)
        self.assertEqual(result["tp"], 1)
        self.assertEqual(result["fn"], 1)

    def test_pixel_weighting_and_missing_water(self):
        metrics = Metrics(["M"])
        gt = np.array([[0, 0], [1, 1], [1, 1]])
        pred = np.array([[1, 0], [1, 0], [1, 0]])
        metrics.add(None, None, gt, [], [], [], pred)
        metrics.add(None, None, np.ones((1, 3)), [], [], [], np.zeros((1, 3)))
        metrics.add(None, None, None, [], [], [], pred)
        result = metrics.compute()
        self.assertEqual(result["water_images"], 2)
        self.assertEqual(result["water_iou"], 2 / 8)
        self.assertEqual(result["water_dice"], 4 / 10)
        self.assertEqual(result["waterline_images"], 1)
        self.assertEqual(result["waterline_mae_px"], 1)
        self.assertEqual(result["waterline_column_coverage"], 1 / 5)
        self.assertIsNone(result["ap"])
        self.assertIsNone(result["recall"])
        json.dumps(result, allow_nan=False)

    def test_no_predictions(self):
        metrics = Metrics(["M"])
        empty = np.zeros((2, 2))
        metrics.add([[0, 0, 1, 1]], [0], empty, [], [], [], empty)
        result = metrics.compute()
        self.assertEqual(result["ap"], 0)
        self.assertIsNone(result["precision"])
        self.assertEqual(result["recall"], 0)
        self.assertIsNone(result["water_iou"])
        self.assertIsNone(result["waterline_mae_px"])


if __name__ == "__main__":
    unittest.main()
