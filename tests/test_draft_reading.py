"""Use a synthetic two-row scale (3M, 28) and a flat waterline."""
import json
import unittest

import numpy as np

from draft_bench.reading import Reader


class ReaderTest(unittest.TestCase):
    def setUp(self):
        self.reader = Reader("0123468M5")
        self.boxes = np.array([[10, 0, 20, 10], [25, 0, 35, 10],
                               [10, 18, 20, 28], [25, 18, 35, 28]])
        self.labels = np.array([3, 7, 2, 6])
        self.scores = np.full(4, .3)
        self.water = np.zeros((80, 100), dtype=bool)
        self.water[44:, :] = True

    def test_missing_water_and_low_confidence_are_unmeasured(self):
        self.reader.add("dry", 2.6, self.boxes, self.labels, self.scores, np.zeros_like(self.water))
        self.reader.add("weak", 2.6, self.boxes, self.labels, self.scores - .01, self.water)
        self.assertEqual(self.reader.rows[0]["status"], "no_water_at_scale")
        self.assertIsNone(self.reader.rows[0]["draft_m"])
        self.assertEqual(self.reader.rows[1]["status"], "No boxes")
        result = self.reader.compute()
        self.assertEqual(result["missing"], 2)
        self.assertEqual(result["coverage"], 0)
        self.assertIsNone(result["mae_cm"])
        self.assertEqual(result["lt10_rate"], 0)

    def test_reference_denominators_and_threshold_ties(self):
        for i, truth in enumerate((2.6, 2.65, 2.7, 2.8, 2.9, None)):
            self.reader.add(str(i), truth, self.boxes, self.labels, self.scores, self.water)
        self.reader.add("missing", 2.6, [], [], [], self.water)
        self.assertAlmostEqual(self.reader.rows[0]["draft_m"], 2.6)
        result = self.reader.compute()
        self.assertEqual((result["images"], result["valid"], result["measured"]), (7, 6, 5))
        self.assertEqual(result["coverage"], 5 / 6)
        self.assertEqual(result["unreferenced_outputs"], 1)
        self.assertAlmostEqual(result["mae_cm"], 13)
        self.assertAlmostEqual(result["rmse_cm"], np.sqrt(285))
        self.assertAlmostEqual(result["median_cm"], 10)
        self.assertAlmostEqual(result["p95_cm"], 28)
        self.assertEqual(result["lt5_rate"], 1 / 6)
        self.assertEqual(result["lt10_rate"], 2 / 6)
        self.assertEqual(result["gt20_rate"], 1 / 6)
        json.dumps([self.reader.rows, result], allow_nan=False)

    def test_no_reference(self):
        self.reader.add("unlabeled", None, self.boxes, self.labels, self.scores, self.water)
        result = self.reader.compute()
        self.assertEqual(result["unreferenced_outputs"], 1)
        self.assertIsNone(result["coverage"])
        self.assertIsNone(result["gt20_rate"])
        self.assertIsNone(self.reader.rows[0]["error_cm"])


if __name__ == "__main__":
    unittest.main()
