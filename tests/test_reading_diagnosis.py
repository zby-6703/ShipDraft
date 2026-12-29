"""Offline reading diagnostics must preserve the baseline and its missing-value rules."""
import unittest

import numpy as np

from archive.reading_diagnosis.diagnose import diagnose, replay, summarize
from shipdraft.vision import WATER_ID


class ReadingDiagnosisTest(unittest.TestCase):
    def setUp(self):
        self.sample = dict(name="scale.jpg", hw=[90, 60], truth=2.8,
                           boxes=[[10, 10, 20, 20], [25, 10, 35, 20]], labels=[3, 7],
                           polygon=[[0, 36], [59, 36], [59, 89], [0, 89]])
        water = np.zeros((90, 60), dtype=bool)
        water[36:] = True
        self.pred = dict(boxes=np.array(self.sample["boxes"]), labels=np.array([2, 7]),
                         scores=np.array([.85, .9]), mask=water,
                         instance_labels=np.array([WATER_ID]), instance_scores=np.array([.9]),
                         instance_masks=water[None].copy())

    def baseline(self):
        marks = tuple(self.pred[k] for k in ("boxes", "labels", "scores"))
        return replay(self.sample, marks, self.pred["mask"])

    def test_integer_only_correction_keeps_geometry_and_water(self):
        row = diagnose(self.sample, self.pred, self.baseline(), .3)
        self.assertEqual(row["left_corrections"], "2>3")
        self.assertEqual(row["columns"], "2M")
        self.assertEqual(row["reference_columns"], "3M")
        self.assertAlmostEqual(row["baseline_error_cm"], 100)
        self.assertAlmostEqual(row["water_error_cm"], 100)
        self.assertAlmostEqual(row["left_error_cm"], 0)
        self.assertEqual(row["delta_y_px"], 0)
        self.assertEqual(row["best_ties"], 1)
        np.testing.assert_array_equal(self.pred["labels"], [2, 7])

    def test_single_m_has_six_ties_and_correct_candidate_is_fourth(self):
        self.pred["scores"][0] = .1
        row = diagnose(self.sample, self.pred, self.baseline(), .3)
        self.assertEqual(row["columns"], "_M")
        self.assertEqual(row["left_rows"], 0)
        self.assertEqual((row["first_m"], row["best_ties"], row["score_margin"]), (6, 6, 0))
        self.assertEqual(row["first_hit_rank"], 4)
        self.assertAlmostEqual(row["labels_error_cm"], 300)
        self.assertAlmostEqual(row["marks_error_cm"], 0)

    def test_missing_data_and_unreadable_images_are_not_zero_error(self):
        self.sample["polygon"] = None
        measured = diagnose(self.sample, self.pred, self.baseline(), .3)
        self.assertEqual(measured["water_status"], "unavailable")
        self.assertIsNone(measured["delta_y_px"])
        self.pred["mask"][:] = False
        self.pred["instance_scores"][0] = .2
        missing = diagnose(self.sample, self.pred, self.baseline(), .3)
        self.assertIsNone(missing["baseline_error_cm"])
        self.assertAlmostEqual(missing["fallback_water_error_cm"], 100)
        self.sample["truth"] = None
        unreferenced = diagnose(self.sample, self.pred, self.baseline(), .3)
        report = summarize([measured, missing, unreferenced])
        self.assertEqual((report["images"], report["valid"], report["measured"]), (3, 2, 1))
        self.assertEqual(report["failures"], {"no_water_at_scale": 1})
        self.assertEqual(report["measured_gt20"]["count"], 1)
        self.assertIsNone(report["paired_metrics"]["baseline"]["mae_cm"])

    def test_inconsistent_saved_reading_is_rejected(self):
        saved = self.baseline()
        saved["draft_m"] += .2
        with self.assertRaisesRegex(ValueError, "draft_m"):
            diagnose(self.sample, self.pred, saved, .3)
