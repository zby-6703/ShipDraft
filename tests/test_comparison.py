"""Small synthetic cases for the hybrid_reading comparison, independent of local data."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import cv2
import numpy as np
import torch

from archive.comparison.__main__ import summarize
from archive.comparison.data import annotations, order_for, paired_rows, scan, ship_targets
from archive.comparison.models import predict, structure_reader, structured
from archive.shipdraft.geometry import CHAR_CLASSES, letterbox_geometry, transform_points


class ComparisonTest(unittest.TestCase):
    def test_manifest_keeps_holdouts_and_filters_only_training(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for split, samples in (("train", [1, 1, 2, 3, 4]), ("val", [3]), ("test", [2])):
                for folder in ("images", "detect_labels", "segment_labels"):
                    (root / folder / split).mkdir(parents=True)
                csv = ["filename,true_depth"]
                for index, value in enumerate(samples):
                    image = np.full((32, 32, 3), value, np.uint8)
                    cv2.imwrite(str(root / "images" / split / f"{index}.png"), image)
                    csv.append(f"{index}.png," + ("" if value == 4 or split == "test" else "2.3"))
                    if split == "train":
                        for kind in ("detect_labels", "segment_labels"):
                            (root / kind / split / f"{index}.txt").write_text("0 0.1 0.2 0.1 0.1")
                (root / f"{split}_draft_values.csv").write_text("\n".join(csv))
            manifest = scan(root)
            self.assertEqual(manifest["excluded_counts"], {"duplicate": 3, "partial": 1})
            self.assertEqual(len(manifest["splits"]["train"]), 1)
            self.assertIsNone(manifest["splits"]["test"][0]["truth"])

    def test_numeric_and_meter_glyphs(self):
        row = dict(hw=(200, 100), truth=2.9, segment="0 0 .7 1 .7 1 1 0 1",
                   detection="7 .6 .2 .15 .1\n3 .4 .2 .15 .1\n8 .4 .5 .15 .1\n5 .6 .5 .15 .1")
        boxes, glyphs, labels, _ = annotations(row)
        self.assertEqual([CHAR_CLASSES[i] for i in labels], list("0356"))
        pairs = paired_rows(boxes, glyphs)
        self.assertEqual(pairs, [(1, 0, 30), (2, 3, 56)])
        sample = ship_targets(row, boxes, labels, pairs)
        self.assertEqual(sample["target"]["classes"].tolist(), [14, 27])
        self.assertAlmostEqual(float(sample["input"]["points"][0, 1]), .25)
        empty = ship_targets(row, boxes, labels, [])
        self.assertEqual(empty["target"]["role_boxes"].shape, (0, 2, 4))

    def test_view_schedule(self):
        order = order_for(51, 3408, 3)
        self.assertEqual(order, order_for(51, 3408, 3))
        self.assertNotEqual(order, order_for(51, 3408, 4))
        self.assertEqual(sorted(i for i, _ in order), list(range(51)))

    def test_geometry_and_missing_water(self):
        geo = letterbox_geometry((109, 39))
        box = np.array([[12., 15., 25., 30.]])
        padded = (transform_points(box.reshape(-1, 2), geo) * (320, 640)).reshape(-1, 4)
        mask = np.zeros((640, 320), dtype=bool)
        reader = Mock()
        reader.estimate_with_details.return_value = Mock(debug_info={}, waterline_y=80., depth=2.6)
        args = (geo, padded, np.array([2]), np.array([.9]), mask)
        self.assertEqual(structured(reader, *args), (2.6, "ok"))
        raw = reader.estimate_with_details.call_args.args
        np.testing.assert_allclose(raw[0], box)
        self.assertEqual(raw[3].shape, (109, 39))
        self.assertIsNone(structured(structure_reader(), *args)[0])

    def test_shipdraft_shared_forward(self):
        raw = dict(char_logits=torch.full((1, 2, 8), -15.), char_boxes=torch.zeros(1, 2, 4),
                   mask_logits=torch.ones(1, 640, 320))
        net = Mock(return_value=(dict(draft_m=torch.tensor([2.5])), dict(raw=raw)))
        outputs = predict("shipdraft", net, torch.zeros(1, 3, 640, 320),
                          [letterbox_geometry((180, 75))], structure_reader())
        net.assert_called_once()
        self.assertEqual(outputs["shipdraft"][0][0], 2.5)
        self.assertIsNone(outputs["shipdraft_structure"][0][0])

    def test_missing_predictions_count_against_hit_rate(self):
        rows = [dict(reading_valid=True, error_cm=2.), dict(reading_valid=True, error_cm=None),
                dict(reading_valid=False, error_cm=None)]
        stats = summarize(rows)
        self.assertEqual(stats["mae_cm"], 2.)
        self.assertEqual(stats["penalized_mae_cm"], 51.)
        self.assertEqual(stats["within4_rate"], .5)
        self.assertEqual(stats["coverage"], .5)


if __name__ == "__main__":
    unittest.main()
