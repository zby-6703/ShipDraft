"""Check the crop CLI and the demo using a CPU model with fixed detections."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch

from demo import demo
from draft_perception import predict


class FixedDetector(torch.nn.Module):
    hw = (64, 32)  # A square image occupies rows 16..47 after letterboxing.

    def forward(self, images):
        self.images = images
        # A valid M, a low-confidence glyph and a high-confidence box in the padding.
        logits = images.new_full((1, 3, 8), -5)
        logits[0, 0, 7] = np.log(4)
        logits[0, 2, 1] = 5
        boxes = images.new_tensor([[[.5, .5, .5, .25], [.5, .5, .1, .1], [.5, .1, .1, .1]]])
        water = images.new_full((1, *self.hw), -1)
        water[:, 32:] = 1
        return dict(pred_logits=logits, pred_boxes=boxes, mask_logits=water)


class PredictTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "sample.png"
        self.output = self.root / "results"
        self.image = np.full((16, 16, 3), (0, 0, 255), np.uint8)
        self.assertTrue(cv2.imwrite(str(self.path), self.image))
        self.model = FixedDetector()
        loader = patch.object(predict.RFMultiTask, "from_checkpoint", return_value=self.model)
        self.load = loader.start()
        self.addCleanup(loader.stop)

    def cli(self, source, *extra):
        args = ["predict", "--input", str(source), "--output-dir", str(self.output),
                "--weights", "model.pt", "--device", "cpu", *extra]
        with patch.object(sys, "argv", args):
            predict.main()

    def test_directory_predictions_restore_pixels_and_confidence(self):
        self.assertTrue(cv2.imwrite(str(self.root / "other.JPG"), self.image))
        self.cli(self.root)
        self.load.assert_called_once_with(Path("model.pt"))
        self.assertFalse(self.model.training)
        self.assertEqual(tuple(self.model.images.shape), (1, 3, *self.model.hw))
        self.assertEqual(self.model.images[0, :, 32, 16].tolist(), [1., 0., 0.])
        self.assertTrue((self.output / "other.json").is_file())
        self.assertEqual(cv2.imread(str(self.output / "sample.jpg")).shape, self.image.shape)
        data = json.loads((self.output / "sample.json").read_text())
        self.assertEqual((self.output / data["imagePath"]).resolve(), self.path)
        self.assertEqual((data["imageHeight"], data["imageWidth"]), (16, 16))
        rect, water = data["shapes"]
        self.assertEqual((rect["label"], rect["points"]), ("M", [[4, 4], [12, 12]]))
        self.assertAlmostEqual(rect["score"], 0.8)
        self.assertEqual((water["label"], water["shape_type"]), ("water", "polygon"))

    def test_single_image_can_filter_all_characters_without_losing_water(self):
        self.cli(self.path, "--score-thresh", "0.9")
        shapes = json.loads((self.output / "sample.json").read_text())["shapes"]
        self.assertEqual([s["label"] for s in shapes], ["water"])

    def test_demo_selects_model_and_preserves_stage3_input(self):
        args = ["demo", "--stage1-weights", "roi.pt", "--stage2-weights", "model.pt"]
        with patch.object(sys, "argv", args):
            self.assertIsNone(demo.parse_args().stage2_config)
        records = [demo.RoiSample("sample", "source.jpg", self.path, [0, 0, 16, 16], .9)]
        vis = self.root / "vis"
        row, = demo.run_stage2(records, None, "model.pt", self.output, vis, "cpu")
        self.assertTrue((vis / "sample_stage2.jpg").is_file())
        boxes, labels, scores, mask = demo.parse_draftformer_labelme(Path(row["stage2_json"]), (16, 16))
        np.testing.assert_array_equal(boxes, [[4, 4, 12, 12]])
        self.assertEqual(labels.tolist(), [7])
        self.assertAlmostEqual(scores[0], .8)
        np.testing.assert_array_equal(mask, np.indices(mask.shape)[0] >= 8)
        with patch.object(demo, "legacy_predictor") as legacy:
            legacy.return_value.return_value = predict.Prediction(boxes, ["5"], scores, mask)
            demo.run_stage2(records, "old.yaml", "old.pth", self.output, vis, "cpu")
            legacy.assert_called_once_with("old.yaml", "old.pth", "cpu")
        self.load.assert_called_once()
        self.assertEqual(json.loads(Path(row["stage2_json"]).read_text())["shapes"][0]["label"], "5")


if __name__ == "__main__":
    unittest.main()
