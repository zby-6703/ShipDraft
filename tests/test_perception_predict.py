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

from shipdraft import predict
from shipdraft.geometry import restore_instances


class FixedInstances(torch.nn.Module):
    hw = (64, 32)

    def forward(self, images):
        logits = images.new_full((1, 60, 9), -5)
        logits[0, 0, 7] = np.log(4)
        logits[0, 11, 8] = np.log(4)
        logits[0, 22, 8] = 0  # Exactly 0.50.
        logits[0, 33, 8] = 5  # Box entirely in padding.
        logits[0, 44, 5] = np.log(4)  # A valid character with an empty mask.
        boxes = images.new_tensor([.5, .5, .5, .25]).expand(1, 60, 4).clone()
        boxes[0, 33, 1] = .125
        masks = images.new_full((1, 60, 16, 8), -1)
        masks[0, 0, 5:7, 2:6] = 1
        masks[0, 11, 8:, :4] = 1
        masks[0, 22, 8:, 4:] = 1
        masks[0, 33] = 1
        return dict(pred_logits=logits, pred_boxes=boxes, pred_masks=masks)


class PredictTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "sample.png"
        self.output = self.root / "results"
        self.image = np.full((16, 16, 3), (0, 0, 255), np.uint8)
        self.assertTrue(cv2.imwrite(str(self.path), self.image))
        self.model = FixedInstances()
        loader = patch.object(predict.RFDETRSegNano, "from_checkpoint", return_value=self.model)
        self.load = loader.start()
        self.addCleanup(loader.stop)

    def cli(self, source, *extra):
        args = ["predict", "--input", str(source), "--output-dir", str(self.output),
                "--weights", "model.pt", "--device", "cpu", *extra]
        with patch.object(sys, "argv", args):
            predict.main()

    def test_default_checkpoint_and_letterbox(self):
        args = ["predict", "--input", str(self.path), "--output-dir", str(self.output), "--device", "cpu"]
        with patch.object(sys, "argv", args):
            predict.main()
        self.load.assert_called_once_with(predict.DEFAULT_WEIGHTS)
        result = json.loads((self.output / "sample.json").read_text())
        self.assertEqual((self.output / result["imagePath"]).resolve(), self.path)
        self.assertIn("predicted_depth_m", result)
        self.assertNotIn("draft depth", result)
        self.assertEqual(cv2.imread(str(self.output / "sample.jpg")).shape, self.image.shape)

    def test_directory_and_input_protection(self):
        self.assertTrue(cv2.imwrite(str(self.root / "other.JPG"), self.image))
        self.cli(self.root)
        self.assertTrue((self.output / "other.json").is_file())
        with self.assertRaises(ValueError):
            predict.save_prediction(self.path, predict.Predictor("model.pt")(self.path), self.root)

    def test_query_instances_round_trip(self):
        result = predict.Predictor("model.pt", "cpu", .5)(self.path)
        instances = result.instances
        self.assertEqual(instances.query_ids.tolist(), [0, 11, 22, 44])
        self.assertEqual(result.names, ["M", "6"])
        np.testing.assert_array_equal(result.boxes, [[4, 4, 12, 12]] * 2)
        self.assertFalse(instances.masks[-1].any())
        self.assertEqual(instances.masks.dtype, np.bool_)
        self.assertTrue(instances.masks[0, 3, 7])
        self.assertTrue(instances.masks[1, 15, 1])
        self.assertFalse(instances.water_mask(.51)[15, 14])
        self.assertTrue(result.water[15, 14])
        self.assertFalse(result.water[3, 7])

        # Include a hole and an isolated pixel that a simple exterior contour loses.
        instances.masks[1, 10:12, 2:4] = False
        instances.masks[1, 0, 0] = True
        result.water = instances.water_mask(.5)
        path, _ = predict.save_prediction(self.path, result, self.output)
        data = json.loads(path.read_text())
        with np.load(self.output / data["instancesPath"], allow_pickle=False) as saved:
            for key in ("boxes", "labels", "query_ids", "scores", "masks"):
                np.testing.assert_array_equal(saved[key], getattr(instances, key))
            self.assertEqual(saved["class_names"].tolist(), list(predict.INSTANCE_NAMES))
        shapes = data["shapes"]
        self.assertEqual([(s["label"], s["group_id"]) for s in shapes if s["shape_type"] == "rectangle"],
                         [("M", 0), ("6", 44)])
        self.assertEqual({(s["label"], s["group_id"]) for s in shapes if s["shape_type"] == "polygon"},
                         {("M", 0), ("water", 11), ("water", 22)})
        self.assertEqual([s["label"] for s in shapes if s["shape_type"] == "rectangle"], ["M", "6"])

    def test_all_queries_filtered_keeps_empty_arrays_and_original_canvas(self):
        self.load.return_value = FixedInstances()
        self.cli(self.path, "--score-thresh", ".9")
        self.assertFalse(json.loads((self.output / "sample.json").read_text())["shapes"])
        with np.load(self.output / "sample.npz") as saved:
            self.assertEqual(saved["masks"].shape, (0, 16, 16))
            self.assertEqual(saved["boxes"].shape, (0, 4))

    def test_weak_companion_is_available_to_reader_but_not_exported_as_a_detection(self):
        def two_glyphs(images):
            logits = images.new_full((1, 3, 9), -6)
            logits[0, 0, 3] = np.log(.25)  # 0.2 for integer 3
            logits[0, 1, 7] = logits[0, 2, 8] = 3
            boxes = images.new_tensor([[[.375, .375, .25, .125], [.625, .375, .25, .125],
                                        [.5, .625, 1., .25]]])
            masks = images.new_full((1, 3, 16, 8), -1)
            masks[0, 2, 8:] = 1
            return dict(pred_logits=logits, pred_boxes=boxes, pred_masks=masks)

        self.model.forward = two_glyphs
        self.cli(self.path)
        result = json.loads((self.output / "sample.json").read_text())
        self.assertEqual(result["reading_status"], "ok")
        self.assertEqual(result["predicted_scales"][0]["corrected"], "3M")
        self.assertNotIn("3", [shape["label"] for shape in result["shapes"]])

    def test_odd_padding_is_removed_after_mask_upsampling(self):
        geo = dict(original_hw=(7, 12), image_hw=(12, 12), resized_hw=(7, 12),
                   offset_xy=(0, 2), scale_xy=(1., 1.))
        logits = np.tile(np.array([-1., 1., 1.])[None, :, None], (1, 1, 3))
        result = restore_instances(geo, np.array([[0., 0., 1., 1.]]), np.array([8]),
                                   np.array([.75]), logits, .3)
        np.testing.assert_array_equal(result.boxes, [[0, 0, 12, 7]])
        np.testing.assert_array_equal(result.water_mask(), np.indices((7, 12))[0] >= 2)


if __name__ == "__main__":
    unittest.main()
