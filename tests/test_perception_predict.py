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
from draft_perception.geometry import restore_instances
from scripts.estimate_draft_depth_from_predictions import build_det_arrays, build_water_mask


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
        self.model = FixedDetector()
        loader = patch.object(predict.RFDETRSegNano, "from_checkpoint", return_value=self.model)
        self.load = loader.start()
        self.addCleanup(loader.stop)

    def cli(self, source, *extra):
        args = ["predict", "--input", str(source), "--output-dir", str(self.output),
                "--weights", "model.pt", "--device", "cpu", *extra]
        with patch.object(sys, "argv", args):
            predict.main()

    def test_crop_and_demo_default_to_same_two_layer_checkpoint(self):
        self.load.return_value = predict.RFDETRSegNano()
        args = ["predict", "--input", str(self.path), "--output-dir", str(self.output), "--device", "cpu"]
        with patch.object(sys, "argv", args):
            predict.main()
        self.load.assert_called_once_with(predict.DEFAULT_WEIGHTS)
        self.assertEqual(self.load.return_value.hw, (512, 256))
        self.assertEqual(len(self.load.return_value.detector.layers), 2)
        self.load.reset_mock()
        with patch.object(sys, "argv", ["demo", "--stage1-weights", "roi.pt"]):
            args = demo.parse_args()
        records = [demo.RoiSample("sample", "source.jpg", self.path, [0, 0, 16, 16], .9)]
        demo.run_stage2(records, args.stage2_config, args.stage2_weights, self.output, self.root / "vis", "cpu")
        self.load.assert_called_once_with(predict.DEFAULT_WEIGHTS)

    def test_earlier_models_require_explicit_weights(self):
        for depth, hw in ((4, (512, 256)), (2, (384, 192))):
            with self.subTest(depth=depth, hw=hw):
                self.load.return_value = predict.RFDETRSegNano(depth=depth, hw=hw)
                with self.assertRaisesRegex(ValueError, "2-layer"):
                    predict.Predictor()
                self.assertIs(predict.Predictor("earlier.pt").model, self.load.return_value)
        args = ["demo", "--stage1-weights", "roi.pt", "--stage2-config", "old.yaml"]
        with patch.object(sys, "argv", args), patch("sys.stderr"), self.assertRaises(SystemExit):
            demo.parse_args()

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

    def test_query_instances_round_trip_through_both_readers(self):
        self.load.return_value = FixedInstances()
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
        boxes, labels, scores, water = demo.parse_draftformer_labelme(path, (16, 16))
        np.testing.assert_array_equal(boxes, result.boxes)
        self.assertEqual(labels.tolist(), [7, 5])
        np.testing.assert_allclose(scores, result.scores)
        np.testing.assert_array_equal(water, result.water)
        np.testing.assert_array_equal(build_water_mask(shapes, 16, 16, "water", 1), result.water)
        det = build_det_arrays(shapes, {"M": 7, "6": 5}, "water", 1.)
        np.testing.assert_array_equal(det[0], boxes)
        np.testing.assert_array_equal(det[1], labels)

    def test_all_queries_filtered_keeps_empty_arrays_and_original_canvas(self):
        self.load.return_value = FixedInstances()
        self.cli(self.path, "--score-thresh", ".9")
        self.assertFalse(json.loads((self.output / "sample.json").read_text())["shapes"])
        with np.load(self.output / "sample.npz") as saved:
            self.assertEqual(saved["masks"].shape, (0, 16, 16))
            self.assertEqual(saved["boxes"].shape, (0, 4))

    def test_odd_padding_is_removed_after_mask_upsampling(self):
        geo = dict(original_hw=(7, 12), image_hw=(12, 12), resized_hw=(7, 12),
                   offset_xy=(0, 2), scale_xy=(1., 1.))
        logits = np.tile(np.array([-1., 1., 1.])[None, :, None], (1, 1, 3))
        result = restore_instances(geo, np.array([[0., 0., 1., 1.]]), np.array([8]),
                                   np.array([.75]), logits, .3)
        np.testing.assert_array_equal(result.boxes, [[0, 0, 12, 7]])
        np.testing.assert_array_equal(result.water_mask(), np.indices((7, 12))[0] >= 2)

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
