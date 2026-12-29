"""Verify that all queries share the class, box and mask paths in Seg Nano."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from draft_bench.evaluate import instance_observations
from draft_bench.metrics import InstanceMetrics
from draft_perception import INSTANCE_NAMES, RFDETRSegNano, WATER_ID

WEIGHTS = Path(__file__).resolve().parents[1] / "checkpoints/pretrained/rf-detr-seg-nano.pt"


class SegNanoTest(unittest.TestCase):
    def test_sixty_uniform_slots_and_two_layers(self):
        net = RFDETRSegNano(hw=(144, 72))
        self.assertEqual(len(net.detector.layers), 2)
        self.assertEqual(len(net.segmentation_head.blocks), 2)
        self.assertFalse(any("water" in key for key in net.state_dict()))
        out = net(torch.rand(2, 3, *net.hw))
        self.assertEqual(len(out["aux_outputs"]), 2)
        for layer in [out, *out["aux_outputs"][:-1]]:
            self.assertEqual(layer["pred_logits"].shape, (2, 60, 9))
            self.assertEqual(layer["pred_boxes"].shape, (2, 60, 4))
            self.assertEqual(layer["pred_masks"].shape, (2, 60, 36, 18))
        self.assertNotIn("pred_masks", out["aux_outputs"][-1])
        out["pred_masks"].mean().backward()
        gradients = net.detector.query_feat.weight.grad
        self.assertTrue(torch.isfinite(gradients).all())
        self.assertTrue((gradients.abs().sum(1) > 0).all())
        self.assertIsNotNone(net.backbone.encoder.embeddings.patch.weight.grad)

    @torch.inference_mode()
    def test_partial_patches_preserve_edges_boxes_and_stride_four_masks(self):
        net = RFDETRSegNano().eval()
        self.assertEqual(net.hw, (512, 256))
        self.assertEqual(net.backbone.encoder.grid, (43, 22))
        image = torch.rand(1, 3, *net.hw)
        inputs = []
        patch = net.backbone.encoder.embeddings.patch
        handle = patch.register_forward_pre_hook(lambda _, args: inputs.append(args[0]))
        features = net._features(image)
        handle.remove()
        normalized = (image - net.mean) / net.std
        torch.testing.assert_close(inputs[0], torch.nn.functional.pad(normalized, (0, 8, 0, 4)))

        raw, _ = net.detector(features)
        result = net(image)
        self.assertEqual(result["pred_masks"].shape, (1, 60, 128, 64))
        for before, after in zip([raw, *raw["aux_outputs"]], [result, *result["aux_outputs"]], strict=True):
            # Pixel coordinates must agree on the padded grid and the original canvas.
            torch.testing.assert_close(before["pred_boxes"] * torch.tensor([264, 516] * 2),
                                       after["pred_boxes"] * torch.tensor([256, 512] * 2))

    def test_reload_instance_checkpoint_preserves_depth_and_query_order(self):
        with tempfile.TemporaryDirectory() as tmp, torch.inference_mode():
            path = Path(tmp) / "seg.pt"
            for depth in (2, 4):
                with self.subTest(depth=depth):
                    hw = (512, 256) if depth == 2 else (384, 192)
                    model = RFDETRSegNano(hw=hw, depth=depth).eval()
                    images = torch.rand(1, 3, *model.hw)
                    torch.save(dict(model=model.state_dict(), classes=INSTANCE_NAMES, hw=model.hw), path)
                    restored = RFDETRSegNano.from_checkpoint(path).eval()
                    self.assertIsInstance(restored, RFDETRSegNano)
                    self.assertEqual(len(restored.detector.layers), depth)
                    self.assertEqual(len(restored.segmentation_head.blocks), depth)
                    torch.testing.assert_close(restored(images), model(images))
                    torch.save(model.state_dict(), path)
                    self.assertEqual(RFDETRSegNano.from_checkpoint(path).hw, hw)

    @unittest.skipUnless(WEIGHTS.is_file(), "Requires local Seg Nano COCO weights")
    def test_coco_transfer_keeps_identical_first_two_layers_and_heads(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(3408)
            full = RFDETRSegNano(WEIGHTS, depth=4).state_dict()
            torch.random.default_generator.manual_seed(3408)
            small = RFDETRSegNano(WEIGHTS).state_dict()
        dropped = ("detector.layers.2.", "detector.layers.3.",
                   "segmentation_head.blocks.2.", "segmentation_head.blocks.3.")
        expected = {key: value for key, value in full.items() if not key.startswith(dropped)}
        torch.testing.assert_close(small, expected, rtol=0, atol=0)

    def test_reject_unsupported_depth(self):
        with self.assertRaisesRegex(ValueError, "depth"):
            RFDETRSegNano(depth=0)

    def test_query_index_has_no_semantic_role(self):
        geo = dict(original_hw=(8, 8), image_hw=(8, 8), resized_hw=(8, 8),
                   offset_xy=(0, 0), scale_xy=(1., 1.))
        boxes = np.array([[0, .5, 1, 1], [.25, 0, .5, .25]])
        classes = np.array([WATER_ID, 0])
        scores = np.array([.8, .2])
        masks = np.full((2, 8, 8), -1.)
        masks[0, 4:] = 1.
        masks[1, :2, 2:4] = 1.
        metrics = InstanceMetrics()
        for order in ([0, 1], [1, 0]):
            result, instances = instance_observations(geo, boxes[order], classes[order], scores[order], masks[order])
            np.testing.assert_array_equal(result[0], [[2, 0, 4, 2]])
            np.testing.assert_array_equal(result[1], [0])
            np.testing.assert_array_equal(result[3], masks[0] > 0)
            metrics.add(result[0], result[1], result[3], instances)
        report = metrics.compute()
        self.assertAlmostEqual(report["character_rect_mask_ap"], 1.)
        self.assertAlmostEqual(report["water_mask_ap"], 1.)
        # Correct boxes alone cannot obtain a good mask AP.
        instances.masks.fill(False)
        metrics = InstanceMetrics()
        metrics.add(result[0], result[1], None, instances)
        self.assertEqual(metrics.compute()["character_rect_mask_ap"], 0.)
        self.assertIsNone(metrics.compute()["water_mask_ap"])


if __name__ == "__main__":
    unittest.main()
