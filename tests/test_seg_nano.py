"""Verify that all queries share the class, box and mask paths in Seg Nano."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from shipdraft.evaluate import instance_observations
from shipdraft.metrics import InstanceMetrics
from shipdraft.vision import INSTANCE_NAMES, RFDETRSegNano, WATER_ID

WEIGHTS = Path(__file__).resolve().parents[1] / "checkpoints/pretrained/rf-detr-seg-nano.pt"


class SegNanoTest(unittest.TestCase):
    def test_sixty_uniform_slots_and_two_layers(self):
        net = RFDETRSegNano()
        self.assertEqual(len(net.detector.layers), 2)
        self.assertEqual(len(net.segmentation_head.blocks), 2)
        self.assertFalse(any("water" in key for key in net.state_dict()))
        out = net(torch.rand(2, 3, *net.hw))
        self.assertEqual(len(out["aux_outputs"]), 2)
        for layer in [out, *out["aux_outputs"][:-1]]:
            self.assertEqual(layer["pred_logits"].shape, (2, 60, 9))
            self.assertEqual(layer["pred_boxes"].shape, (2, 60, 4))
            self.assertEqual(layer["pred_masks"].shape, (2, 60, 128, 64))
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
        features = net.backbone((image - net.mean) / net.std)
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
            net = RFDETRSegNano().eval()
            image = torch.rand(1, 3, *net.hw)
            torch.save(dict(model=net.state_dict(), hw=net.hw, classes=INSTANCE_NAMES), path)
            restored = RFDETRSegNano.from_checkpoint(path).eval()
            torch.testing.assert_close(restored(image), net(image))
            torch.save(net.state_dict(), path)
            self.assertEqual(RFDETRSegNano.from_checkpoint(path).hw, (512, 256))

    def test_reject_incompatible_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "other.pt"
            torch.save(dict(hw=(384, 192), model={}), path)
            with self.assertRaisesRegex(ValueError, "512x256"):
                RFDETRSegNano.from_checkpoint(path)
            torch.save(dict(model={}, classes=INSTANCE_NAMES[::-1]), path)
            with self.assertRaisesRegex(ValueError, "class order"):
                RFDETRSegNano.from_checkpoint(path)

    @unittest.skipUnless(WEIGHTS.is_file(), "Requires local Seg Nano COCO weights")
    def test_coco_transfer_keeps_only_first_two_layers_and_sixty_queries(self):
        model = RFDETRSegNano(WEIGHTS)
        self.assertEqual(len(model.detector.layers), 2)
        self.assertEqual(len(model.segmentation_head.blocks), 2)
        self.assertEqual(model.detector.query_feat.weight.shape, (60, 256))
        self.assertEqual(model.backbone.encoder.embeddings.position_embeddings.shape, (1, 947, 384))
        for head in (model.detector.class_embed, model.detector.enc_class):
            torch.testing.assert_close(head.bias.sigmoid(), torch.full((9,), .01))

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
