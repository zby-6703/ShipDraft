"""Verify that all queries share the class, box and mask paths in Seg Nano."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from draft_bench.evaluate import instance_observations
from draft_bench.metrics import InstanceMetrics
from draft_perception import INSTANCE_NAMES, RFDETRSegNano, WATER_ID


class SegNanoTest(unittest.TestCase):
    def test_sixty_uniform_slots_and_four_layers(self):
        net = RFDETRSegNano(hw=(144, 72))
        self.assertFalse(any("water" in key for key in net.state_dict()))
        out = net(torch.rand(2, 3, *net.hw))
        self.assertEqual(len(out["aux_outputs"]), 4)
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

    def test_reload_instance_checkpoint_preserves_query_order(self):
        model = RFDETRSegNano(hw=(144, 72)).eval()
        images = torch.rand(1, 3, *model.hw)
        with tempfile.TemporaryDirectory() as tmp, torch.inference_mode():
            path = Path(tmp) / "seg.pt"
            torch.save(dict(model=model.state_dict(), classes=INSTANCE_NAMES, hw=model.hw), path)
            restored = RFDETRSegNano.from_checkpoint(path).eval()
            self.assertIsInstance(restored, RFDETRSegNano)
            torch.testing.assert_close(restored(images), model(images))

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
