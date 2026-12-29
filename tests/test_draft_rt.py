"""CPU checks for rectangular RT-DETRv4-S feature maps and task heads."""
import unittest
from pathlib import Path

import torch

from draft_bench.rt import RTMultiTask, _anchors, _bins


WEIGHTS = Path(__file__).resolve().parents[1] / "checkpoints/pretrained/rtv4_hgnetv2_s_coco.pth"


class RTMultiTaskTest(unittest.TestCase):
    def test_anchor_axes_and_scales(self):
        anchors = _anchors([(4, 2), (2, 1)])
        torch.testing.assert_close(anchors[[0, 1, 8]], torch.tensor([
            [.25, .125, .05, .05],
            [.75, .125, .05, .05],
            [.50, .250, .10, .10],
        ]))

    def test_distribution_support(self):
        bins = _bins(.5, 4)
        self.assertTrue((bins.diff() > 0).all())
        torch.testing.assert_close(bins, -bins.flip(0))
        torch.testing.assert_close(bins[[0, 1, 16, 31, 32]], torch.tensor([-1., -.5, 0., .5, 1.]))

    @unittest.skipUnless(WEIGHTS.is_file(), "Requires local RT-DETRv4-S COCO weights")
    def test_pretrained_model_backward(self):
        model = RTMultiTask(9, WEIGHTS, hw=(128, 64), queries=32)
        result = model(torch.rand(2, 3, 128, 64))
        self.assertEqual(result["mask_logits"].shape, (2, 128, 64))
        self.assertEqual(len(result["aux_outputs"]), 4)
        loss = result["mask_logits"].square().mean()
        for output in [result, *result["aux_outputs"]]:
            self.assertEqual(output["pred_logits"].shape, (2, 32, 9))
            self.assertEqual(output["pred_boxes"].shape, (2, 32, 4))
            self.assertTrue((output["pred_boxes"][..., 2:] > 0).all())
            loss = loss + output["pred_logits"].square().mean() + output["pred_boxes"].mean()
        loss.backward()
        for name, param in model.named_parameters():
            self.assertIsNotNone(param.grad, name)
            self.assertTrue(torch.isfinite(param.grad).all(), name)


if __name__ == "__main__":
    unittest.main()
