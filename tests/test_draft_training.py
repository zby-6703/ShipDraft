"""Check loss normalization, coordinate inversion, and RF-DETR transfer on CPU."""
import importlib.util
import unittest
from pathlib import Path

import numpy as np
import torch
from torchvision.ops import box_convert

from archive.shipdraft.geometry import letterbox_geometry, transform_boxes
from draft_bench.data import PUBLIC
from draft_bench.evaluate import restore
from draft_bench.losses import detection_loss, water_loss
from draft_bench.rf import RFMultiTask

WEIGHTS = Path(__file__).resolve().parents[1] / "checkpoints/pretrained/rf-detr-nano.pth"


class TrainingTest(unittest.TestCase):
    def test_box_matching_is_invariant_to_order_and_layer_copies(self):
        targets = torch.tensor([[[.2, .3, .1, .2], [.7, .6, .2, .3]],
                                [[.3, .3, .1, .2], [0., 0., 0., 0.]]])
        labels = torch.tensor([[1, 0], [0, -1]])
        pred = dict(pred_boxes=targets.clone().requires_grad_(),
                    pred_logits=torch.tensor([[[-4., 4.], [4., -4.]], [[4., -4.], [-4., -4.]]],
                                             requires_grad=True))
        gold = targets.clone()
        gold[0] = gold[0].flip(0)
        loss = detection_loss(dict(**pred, aux_outputs=[]), targets, labels, [2, 1])
        self.assertLess(loss.item(), .001)
        repeated = detection_loss(dict(**pred, aux_outputs=[pred, pred]), gold,
                                  torch.tensor([[0, 1], [0, -1]]), [2, 1])
        torch.testing.assert_close(loss, repeated)
        repeated.backward()
        for t in pred.values():
            self.assertTrue(torch.isfinite(t.grad).all())

    def test_missing_water_and_letterbox_have_no_gradient(self):
        masks = torch.tensor([[[1, 0], [1, -1]], [[-1, -1], [-1, -1]]])
        logits = torch.ones_like(masks, dtype=torch.float, requires_grad=True)
        loss = water_loss(logits, masks)
        torch.testing.assert_close(loss, water_loss(logits[:1], masks[:1]))
        self.assertEqual(water_loss(logits[1:], masks[1:]).item(), 0.)
        loss.backward()
        self.assertTrue((logits.grad[masks == -1] == 0).all())
        self.assertTrue((logits.grad[masks >= 0] != 0).all())

    def test_undo_rounded_letterbox_and_filter_padding_boxes(self):
        geo = letterbox_geometry((111, 29), (128, 64))
        boxes = np.array([[1, 10, 20, 60], [-20, 0, -1, 1]])
        pred = box_convert(torch.tensor(transform_boxes(boxes, geo)), "cxcywh", "xyxy").numpy()
        mask = np.zeros((128, 64), np.float32)
        x, y = geo["offset_xy"]
        h, w = geo["resized_hw"]
        mask[y:y+h, x:x+w] = 1
        result = restore(geo, pred, np.array([1, 0]), np.array([.8, .4]), mask)
        np.testing.assert_allclose(result[0], boxes[:1])
        np.testing.assert_array_equal(result[1], [1])
        np.testing.assert_array_equal(result[2], [.8])
        self.assertEqual(result[3].shape, (111, 29))
        self.assertTrue(result[3].all())

    @unittest.skipUnless(WEIGHTS.is_file() and importlib.util.find_spec("rfdetr"),
                         "Requires RF-DETR and local Nano weights")
    def test_rf_gradient_reaches_both_branches(self):
        model = RFMultiTask(len(PUBLIC), WEIGHTS, hw=(128, 64), queries=16)
        images = torch.rand(2, 3, 128, 64)
        prediction = model(images)
        self.assertEqual(prediction["mask_logits"].shape, (2, 128, 64))
        self.assertEqual(prediction["pred_logits"].shape, (2, 16, len(PUBLIC)))
        self.assertEqual(len(prediction["aux_outputs"]), 2)
        loss = detection_loss(prediction, torch.tensor([[[.5, .5, .25, .25]]] * 2),
                              torch.zeros(2, 1, dtype=torch.long), [1, 1])
        (loss + water_loss(prediction["mask_logits"], torch.ones(2, 128, 64))).backward()
        for module in (model.backbone, model.water, model.detector.class_embed):
            grads = [p.grad for p in module.parameters() if p.grad is not None]
            self.assertTrue(any(g.abs().max() > 0 for g in grads))
            self.assertTrue(all(torch.isfinite(g).all() for g in grads))
        self.assertFalse(model.detector.backbone._forward_hooks)


if __name__ == "__main__":
    unittest.main()
