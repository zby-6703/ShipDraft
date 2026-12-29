"""Synthetic checks for equal-status character and water instance matching."""
import unittest

import torch
from torch.nn import functional as F

from draft_bench.losses import detection_loss, instance_loss


class InstanceLossTest(unittest.TestCase):
    def test_masks_break_detection_ties_and_permutations_do_not_change_loss(self):
        boxes = torch.tensor([[[.5, .5, 1., 1.]] * 2])
        labels = torch.tensor([[0, 8]])
        masks = torch.tensor([[[[1, 0]], [[0, 1]]]], dtype=torch.int8)
        pred = dict(pred_logits=torch.zeros(1, 2, 9), pred_boxes=boxes,
                    pred_masks=(masks.flip(1).float() * 2 - 1) * 10)
        loss = instance_loss(dict(pred, aux_outputs=[]), boxes, labels, masks, [2])
        self.assertLess(loss[1].item(), .001)
        reverse = {key: value.flip(1) for key, value in pred.items()}
        duplicate = dict(reverse, aux_outputs=[pred, reverse, pred])
        for lab, mask in ((labels, masks), (labels.flip(1), masks.flip(1)), (labels.flip(1), masks)):
            torch.testing.assert_close(instance_loss(duplicate, boxes, lab, mask, [2]), loss)

    def test_ignore_partial_cells_and_preserve_one_pixel_foreground(self):
        boxes = torch.tensor([[[.5, .5, .1, .1]]])
        labels = torch.tensor([[8]])
        masks = torch.full((1, 1, 4, 12), -1, dtype=torch.int8)
        masks[:, :, :, 2:8] = 0
        masks[0, 0, 3, 3] = 1
        logits = torch.tensor([[[[-5., -3., .7]]]], requires_grad=True)
        pred = dict(pred_logits=torch.zeros(1, 1, 9), pred_boxes=boxes,
                    pred_masks=logits, aux_outputs=[])
        _, loss = instance_loss(pred, boxes, labels, masks, [1])
        # A stride-4 cell covers 16 pixels. Compare to an explicit constant logit per cell.
        visible = masks >= 0
        full = logits.repeat_interleave(4, 2).repeat_interleave(4, 3)[visible]
        target = masks[visible].float()
        p = full.sigmoid()
        dice = 1 - (2 * (p * target).sum() + 16) / (p.sum() + target.sum() + 16)
        torch.testing.assert_close(loss, F.binary_cross_entropy_with_logits(full, target) + dice)
        loss.backward()
        self.assertLess(logits.grad[0, 0, 0, 0].item(), 0)
        self.assertEqual(logits.grad[0, 0, 0, 2].item(), 0)

    def test_only_matched_predictions_receive_mask_gradients_in_every_layer(self):
        boxes = torch.tensor([[[.5, .5, .5, .5]], [[0., 0., 0., 0.]]])
        labels = torch.tensor([[8], [-1]])
        masks = torch.ones(2, 1, 8, 8, dtype=torch.int8)
        masks[1] = -1
        layers = []
        for i in range(4):
            logits = torch.full((2, 60, 9), -4.)
            logits[0, i, 8] = 4.
            layers.append(dict(pred_logits=logits.requires_grad_(), pred_boxes=boxes.expand(-1, 60, -1),
                               pred_masks=torch.zeros(2, 60, 2, 2, requires_grad=True)))
        encoder = dict(pred_logits=torch.zeros(2, 1, 9, requires_grad=True), pred_boxes=boxes)
        pred = dict(layers[0], aux_outputs=[*layers[1:], encoder])
        det, mask = instance_loss(pred, boxes, labels, masks, [1, 0])
        torch.testing.assert_close(det, detection_loss(pred, boxes, labels, [1, 0]))
        (det + mask).backward()
        for i, layer in enumerate(layers):
            grad = layer["pred_masks"].grad
            self.assertEqual(torch.nonzero(grad.abs().sum((2, 3))).tolist(), [[0, i]])
            self.assertTrue(torch.isfinite(grad).all())
        self.assertGreater(encoder["pred_logits"].grad.abs().sum().item(), 0)

    def test_empty_or_unannotated_masks_produce_zero_gradient(self):
        for n in (0, 1):
            masks = torch.full((1, n, 8, 8), -1, dtype=torch.int8)
            logits = torch.randn(1, 2, 2, 2, requires_grad=True)
            pred = dict(pred_logits=torch.zeros(1, 2, 9), pred_boxes=torch.ones(1, 2, 4),
                        pred_masks=logits, aux_outputs=[])
            det, mask = instance_loss(pred, torch.ones(1, n, 4), torch.zeros(1, n, dtype=torch.long), masks, [n])
            self.assertTrue(torch.isfinite(det))
            self.assertEqual(mask.item(), 0.)
            mask.backward()
            self.assertEqual(logits.grad.abs().sum().item(), 0.)


if __name__ == "__main__":
    unittest.main()
