"""Check loss normalization, coordinate inversion, and RF-DETR transfer on CPU."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torchvision.ops import box_convert

from archive.shipdraft.geometry import letterbox_geometry, transform_boxes
from draft_bench.data import PUBLIC
from draft_bench.losses import detection_loss, water_loss
from draft_perception import RFMultiTask
from draft_perception.geometry import restore
from draft_perception.weights import task_state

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

    def test_rf_gradient_reaches_both_branches(self):
        model = RFMultiTask(hw=(128, 64), queries=16)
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
        self.assertFalse(model.backbone._forward_hooks)

    def test_restore_native_model_without_pretraining(self):
        model = RFMultiTask(hw=(128, 64), queries=16).eval()
        image = torch.rand(1, 3, *model.hw)
        with tempfile.TemporaryDirectory() as tmp, torch.inference_mode():
            checkpoint = Path(tmp) / "task.pt"
            torch.save(dict(model=model.state_dict(), hw=model.hw, classes=PUBLIC), checkpoint)
            restored = RFMultiTask.from_checkpoint(checkpoint).eval()
            self.assertTrue(restored.shared_decoder)
            torch.testing.assert_close(restored.state_dict(), model.state_dict(), atol=0, rtol=0)
            torch.testing.assert_close(restored(image), model(image))
            torch.save(dict(model=model.state_dict(), hw=model.hw, classes=PUBLIC[::-1]), checkpoint)
            with self.assertRaisesRegex(ValueError, "character order"):
                RFMultiTask.from_checkpoint(checkpoint)

    def test_restore_previous_nano_keeps_dense_water_head(self):
        model = RFMultiTask(hw=(128, 64), queries=16, shared_decoder=False).eval()
        image = torch.rand(1, 3, *model.hw)
        with tempfile.TemporaryDirectory() as tmp, torch.inference_mode():
            checkpoint = Path(tmp) / "dense.pt"
            torch.save(dict(model=model.state_dict(), hw=model.hw), checkpoint)
            restored = RFMultiTask.from_checkpoint(checkpoint).eval()
            self.assertFalse(restored.shared_decoder)
            torch.testing.assert_close(restored.state_dict(), model.state_dict(), atol=0, rtol=0)
            torch.testing.assert_close(restored(image), model(image))

    def test_legacy_task_key_mapping(self):
        original = {
            "detector._kp_active_mask": torch.empty(0, 0),
            "detector.backbone.0.encoder.encoder.embeddings.cls_token": 1,
            "detector.backbone.0.encoder.encoder.encoder.layer.5.attention.attention.key.bias": 2,
            "detector.backbone.0.projector.stages.0.0.m.0.cv2.bn.weight": 3,
            "detector.transformer.enc_out_class_embed.0.weight": 4,
            "detector.transformer.decoder.layers.1.linear1.bias": 5,
            "water.layers.6.weight": 6,
        }
        self.assertEqual(task_state(original), {
            "backbone.encoder.embeddings.cls_token": 1,
            "backbone.encoder.blocks.5.attention.key.bias": 2,
            "backbone.projector.blocks.0.1.norm.weight": 3,
            "detector.enc_class.weight": 4,
            "detector.layers.1.linear1.bias": 5,
            "water.layers.6.weight": 6,
        })

    @unittest.skipUnless(WEIGHTS.is_file(), "Requires local Nano COCO weights")
    def test_rf_coco_transfer_keeps_both_character_heads(self):
        net = RFMultiTask(weights=WEIGHTS, hw=(128, 64), queries=16)
        self.assertEqual(net.backbone.encoder.embeddings.position_embeddings.shape, (1, 33, 384))
        self.assertEqual(net.detector.query_feat.weight.shape, (16, 256))
        self.assertEqual(net.detector.water_query.weight.shape, (1, 256))
        for classifier in (net.detector.class_embed, net.detector.enc_class):
            torch.testing.assert_close(classifier.bias.sigmoid(), torch.full((len(PUBLIC),), .01))


if __name__ == "__main__":
    unittest.main()
