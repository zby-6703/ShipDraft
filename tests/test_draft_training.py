"""Run isolation, loss normalization and original canvas coordinate checks."""
import io
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torchvision.ops import box_convert

from shipdraft.geometry import letterbox_geometry, restore_instances, transform_boxes
from shipdraft.losses import detection_loss
from shipdraft.train import main


class TrainingTest(unittest.TestCase):
    def test_resume_cannot_silently_start_a_new_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "missing"
            for args in ([], ["--output", str(missing)]):
                with patch("sys.argv", ["train", "--resume", *args]), redirect_stderr(io.StringIO()) as err:
                    with self.assertRaises(SystemExit) as exit_code:
                        main()
                    self.assertEqual(exit_code.exception.code, 2)
                    self.assertIn("--resume requires --output", err.getvalue())
            self.assertFalse(missing.exists())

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

    def test_undo_rounded_letterbox_and_filter_padding_boxes(self):
        geo = letterbox_geometry((111, 29), (128, 64))
        boxes = np.array([[1, 10, 20, 60], [-20, 0, -1, 1]])
        pred = box_convert(torch.tensor(transform_boxes(boxes, geo)), "cxcywh", "xyxy").numpy()
        mask = np.zeros((128, 64), np.float32)
        x, y = geo["offset_xy"]
        h, w = geo["resized_hw"]
        mask[y:y+h, x:x+w] = 1
        result = restore_instances(geo, pred, np.array([8, 0]), np.array([.8, .4]), np.stack([mask, mask]), 0.)
        np.testing.assert_allclose(result.boxes, boxes[:1])
        np.testing.assert_array_equal(result.labels, [8])
        np.testing.assert_array_equal(result.scores, [.8])
        self.assertEqual(result.water_mask().shape, (111, 29))
        self.assertTrue(result.water_mask().all())


if __name__ == "__main__":
    unittest.main()
