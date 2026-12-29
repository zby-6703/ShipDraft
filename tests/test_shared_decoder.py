"""CPU checks for joint character/water queries and the original dense water head."""
import unittest
from contextlib import ExitStack

import torch

from draft_bench.losses import detection_loss, water_loss
from draft_perception import CLASS_NAMES, RFMultiTask


class SharedDecoderTest(unittest.TestCase):
    def _forward(self, model, count):
        calls = []
        with ExitStack() as stack:
            for i, layer in enumerate(model.detector.layers):
                hook = layer.register_forward_pre_hook(
                    lambda _, args, index=i: calls.append((index, args[0].shape[1])))
                stack.enter_context(hook)
            output = model(torch.rand(2, 3, 128, 64))
        self.assertEqual(calls, [(0, count), (1, count)])
        self.assertEqual(output["mask_logits"].shape, (2, 128, 64))
        self.assertEqual(len(output["aux_outputs"]), 2)
        for pred in (output, *output["aux_outputs"]):
            self.assertEqual(pred["pred_logits"].shape, (2, 16, len(CLASS_NAMES)))
            self.assertEqual(pred["pred_boxes"].shape, (2, 16, 4))
        return output

    def _check_gradient(self, parameter):
        self.assertIsNotNone(parameter.grad)
        self.assertTrue(torch.isfinite(parameter.grad).all())
        self.assertGreater(parameter.grad.abs().max().item(), 0)

    def test_each_task_reaches_both_shared_layers(self):
        model = RFMultiTask(hw=(128, 64), queries=16)
        pred = self._forward(model, 17)
        mask = torch.zeros_like(pred["mask_logits"])
        mask[:, 64:] = 1
        water_loss(pred["mask_logits"], mask).backward(retain_graph=True)
        self._check_gradient(model.detector.water_query.weight)
        self._check_gradient(model.backbone.encoder.embeddings.patch.weight)
        self._check_gradient(model.water.pixels[0].weight)
        self._check_gradient(model.water.mask_embed.weight)
        for layer in model.detector.layers:
            self._check_gradient(layer.cross_attn.value_proj.weight)

        # Use only the final character predictions so auxiliary losses cannot hide a detach.
        model.zero_grad(set_to_none=True)
        detection_loss(dict(pred, aux_outputs=[]), torch.tensor([[[.5, .4, .2, .1]]] * 2),
                       torch.zeros(2, 1, dtype=torch.long), [1, 1]).backward()
        for layer in model.detector.layers:
            self._check_gradient(layer.cross_attn.value_proj.weight)

    def test_legacy_mask_bypasses_decoder(self):
        model = RFMultiTask(hw=(128, 64), queries=16, shared_decoder=False)
        pred = self._forward(model, 16)
        self.assertIsNone(model.detector.water_query)
        water_loss(pred["mask_logits"], torch.ones_like(pred["mask_logits"])).backward()
        self._check_gradient(model.water.layers[0].weight)
        self.assertTrue(all(p.grad is None for p in model.detector.parameters()))


if __name__ == "__main__":
    unittest.main()
