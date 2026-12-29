"""Check transfer boundaries without downloading any weights or using a GPU."""
from pathlib import Path
import tempfile
import unittest

import torch
from torch import nn

from archive.comparison.pretrained import fingerprints, initialized_model, load_visual


class TransferTest(unittest.TestCase):
    def test_missing_or_changed_weights_fail_before_model_construction(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            with self.assertRaises(FileNotFoundError):
                fingerprints(folder, ["shipdraft"])
            file = folder / "rtv4_hgnetv2_s_coco.pth"
            file.write_bytes(b"original")
            hashes = fingerprints(folder, ["shipdraft"])
            file.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Initialization changed"):
                initialized_model("shipdraft", folder, hashes)

    def test_visual_transfer_preserves_new_heads(self):
        visual = nn.Module()
        mapping = {"backbone": "backbone", "encoder": "encoder",
                   "decoder_layers": "decoder.decoder.layers", "enc_output": "decoder.enc_output"}
        source = {"encoder.feature_projector.0.weight": torch.zeros(2, 2)}
        for index, (key, prefix) in enumerate(mapping.items(), 1):
            visual.add_module(key, nn.Linear(2, 2, bias=False))
            source[prefix + ".weight"] = torch.full((2, 2), float(index))
        visual.mask_head = nn.Linear(2, 2)
        before = visual.mask_head.weight.clone()
        source["mask_head.weight"] = torch.zeros_like(before)
        load_visual(visual, source)
        self.assertTrue(torch.equal(before, visual.mask_head.weight))
        for key, prefix in mapping.items():
            self.assertTrue(torch.equal(getattr(visual, key).weight, source[prefix + ".weight"]))
        del source["decoder.decoder.layers.weight"]
        with self.assertRaises(KeyError):
            load_visual(visual, source)


if __name__ == "__main__":
    unittest.main()
