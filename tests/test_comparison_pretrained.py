"""Check transfer boundaries without downloading any weights or using a GPU."""
from pathlib import Path
import tempfile
import unittest

import torch
from torch import nn

from archive.comparison.pretrained import fingerprints, initialized_model, load_resnet50, load_visual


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

    def test_resnet_mapping_skips_inserted_layers(self):
        from detectron2.modeling.backbone.resnet import BasicStem, BottleneckBlock
        from torchvision.models import resnet50

        net = nn.Module()
        net.stem = BasicStem(3, 64, norm="BN")
        channels = 64
        for i, depth in enumerate((3, 4, 6, 3)):
            layers = []
            for j in range(depth):
                layers.append(BottleneckBlock(channels, 256 << i, bottleneck_channels=64 << i, norm="BN",
                                              stride=2 if i and j == 0 else 1, stride_in_1x1=False))
                if j == 0:
                    layers.append(nn.Identity())
                channels = 256 << i
            setattr(net, f"res{i+2}", nn.Sequential(*layers))
        net.res3[1] = nn.Linear(2, 2)
        before = net.res3[1].weight.clone()
        source = resnet50().state_dict()
        source["layer2.0.downsample.1.running_mean"].fill_(.25)
        load_resnet50(net, source)
        self.assertTrue(torch.equal(before, net.res3[1].weight))
        self.assertTrue(torch.equal(net.res3[2].conv2.weight, source["layer2.1.conv2.weight"]))
        self.assertTrue(torch.equal(net.res3[0].shortcut.norm.running_mean,
                                    source["layer2.0.downsample.1.running_mean"]))
        del source["layer2.1.conv2.weight"]
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            load_resnet50(net, source)


if __name__ == "__main__":
    unittest.main()
