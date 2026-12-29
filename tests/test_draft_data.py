"""Split and label invariants for public-only detector training."""
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import torch

from draft_bench.data import HW, PUBLIC, Crops, annotations, original_targets, scan, training_batch
from draft_perception import INSTANCE_HW, INSTANCE_QUERIES, WATER_ID


class DraftDataTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.public = Path(tmp.name) / "public"
        self.hybrid = Path(tmp.name) / "hybrid"
        # Three repeated training images: across test, across val and within train.
        self._image(self.public, "test", "ref.png", 1)
        self._image(self.public, "val", "val.png", 2)
        self._image(self.public, "train", "d.png", 3)
        self._image(self.public, "train", "c.png", 3)
        self._image(self.public, "train", "b.png", 2)
        self._image(self.public, "train", "a.png", 1, labels="57", water=False)
        # Only the reading, never the repaired annotation, comes from the hybrid copy.
        self._image(self.hybrid, "test", "ref.png", 1, labels="2", water=False)
        self._image(self.hybrid, "train", "pl_drop.png", 4, labels="18")
        self._image(self.hybrid, "train", "pl_keep.png", 5, labels="5")
        self._image(self.hybrid, "val", "pl_val.jpg", 6)
        self._image(self.hybrid, "test", "extra_pl_test.png", 7, labels="")
        self._image(self.hybrid, "all", "pl_keep.png", 5)
        for split, rows in (
            ("train", "pl_drop.png,1.5\npl_keep.png,1.6"),
            ("val", "pl_val.jpg,1.7"),
            ("test", "ref.png,1.8\nextra_pl_test.png,"),
        ):
            (self.hybrid / f"{split}_draft_values.csv").write_text(f"filename,true_depth\n{rows}\n")

    def _image(self, root, split, name, value, labels="7", water=True):
        for kind in ("images", "detect_labels", "segment_labels"):
            (root / kind / split).mkdir(parents=True, exist_ok=True)
        pixels = np.full((32, 16, 3), value, np.uint8)
        self.assertTrue(cv2.imwrite(str(root / "images" / split / name), pixels))
        txt = Path(name).with_suffix(".txt")
        (root / "detect_labels" / split / txt).write_text(
            "".join(f"{c} 0.5 0.25 0.5 0.25\n" for c in labels)
        )
        (root / "segment_labels" / split / txt).write_text("0 0 0.5 1 0.5 1 1 0 1" if water else "")

    def test_public_duplicates_are_retained_in_filename_order(self):
        manifest = scan(self.public, self.hybrid)
        splits = manifest["splits"]
        self.assertEqual([r["name"] for r in splits["train"]], ["a.png", "b.png", "c.png", "d.png"])
        self.assertEqual([r["duplicate_of"] for r in manifest["duplicates"]],
                         ["test/ref.png", "val/val.png", "train/c.png"])
        self.assertTrue(all(r["truth"] is None for r in splits["train"] + splits["val"]))
        row, = splits["test"]
        self.assertEqual(row["truth"], 1.8)
        boxes, labels, mask = original_targets(row)
        self.assertEqual(PUBLIC[labels[0]], "M")
        np.testing.assert_array_equal(boxes, [[4, 4, 12, 12]])
        self.assertEqual(mask.shape, (32, 16))
        self.assertEqual((mask[0, 0], mask[-1, 0]), (0, 1))

    def test_training_requires_neither_hybrid_data_nor_test_images(self):
        (self.public / "images/test").rename(self.public / "unused")
        splits = scan(self.public)["splits"]
        self.assertEqual(set(splits), {"train", "val"})
        self.assertEqual(len(splits["train"]), 4)

    def test_field_excludes_whole_images_by_glyph_not_yolo_id_five(self):
        manifest = scan(self.public, self.hybrid)
        self.assertEqual(manifest["excluded"], [dict(name="pl_drop.png", reason="contains_digit_5")])
        rows = manifest["splits"]["field"]
        self.assertEqual([r["name"] for r in rows], ["pl_keep.png", "pl_val.jpg", "extra_pl_test.png"])
        self.assertEqual([r["truth"] for r in rows], [1.6, 1.7, None])
        self.assertEqual(PUBLIC[annotations(rows[0])[1][0]], "6")
        self.assertIsNone(annotations(rows[-1])[0])

    def test_excluded_image_still_triggers_leakage_check(self):
        self._image(self.hybrid, "train", "pl_drop.png", 3, labels="8")
        with self.assertRaisesRegex(ValueError, "Overlapping field"):
            scan(self.public, self.hybrid)

    def test_refuse_mismatched_test_reading(self):
        self._image(self.hybrid, "test", "ref.png", 99)
        with self.assertRaisesRegex(ValueError, "different pixels"):
            scan(self.public, self.hybrid)

    def test_public_source_rejects_field_name_or_class(self):
        self._image(self.public, "train", "c.png", 9, labels="8")
        with self.assertRaisesRegex(ValueError, "Invalid class"):
            scan(self.public, self.hybrid)
        self._image(self.public, "train", "00_pl_1.png", 8)
        with self.assertRaisesRegex(ValueError, "Unexpected field"):
            scan(self.public, self.hybrid)

    def test_training_batch_ignores_missing_water_and_padded_labels(self):
        dataset = Crops(self.public, self.hybrid, scan(self.public, self.hybrid), "train")
        images, boxes, labels, masks, lengths = training_batch([dataset[0, 0], dataset[1, 0]])
        self.assertEqual(tuple(images.shape), (2, 3, *HW))
        self.assertEqual(tuple(boxes.shape), (2, 2, 4))
        self.assertEqual(lengths, [2, 1])
        self.assertEqual(labels.tolist(), [[5, 7], [7, -1]])
        self.assertTrue((masks[0] == -1).all())
        self.assertTrue((masks[1] == 1).any())

    def test_instance_inputs_match_detection_baselines_and_support_legacy_size(self):
        manifest = scan(self.public)
        self.assertEqual(INSTANCE_HW, HW)
        self.assertEqual(INSTANCE_HW, (512, 256))
        for group, item in (("train", (0, 3408)), ("val", 0)):
            args = (self.public, None, manifest, group)
            baseline = Crops(*args)[item][0]
            current = Crops(*args, instances=True)[item][0]
            torch.testing.assert_close(current, baseline, rtol=0, atol=0)
            legacy = Crops(*args, instances=True, instance_hw=(384, 192))[item][0]
            self.assertEqual(legacy.shape, (3, 384, 192))

    def test_instances_have_independent_rectangles_and_optional_water(self):
        (self.public / "detect_labels/train/b.txt").write_text(
            "6 0.375 0.25 0.5 0.25\n7 0.625 0.25 0.5 0.25\n"
        )
        data = Crops(self.public, None, scan(self.public), "train", instances=True)
        images, boxes, labels, masks, counts = training_batch([data[0, 0], data[1, 0]])
        self.assertEqual(images.shape, (2, 3, *INSTANCE_HW))
        self.assertEqual(masks.shape, (2, 3, *INSTANCE_HW))
        self.assertEqual(masks.dtype, torch.int8)
        self.assertEqual(counts, [2, 3])
        self.assertEqual(labels.tolist(), [[5, 7, -1], [6, 7, WATER_ID]])
        self.assertTrue((masks[0, 2] == -1).all())
        expected = torch.zeros_like(masks[1])
        expected[0, 64:192, 32:160] = 1
        expected[1, 64:192, 96:224] = 1
        expected[2, 256:, :] = 1
        torch.testing.assert_close(masks[1], expected)
        torch.testing.assert_close(boxes[1], torch.tensor([
            [.375, .25, .5, .25], [.625, .25, .5, .25], [.5, .75, 1., .5],
        ]))

    def test_instance_padding_and_water_bounds_follow_the_polygon(self):
        # A square crop occupies the middle 256 rows. The water triangle
        # reaches the bottom edge of the crop but must not leak into padding.
        path = self.public / "images/train/b.png"
        self.assertTrue(cv2.imwrite(str(path), np.ones((16, 16, 3), np.uint8)))
        (self.public / "segment_labels/train/b.txt").write_text("0 0 0.5 1 1 0 1")
        manifest = scan(self.public, self.hybrid)
        data = Crops(self.public, self.hybrid, manifest, "train", instances=True)
        _, boxes, labels, masks = data[1, 0]
        self.assertEqual(labels.tolist(), [7, WATER_ID])
        self.assertTrue((masks[:, :128] == -1).all())
        self.assertTrue((masks[:, 384:] == -1).all())
        self.assertTrue((masks[:, 128:384] >= 0).all())
        self.assertEqual((masks[1, 288, 16].item(), masks[1, 288, 240].item()), (1, 0))
        # A vertex on the bottom edge may be clipped during rasterization.
        # The target box must fit the actual foreground pixels.
        y, x = torch.where(masks[1] == 1)
        corners = torch.tensor([x.min(), y.min(), x.max() + 1, y.max() + 1])
        cx, cy, w, h = boxes[1] * torch.tensor([256, 512, 256, 512])
        torch.testing.assert_close(torch.tensor([cx - w/2, cy - h/2, cx + w/2, cy + h/2]), corners.float())
        for group in ("val", "test", "field"):
            evaluation = Crops(self.public, self.hybrid, manifest, group, instances=True)
            image, geometry, index = evaluation[0]
            self.assertEqual(image.shape, (3, *INSTANCE_HW))
            self.assertEqual(geometry["image_hw"], INSTANCE_HW)
            self.assertEqual(index, 0)
            self.assertEqual(len(evaluation), len(manifest["splits"][group]))

    def test_instance_limit_includes_water_and_rejects_private_classes(self):
        self._image(self.public, "train", "a.png", 1, labels="7" * INSTANCE_QUERIES, water=False)
        manifest = scan(self.public)
        data = Crops(self.public, None, manifest, "train", instances=True)
        self.assertEqual(len(data[0, 0][2]), INSTANCE_QUERIES)
        row = manifest["splits"]["train"][0]
        row["segment"] = "0 0 0.5 1 0.5 1 1 0 1"
        with self.assertRaisesRegex(ValueError, "60 instances"):
            Crops(self.public, None, manifest, "train", instances=True)
        row["detection"] = "8 0.5 0.25 0.5 0.25"
        with self.assertRaisesRegex(ValueError, "Invalid class"):
            Crops(self.public, None, manifest, "train", instances=True)


if __name__ == "__main__":
    unittest.main()
