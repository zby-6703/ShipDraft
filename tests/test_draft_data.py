"""Conversion, split isolation and instance supervision using synthetic LabelMe pairs."""
import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import torch

from shipdraft.convert import convert
from shipdraft.data import Crops, load_split, original_targets, read_labelme, scan, training_batch
from shipdraft.vision import IMAGE_HW, WATER_ID


class DraftDataTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name)
        self.public, self.hybrid, self.root = base / "original", base / "hybrid", base / "shipdraft"
        for split, names in (("train", [("a", 1), ("b", 2), ("c", 2), ("d", 3)]),
                             ("val", [("v", 2)]), ("test", [("t", 3)])):
            rows = ["filename,true_depth"]
            for name, value in names:
                self._image(self.public, split, name, value, water=name != "a")
                self._image(self.hybrid, split, name, value, labels="8")
                rows.append(f"{name}.png,2.63")
            if split == "train":
                self._image(self.hybrid, split, "pl_drop", 4, labels="18")
                self._image(self.hybrid, split, "pl_keep", 5, labels="5")
                rows += ["pl_drop.png,1.9", "pl_keep.png,1.6"]
            if split == "test":
                self._image(self.hybrid, split, "pl_null", 6, labels="")
                rows.append("pl_null.png,")
            (self.hybrid / f"{split}_draft_values.csv").write_text("\n".join(rows))
        self._image(self.hybrid, "all", "pl_keep", 5, labels="5")

    def _image(self, root, split, name, value, *, labels="67", water=True):
        for kind in ("images", "detect_labels", "segment_labels"):
            (root / kind / split).mkdir(parents=True, exist_ok=True)
        pixels = np.full((32, 16, 3), value, np.uint8)
        self.assertTrue(cv2.imwrite(str(root / "images" / split / f"{name}.png"), pixels))
        (root / "detect_labels" / split / f"{name}.txt").write_text(
            "".join(f"{c} {0.375+i*0.25} 0.25 0.5 0.25\n" for i, c in enumerate(labels)))
        (root / "segment_labels" / split / f"{name}.txt").write_text("0 0 .5 1 .5 1 1 0 1" if water else "")

    def migrate(self):
        return convert(self.public, self.hybrid, self.root)

    def test_public_original_annotations_and_duplicates_preserved(self):
        self.migrate()
        manifest = scan(self.root, include_tests=True)
        parts = manifest["splits"]
        self.assertEqual([r["name"] for r in parts["train"]], ["a.png", "b.png", "c.png", "d.png"])
        self.assertEqual(len(manifest["duplicates"]), 3)
        self.assertTrue(all(r["truth"] is None for r in parts["train"] + parts["val"]))
        row, = parts["test"]
        self.assertEqual(row["truth"], 2.63)
        boxes, labels, mask = original_targets(row)
        np.testing.assert_array_equal(boxes, [[2, 4, 10, 12], [6, 4, 14, 12]])
        np.testing.assert_array_equal(labels, [6, 7])
        self.assertEqual(mask.shape, (32, 16))
        self.assertEqual((mask[0, 0], mask[-1, 0]), (0, 1))
        doc = json.loads((self.root / "MLT-VDR/train/b.json").read_text())
        self.assertEqual(doc["draft depth"], 2.63)
        self.assertEqual(doc["imagePath"], "b.png")
        self.assertEqual([s["label"] for s in doc["shapes"]], ["8", "M", "water"])
        self.assertIsNone(doc["imageData"])
        self.assertFalse(list(self.root.rglob("*.csv")))

    def test_private_filter_uses_glyph_and_not_numeric_id_five(self):
        self.assertEqual(self.migrate()["excluded_plc"], 1)
        rows = load_split(self.root, "field")
        self.assertEqual([r["name"] for r in rows], ["pl_keep.png", "pl_null.png"])
        self.assertEqual(rows[0]["labels"], [5])
        self.assertEqual(rows[0]["truth"], 1.6)
        self.assertIsNone(rows[1]["truth"])
        self.assertIsNone(original_targets(rows[1])[0])
        self.assertFalse((self.root / "PLC/train").exists())

    def test_reviewed_plc_is_flat_and_keeps_public_and_legacy_glyphs_separate(self):
        self.migrate()
        plc = self.root / "PLC"
        legacy = plc / "test"
        manifest = scan(self.root, include_tests=True)
        self.assertFalse(Crops(self.root, manifest, "field").m_as_zero)
        for path in legacy.iterdir():
            path.rename(plc / path.name)
        legacy.rmdir()
        manifest = scan(self.root, include_tests=True)
        field = Crops(self.root, manifest, "field")
        self.assertTrue(field.m_as_zero)
        self.assertFalse(Crops(self.root, manifest, "test").m_as_zero)
        self.assertEqual(field.folder, plc)
        self.assertEqual(len(field), 2)
        self.assertEqual(field[0][0].shape, (3, *IMAGE_HW))

    def test_reject_ambiguous_plc_directories(self):
        self.migrate()
        plc = self.root / "PLC"
        (plc / "another.png").touch()
        with self.assertRaisesRegex(ValueError, "both PLC"):
            load_split(self.root, "field")

    def test_training_needs_no_source_or_held_out_files(self):
        self.migrate()
        for path in [self.public, self.hybrid, self.root / "PLC", self.root / "MLT-VDR/test"]:
            path.rename(path.with_name(path.name + "_unused"))
        self.assertEqual(set(scan(self.root)["splits"]), {"train", "val"})

    def test_cannot_overwrite_annotations(self):
        self.migrate()
        with self.assertRaises(FileExistsError):
            self.migrate()

    def test_mismatched_public_image_or_missing_csv_row_is_not_silently_relabelled(self):
        self._image(self.hybrid, "val", "v", 90)
        with self.assertRaisesRegex(ValueError, "Cannot match"):
            self.migrate()
        self.assertFalse((self.root / "MLT-VDR").exists())
        self._image(self.hybrid, "val", "v", 2)
        (self.hybrid / "val_draft_values.csv").write_text("filename,true_depth\n")
        with self.assertRaisesRegex(ValueError, "No reading row"):
            self.migrate()

    def test_edited_json_and_pair_validation(self):
        self.migrate()
        path = self.root / "MLT-VDR/train/a.json"
        doc = json.loads(path.read_text())
        doc["shapes"][0]["points"].reverse()
        path.write_text(json.dumps(doc))
        self.assertEqual(read_labelme(path.with_suffix(".png"))["boxes"][0], [2, 4, 10, 12])
        doc["shapes"][0]["label"] = "5"
        path.write_text(json.dumps(doc))
        with self.assertRaisesRegex(ValueError, "Unexpected"):
            scan(self.root)
        path.unlink()
        with self.assertRaisesRegex(ValueError, "same-stem"):
            scan(self.root)

    def test_private_pixels_cannot_overlap_public(self):
        self._image(self.hybrid, "train", "pl_keep", 2)
        self.migrate()
        with self.assertRaisesRegex(ValueError, "Overlapping field"):
            scan(self.root, include_tests=True)

    def test_instance_rectangles_and_optional_water(self):
        self.migrate()
        data = Crops(self.root, scan(self.root), "train")
        images, boxes, labels, masks, counts = training_batch([data[0, 0], data[1, 0]])
        self.assertEqual(images.shape, (2, 3, *IMAGE_HW))
        self.assertEqual(masks.shape, (2, 3, *IMAGE_HW))
        self.assertEqual(counts, [2, 3])
        self.assertEqual(labels.tolist(), [[6, 7, -1], [6, 7, WATER_ID]])
        self.assertTrue((masks[0, 2] == -1).all())
        expected = torch.zeros_like(masks[1])
        expected[0, 64:192, 32:160] = 1
        expected[1, 64:192, 96:224] = 1
        expected[2, 256:, :] = 1
        torch.testing.assert_close(masks[1], expected)
        torch.testing.assert_close(boxes[1], torch.tensor([
            [.375, .25, .5, .25], [.625, .25, .5, .25], [.5, .75, 1., .5],
        ]))

    def test_padding_and_query_capacity(self):
        for root in (self.public, self.hybrid):
            cv2.imwrite(str(root / "images/train/b.png"), np.ones((16, 16, 3), np.uint8))
        self.migrate()
        data = Crops(self.root, scan(self.root), "train")
        _, boxes, labels, masks = data[1, 0]
        self.assertTrue((masks[:, :128] == -1).all())
        self.assertTrue((masks[:, 384:] == -1).all())
        self.assertTrue((masks[:, 128:384] >= 0).all())
        self.assertEqual(labels[-1], WATER_ID)
        torch.testing.assert_close(boxes[-1], torch.tensor([.5, .625, 1., .25]))
        path = self.root / "MLT-VDR/train/b.json"
        doc = json.loads(path.read_text())
        doc["shapes"] = [doc["shapes"][0]] * 60 + [doc["shapes"][-1]]
        path.write_text(json.dumps(doc))
        with self.assertRaisesRegex(ValueError, "too many instances"):
            scan(self.root)


if __name__ == "__main__":
    unittest.main()
