"""Check local votes independently of any trained checkpoint or private dataset."""
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from archive.reading_v9.evaluate import changes
from archive.reading_v9.glyph import BACKGROUND, inputs, network, patch as crop
from archive.reading_v9.probe import pairs
from archive.reading_v9.rerank import predict
from archive.reading_v9.train import backgrounds
from shipdraft.vision import CLASS_NAMES


def replay(left, right, local, *, x=14, water=True):
    gray = np.zeros((64, 64), dtype=np.uint8)
    mask = np.zeros_like(gray)
    mask[32:] = water
    boxes, probs = [], []
    for i, scores in enumerate((left, right)):
        if scores:
            boxes.append([x+9*i, 10, x+9*i+10, 20])
            probs.append([scores.get(k, 0.) for k in CLASS_NAMES])

    def classify(model, image, crops):
        assert len(crops) == 3 * len(local)
        p = np.zeros((len(local), BACKGROUND+1))
        for i, (digit, weight) in enumerate(local):
            p[i, -1] = 1 - weight
            if digit is not None:
                p[i, CLASS_NAMES.index(digit)] = weight
        return p.repeat(3, axis=0)

    with patch("archive.reading_v9.rerank.classify", classify):
        return predict(None, gray, boxes, np.array(probs).reshape(-1, BACKGROUND), mask)


class LocalReadingTest(TestCase):
    def test_patch_is_centered_and_constant_inputs_are_finite(self):
        image = np.arange(48*48, dtype=np.uint8).reshape(48, 48)
        patch = crop(image, (8, 8, 40, 40))
        np.testing.assert_array_equal(image, patch)
        samples = torch.tensor(np.stack([patch, patch*0]))
        self.assertEqual(inputs(samples)[1].count_nonzero(), 0)
        self.assertTrue(torch.isfinite(inputs(samples, augment=True)).all())
        with torch.no_grad():
            self.assertEqual(network()(inputs(samples)).shape, (2, BACKGROUND + 1))
        with self.assertRaises(ValueError):
            crop(image, (1, 1, 1, 2))

    def test_negative_crops_exclude_known_neighbors(self):
        boxes = [[10, 10, 20, 20], [19, 10, 29, 20]]
        self.assertEqual(list(backgrounds(boxes, 40)), [(0, 10, 10, 20), (29, 10, 39, 20)])
        self.assertEqual(list(pairs({"boxes": [], "labels": []})), [])

    def test_paired_integer_guard_resolves_conflicting_rows_without_local_vote(self):
        boxes = [[10, 5, 20, 15], [19, 5, 29, 15], [10, 20, 20, 30], [19, 20, 29, 30]]
        mask = np.zeros((60, 40), dtype=np.uint8)
        mask[43:] = 1
        p = np.zeros((4, BACKGROUND))
        p[0, [0, 4]] = [.65, .15]
        p[2, [0, 4]] = [.4, .75]
        p[1, CLASS_NAMES.index("6")] = p[3, CLASS_NAMES.index("4")] = .94
        background = np.zeros((6, BACKGROUND+1))
        background[:, -1] = 1.
        with patch("archive.reading_v9.rerank.classify", return_value=background):
            src, results, _ = predict(None, mask, boxes, p, mask)
        self.assertEqual(src["levels_m"], [.6, .4])
        self.assertEqual(results["v9.1"]["levels_m"], [4.6, 4.4])
        self.assertEqual(results["v9.4"]["levels_m"], [4.6, 4.4])
        self.assertEqual(results["v9.3_soft"]["rank"], 1)

    def test_same_level_cannot_collect_both_neighbor_votes(self):
        _, results, _ = replay(None, {"4": .9}, [("4", .95), ("4", .82)])
        self.assertEqual(results["v9.4"]["levels_m"], [4.4])
        self.assertAlmostEqual(results["v9.4"]["gain"], .9)

    def test_local_majority_can_change_metre_but_not_pitch(self):
        src, results, trace = replay({"2": .7}, {"8": .9}, [("3", .97)])
        self.assertEqual(src["levels_m"], [2.8])
        self.assertEqual(results["v9.1"]["levels_m"], [2.8])
        self.assertEqual(results["v9.4"]["levels_m"], [3.8])
        self.assertAlmostEqual(results["v9.4"]["draft_m"] - src["draft_m"], 1.)
        self.assertEqual(trace[0]["kind"], "left")

    def test_strong_left_needs_corroborating_secondary_evidence(self):
        _, protected, _ = replay({"4": .9}, {"8": .9}, [("3", .99)])
        self.assertEqual(protected["v9.3"]["levels_m"], [3.8])
        self.assertEqual(protected["v9.4"]["levels_m"], [4.8])
        _, revised, _ = replay({"4": .9, "3": .35}, {"8": .9}, [("3", .99)])
        self.assertEqual(revised["v9.4"]["levels_m"], [3.8])

    def test_background_is_not_a_vote_for_five(self):
        src, results, _ = replay({"2": .4}, {"8": .9}, [(None, 0.)])
        self.assertTrue(all(r["draft_m"] == src["draft_m"] for r in results.values()))

    def test_missing_column_requires_agreement_and_minimum_support(self):
        _, low, _ = replay(None, {"M": .9}, [("3", .74)])
        self.assertEqual(low["v9.4"]["rank"], 1)
        _, left, _ = replay(None, {"M": .9}, [("3", .9)])
        self.assertEqual(left["v9.2"]["levels_m"], [6.])
        self.assertEqual(left["v9.4"]["levels_m"], [3.])
        _, right, _ = replay({"3": .9}, None, [("M", .9)])
        self.assertEqual(right["v9.4"]["levels_m"], [3.])
        _, both, _ = replay(None, {"4": .9}, [("3", .95), ("8", .82)])
        self.assertEqual(both["v9.4"]["levels_m"], [3.4])

    def test_no_virtual_character_outside_image_or_without_reading(self):
        _, outputs, trace = replay(None, {"M": .8}, [], x=-9)
        self.assertEqual(trace, [])
        self.assertEqual(outputs["v9.4"]["rank"], 1)
        for left, right in [(None, None), ({"3": .85}, {"M": .9})]:
            _, outputs, trace = replay(left, right, [], water=False)
            self.assertEqual(trace, [])
            self.assertTrue(all(r["draft_m"] is None for r in outputs.values()))

    def test_changes_only_pairs_measured_references(self):
        def row(x):
            return dict(name="a", truth_m=3., waterline_y_raw=14., error_cm=x)
        a = [row(4.9), row(30), row(None), row(20)]
        b = [row(201), row(2), row(7), row(20+1e-12)]
        comparison = changes(a, b)
        self.assertEqual(comparison["n"], 3)
        for key in ("improved", "worse", "lost_lt5_to_gt20", "increase_gt100", "gt20_to_lt10"):
            self.assertEqual(comparison[key], 1)
