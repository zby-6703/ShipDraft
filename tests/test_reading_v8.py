"""Controlled glyph ambiguity, missing scales and confidence tests for the V8 ablations."""
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from archive.reading_v8.evaluate import compare, metrics, paired, withhold_flagged
from archive.reading_v8.matcher import JointReader, decode
from shipdraft.runtime import read_json, write_json
from shipdraft.vision import CLASS_NAMES


def predict(stage, rows, truth=None, *, water=True):
    boxes, probabilities = [], []
    for y, left, right in rows:
        for x, glyph in zip((10, 19), (left, right)):
            if glyph is None:
                continue
            boxes.append([x, y, x + 10, y + 10])
            dist = glyph if isinstance(glyph, dict) else {glyph: .95}
            probabilities.append([dist.get(c, 0.) for c in CLASS_NAMES])
    mask = np.zeros((100, 60), dtype=bool)
    mask[49:] = water
    reader = JointReader(stage)
    reader.add_scores("item", truth, boxes, np.array(probabilities).reshape(-1, len(CLASS_NAMES)), mask)
    return reader.rows[0]


class JointReadingTest(unittest.TestCase):
    def test_decode_matches_exhaustive_search_per_terminal(self):
        rng = np.random.default_rng(12)
        unary = rng.random((4, 7))
        costs = rng.random((3, 7, 7))
        costs[:, *np.tril_indices(7)] = np.inf
        scores, paths = decode(unary, costs)
        self.assertEqual(len(scores), 4)
        for score, path in zip(scores, paths):
            candidates = []
            for prefix in combinations(range(path[-1]), 3):
                state = (*prefix, path[-1])
                reward = sum(unary[i, k] for i, k in enumerate(state))
                cost = sum(costs[i, a, b] for i, (a, b) in enumerate(zip(state, state[1:])))
                candidates.append((reward - cost, state))
            best, expected = max(candidates)
            self.assertAlmostEqual(score, best)
            self.assertEqual(tuple(path), expected)

    def test_nonwinning_character_can_change_the_whole_meter(self):
        hard = [(5, {"4": .75}, "M"), (20, {"2": .8}, "8")]
        soft = [(5, {"4": .75}, "M"), (20, {"2": .8, "3": .65}, "8")]
        self.assertEqual(predict("v8.1", hard)["levels_m"], [3., 2.8])
        self.assertEqual(predict("v8.1", soft)["levels_m"], [4., 3.8])

    def test_single_three_can_be_left_and_is_not_given_the_reference(self):
        rows = [(5, "3", None), (20, "2", "8")]
        a = predict("v8.3", rows, 1.1)
        b = predict("v8.3", rows, 4.1)
        self.assertEqual(a["levels_m"], [3., 2.8])
        self.assertEqual(a["draft_m"], b["draft_m"])
        self.assertEqual(a["alternatives"], b["alternatives"])
        self.assertEqual(a["flags"], b["flags"])

    def test_joint_decoding_can_revise_a_gap(self):
        rows = [(5, "3", "8"), (22.5, "3", "4")]
        fixed = predict("v8.1", rows)
        joint = predict("v8.2", rows)
        self.assertAlmostEqual(fixed["levels_m"][0] - fixed["levels_m"][1], .2)
        self.assertEqual(joint["levels_m"], [3.8, 3.4])
        self.assertEqual(joint["waterline_y_raw"], fixed["waterline_y_raw"])

    def test_only_m_is_ambiguous_and_withholding_is_separate(self):
        row = predict("v8.3", [(5, None, "M")], truth=2.8)
        self.assertIn("weak_integer", row["flags"])
        self.assertIn("competing_depth", row["flags"])
        self.assertEqual(row["alternatives"][0]["gap"], 0.)
        filtered = withhold_flagged([row])
        self.assertEqual(metrics([row])["coverage"], 1.)
        self.assertEqual(metrics(filtered)["coverage"], 0.)
        self.assertIsNone(filtered[0]["draft_m"])
        self.assertEqual(paired([row], filtered)["n"], 0)

    def test_weak_companion_does_not_move_the_observed_row(self):
        rows = [(5, {"3": .25}, "M")]
        a = predict("v8.2", rows)
        b = predict("v8.3", rows)
        self.assertEqual(b["levels_m"], [3.])
        self.assertEqual(b["weak_pairs"], 1)
        self.assertIn("weak_integer", b["flags"])
        self.assertAlmostEqual(a["draft_m"] - b["draft_m"], 3.)
        self.assertEqual(a["waterline_y_raw"], b["waterline_y_raw"])

    def test_read_failures_and_infeasible_paths(self):
        self.assertEqual(predict("v8.3", [])["status"], "No boxes")
        dry = predict("v8.3", [(5, "3", "M")], truth=2.8, water=False)
        self.assertIsNone(dry["draft_m"])
        self.assertEqual(dry["status"], "no_water_at_scale")
        self.assertNotIn("alternatives", dry)
        self.assertEqual(predict("v8.2", [(15*i, "3", "M") for i in range(31)])["status"],
                         "Matching failed")

    def test_cache_replay_preserves_confidence_and_separates_ablation(self):
        with TemporaryDirectory() as tmp:
            folder, output = Path(tmp) / "val", Path(tmp) / "results"
            folder.mkdir()
            write_json(folder / "manifest.json", dict(split="val", checkpoint="synthetic", classes=CLASS_NAMES,
                                                      rows=[dict(name="x", truth=3.52)]))
            p = np.zeros((4, len(CLASS_NAMES)))
            p[np.arange(4), [4, 7, 2, 6]] = [.75, .95, .8, .95]
            p[2, 3] = .65
            boxes = [[10, 5, 20, 15], [19, 5, 29, 15], [10, 20, 20, 30], [19, 20, 29, 30]]
            mask = np.zeros((100, 60), dtype=bool)
            mask[49:] = True
            np.savez(folder / "x.npz", boxes=boxes, probabilities=p, mask=mask)
            with patch("builtins.print"):
                compare(folder, output, 2)
            full = read_json(output / "v8.3.json")[0]
            top1 = read_json(output / "v8.3_top1.json")[0]
            self.assertEqual(full["waterline_y_raw"], top1["waterline_y_raw"])
            self.assertAlmostEqual(full["draft_m"] - top1["draft_m"], 1.)
            self.assertEqual(read_json(output / "summary.json")["secondary_scores"]["gt20_to_lt10"], 1)

    def test_failed_and_unreferenced_rows_do_not_count_as_fixes(self):
        dry = predict("v8.3", [(5, "3", "M")], truth=1., water=False)
        missing = predict("v8.3", [(5, "3", "M")])
        self.assertEqual(metrics([dry, missing])["valid"], 1)
        self.assertEqual(paired([dry, missing], [dry, missing]), {"n": 0})
        with self.assertRaisesRegex(ValueError, "waterline"):
            paired([dry], [dict(dry, waterline_y_raw=10)])
