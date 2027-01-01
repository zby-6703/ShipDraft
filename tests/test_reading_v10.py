"""Physical constraints and ambiguity in the minimum-edit scale decoder."""
from collections import Counter
from fractions import Fraction
from itertools import combinations, product
import unittest

import numpy as np

from archive.reading_v10.evaluate import ambiguity, character_counts, character_matches
from archive.reading_v10.matcher import ScaleMatcher, decode, mark, offsets, predict
from archive.reading_v10.probe import record
from archive.reading_v7.algorithm import DetBox, GlobalTemplate
from shipdraft.vision import CLASS_NAMES


class ScaleCodeTest(unittest.TestCase):
    def test_metric_alphabet_and_borrow(self):
        for tick, level in enumerate(reversed(GlobalTemplate().sequence), 1):
            self.assertEqual(mark(tick), level["int_char"] + level["dec_char"])
            self.assertEqual(tick / 5, level["value"])
        self.assertEqual(decode(["3M", "28", "36", "2_"], [1, 1, 1]), ([[15, 14, 13, 12]], 1, 2))
        self.assertEqual(decode(["6M", "8", "6"], [1, 1])[0], [[30, 29, 28]])
        self.assertEqual(decode(["8M", "78"], [1], max_tick=45)[0], [[40, 39]])

    def test_no_forced_absolute_metres(self):
        paths, edits, margin = decode(["_8", "_6"], [1.2])
        self.assertEqual(paths, [[k, k-1] for k in range(4, 30, 5)])
        self.assertEqual((edits, margin), (0, 0))
        self.assertEqual(ambiguity(paths), "metres_only")
        self.assertEqual(ambiguity([[11], [12]]), "phase")
        self.assertEqual(ambiguity([[17, 16], [18, 16]]), "spacing")
        self.assertEqual(decode(["38", "26"], [1.2]), ([[14, 13], [19, 18]], 1, 0))
        self.assertEqual(decode(["38", "34"], [2.6])[0], [[19, 17]])
        self.assertEqual(decode(["3_", "32"], [2.3])[0], [[17, 16], [18, 16]])
        self.assertEqual(decode(["3M"] * 31, [1] * 30), ([], None, None))
        self.assertEqual(decode(["02"], [], max_tick=1), ([[1]], 0, None))

    def test_common_pitch_breakpoints_against_exhaustive_intervals(self):
        # For each decreasing triple intersect the exact intervals for its two jumps.
        for gaps in product((1, 2, 3, 4), repeat=2):
            legal = set()
            for c, b, a in combinations(range(1, 9), 3):
                bounds = [(Fraction(2*n-1, 2*g), Fraction(2*n+1, 2*g))
                          for n, g in zip((a-b, b-c), gaps)]
                lo = max(x for x, _ in bounds)
                if lo <= 1 and lo < min(y for _, y in bounds):
                    legal.add((a, b, c))
            paths, _, _ = decode(["__"] * 3, gaps, max_tick=8)
            self.assertCountEqual(map(tuple, paths), legal)
        self.assertNotIn((0, 1, 2), list(offsets([1.3, 3.9], 29)))
        with self.assertRaises(ValueError):
            decode(["3M", "28"], [np.nan])

    def test_one_substitution_cannot_close_a_three_edit_margin(self):
        rows = ["3M", "28", "26"]
        paths, _, margin = decode(rows, [1, 1])
        self.assertEqual(margin, 3)
        for i, col, glyph in product(range(3), range(2), CLASS_NAMES):
            other = rows.copy()
            word = list(other[i])
            word[col] = glyph
            other[i] = "".join(word)
            self.assertEqual(decode(other, [1, 1])[0], paths)


def boxes_for(rows):
    return [DetBox(c, x, y, x+10, y+10, .9) for y, word in rows
            for x, c in zip((10, 20), word, strict=True) if c != "_"]


def run(rows, water=True):
    boxes = boxes_for(rows)
    mask = np.zeros((100, 60), bool)
    mask[49:] = water
    return predict([[b.x1, b.y1, b.x2, b.y2] for b in boxes],
                   [CLASS_NAMES.index(b.cls_name) for b in boxes], [b.conf for b in boxes], mask, CLASS_NAMES)


class ScaleReadingTest(unittest.TestCase):
    def test_missing_row_and_singletons(self):
        rows = [(5, "3M"), (31, "_6"), (44, "24")]
        result = run(rows)
        self.assertEqual(result["observed"], ["3M", "__", "6", "24"])
        self.assertEqual(result["consensus"], ["3M", "28", "26", "24"])
        self.assertEqual(result["tick_paths"], [[15, 13, 12]])
        self.assertEqual(result["waterline_y_raw"], 49.)
        # Balanced pairs give a vertical PCA axis, unlike the off-centre singleton.
        vertical = run([(5, "3M"), (31, "26"), (44, "24")])
        self.assertAlmostEqual(vertical["draft_m"], 3 - .2 * (46-10)/13)
        self.assertEqual(run(rows[::-1]), result)
        self.assertEqual(run(rows, False)["status"], "no_water_at_scale")

    def test_partial_consensus_and_matcher_reuse(self):
        partial = run([(5, "38"), (18, "26")])
        self.assertEqual(partial["consensus"], ["?8", "?6"])
        self.assertEqual(partial["status"], "ambiguous_scale")
        self.assertIsNone(partial["draft_m"])
        self.assertEqual(run([])["status"], "No boxes")
        matcher = ScaleMatcher()
        matcher.process(boxes_for([(5, "3M")]))
        self.assertEqual(matcher.paths, [[15]])
        matcher.process([])
        self.assertEqual((matcher.grid, matcher.paths, matcher.consensus), ([], [], []))

    def test_corrections_use_one_to_one_matches_and_count_damage(self):
        result = run([(5, "3M"), (18, "28"), (31, "36")])
        sample = dict(boxes=sum(result["boxes"], []), labels=[3, 7, 2, 6, 2, 5])
        counts = character_counts(result, sample)
        self.assertEqual((counts["matched"], counts["fixed"], counts["damaged"]), (6, 1, 0))
        sample["labels"][4] = 3
        sample["boxes"][1] = sample["boxes"][0]
        counts = character_counts(result, sample)
        self.assertEqual((counts["matched"], counts["fixed"], counts["damaged"]), (5, 0, 1))

    def test_target_recovery_does_not_imply_whole_scale_recovery(self):
        counts = Counter()
        record(counts, {0: "3", 1: "?", 2: "4"}, {0: "3", 1: "M", 2: "2"}, {0})
        self.assertEqual((counts["targets_correct"], counts["all_correct"]), (1, 0))
        self.assertEqual((counts["corrupted"], counts["untouched_undecided"]), (1, 1))

    def test_common_character_requires_the_same_neighbor_and_annotation(self):
        before = run([(5, "3M")])
        sample = dict(boxes=before["boxes"][0], labels=[3, 7])
        _, original = character_matches(before, sample)
        moved = run([(5, "3M")])
        moved["boxes"][0][1][0] += 1
        _, changed = character_matches(moved, sample)
        self.assertEqual(len(changed), 2)
        self.assertTrue(original.keys().isdisjoint(changed))
        reversed_sample = dict(boxes=sample["boxes"][::-1], labels=[7, 3])
        _, reordered = character_matches(before, reversed_sample)
        self.assertTrue(original.keys().isdisjoint(reordered))
