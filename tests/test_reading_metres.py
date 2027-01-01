"""Whole-metre probes use character scores only. Reference alignment stays offline."""
import unittest

import numpy as np

from archive.reading_metres.compare import shifts, winner
from archive.reading_metres.diagnose import (
    align, anchor_evidence, integer_offset, observations, reference_tick, replace_columns, translations,
)
from shipdraft.algorithm import _depth, decode
from shipdraft.vision import CLASS_NAMES


def example(words, left_scores, alternatives=None, scale=1):
    boxes, probs = [], []
    for i, (word, score) in enumerate(zip(words, left_scores, strict=True)):
        for column, char in enumerate(word):
            x, y = column * 10, i * 15
            boxes.append([x, y, x+9, y+10])
            p = np.zeros(len(CLASS_NAMES))
            p[CLASS_NAMES.index(char)] = .9 if column else score
            if not column and alternatives:
                extra, value = alternatives[i]
                p[CLASS_NAMES.index(extra)] = value
            probs.append(p)
    p = np.array(probs)
    rows, ids = observations(np.array(boxes) * scale, p.argmax(1), p.max(1))
    return rows, ids, p


class MetreTests(unittest.TestCase):
    def test_shift_preserves_fraction_spacing_and_missing_rows(self):
        rows, _, _ = example(["40", "36"], [.8, .8])
        self.assertEqual(reference_tick(rows[0]), 20)
        ticks = [20, 18]
        choices = translations(rows, ticks)
        self.assertEqual(choices[0]["shift_m"], 0)
        self.assertEqual({x["shift_m"] for x in choices}, set(range(-3, 6)))
        for option in choices:
            d = option["shift_m"]
            self.assertAlmostEqual(_depth(rows, [t+5*d for t in ticks], 27), _depth(rows, ticks, 27)+d)

    def test_shift_only_when_both_support_the_same_translation(self):
        for scale in (1, 3):
            rows, ids, p = example(["4M", "28"], [.8, .9], scale=scale)
            path = decode(rows)
            self.assertEqual(path, [15, 14])
            self.assertEqual(shifts(rows, path, 25*scale, ids, p), (1, 1, 1))
        rows, ids, p = example(["38", "46"], [.5, .7], [("4", .4), ("1", .1)])
        self.assertEqual(shifts(rows, decode(rows), 25, ids, p), (-1, 0, 0))

    def test_no_change_without_an_anchor_or_with_tied_votes(self):
        rows, ids, p = example(["38"], [.5], [("2", .49)])
        self.assertEqual(shifts(rows, decode(rows), 10, ids, p), (0, 0, 0))
        rows, ids, p = example(["26", "4"], [.6, .9])
        self.assertEqual(shifts(rows, [13, 12], 25, ids, p), (0, 0, 0))
        self.assertEqual(winner({2: .8, 1: .8}), 0)
        self.assertEqual(winner({}), 0)

    def test_alignment_excludes_incomplete_references_and_keeps_coordinates(self):
        rows, _, _ = example(["28", "26"], [.5, .7])
        refs, _, _ = example(["48", "4"], [.9, .9])
        matched = align(rows, refs)
        self.assertEqual(matched, {0: 0})
        edited = replace_columns(rows, refs, matched, ["first"])
        self.assertEqual(edited[0].first, rows[0].first._replace(char="4"))
        self.assertEqual(edited[1], rows[1])
        far = refs[0]._replace(first=refs[0].first._replace(x=80))
        self.assertEqual(replace_columns(rows, [far], matched, ["first"]), rows)

    def test_integer_offset_requires_consistent_differences_and_a_complete_reference(self):
        def measure(*refs):
            return integer_offset([dict(tick=15-i, target_tick=t) for i, t in enumerate(refs)])
        self.assertEqual(measure(20, 19, None), -1)
        self.assertEqual(measure(15, 14), 0)
        self.assertIsNone(measure(15, 19))
        self.assertIsNone(measure(16, 15))
        self.assertIsNone(measure(None))

    def test_rank_is_diagnostic_only_and_skips_singletons(self):
        rows, _, p = example(["28", "3"], [.7, .8], [("3", .2), ("1", .1)])
        ticks = [14, 13]
        case = dict(integer_offset_m=-1, translations=translations(rows, ticks),
                    observed=[dict(tick=14, indices=[0, 1], observed="28"),
                              dict(tick=13, indices=[2], observed="3")])
        anchor_evidence(case, None)
        self.assertIsNone(case["best_left_rank"])
        anchor_evidence(case, p)
        self.assertEqual(case["best_left_rank"], 2)


if __name__ == "__main__":
    unittest.main()
