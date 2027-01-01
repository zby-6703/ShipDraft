"""Physical constraints of the default reader, independent of weights or reference depths."""
import unittest

import numpy as np

from archive.reading_v7.compare import paired
from shipdraft.algorithm import StructureConstrainedVesselDraftDepthEstimation, extract_waterline


NAMES = "0123456789M"


def read(words, centers=None, heights=None, scores=None, water_y=180, dx=0, duplicate=False):
    centers = centers if centers is not None else [12 + 15*i for i in range(len(words))]
    heights = heights if heights is not None else [10] * len(words)
    boxes, labels = [], []
    for i, (word, y, h) in enumerate(zip(words, centers, heights, strict=True)):
        for col, char in enumerate(word):
            if char == "_":
                continue
            x = 20 + 10*col + dx*i
            boxes.append([x, y-h/2, x+9, y+h/2])
            labels.append(NAMES.index(char))
    if scores is None:
        scores = [.9] * len(boxes)
    if duplicate:
        boxes.extend([boxes[0]] * 4)
        labels.extend([0] * 4)
        scores.extend([.75] * 4)
    water = np.zeros((200, 128), dtype=bool)
    water[water_y:] = True
    return StructureConstrainedVesselDraftDepthEstimation(NAMES).estimate_with_details(
        boxes[::-1], labels[::-1], scores[::-1], water)


class TickTest(unittest.TestCase):
    def test_borrow_partial_glyph_and_duplicate_queries(self):
        result = read(["3M", "28", "36", "2_"], dx=4, duplicate=True)
        self.assertTrue(result.success)
        self.assertEqual([s.corrected for s in result.scales], ["3M", "28", "26", "24"])
        self.assertEqual([s.raw_char for s in result.scales], ["3M", "28", "36", "2"])

    def test_zero_alias_and_metre_outside_old_template(self):
        a = read(["80", "78", "_6"], water_y=54)
        b = read(["8M", "78", "76"], water_y=54)
        self.assertAlmostEqual(a.depth, b.depth)
        self.assertEqual([s.value for s in a.scales], [8., 7.8, 7.6])
        self.assertEqual(read(["10", "08", "06"]).scales[-1].corrected, "06")

    def test_correct_fraction_and_interpolate_across_whole_metre(self):
        result = read(["34", "32", "28", "24", "24"], [12, 27, 57, 72, 87], water_y=105)
        self.assertEqual([s.corrected for s in result.scales], ["34", "32", "3M", "28", "26", "24"])
        missing, = [s for s in result.scales if s.is_inferred]
        self.assertEqual((missing.y_center, missing.raw_char), (42., None))
        self.assertAlmostEqual(result.depth, 2.2)

    def test_measured_spacing_takes_priority_over_shrinking_boxes(self):
        result = read(["34", "32", "30", "24", "22"], [12, 42, 72, 162, 192],
                      [25, 25, 21, 18, 17], water_y=198)
        self.assertEqual([s.corrected for s in result.scales if s.is_inferred], ["28", "26"])

    def test_same_phase_without_metre_or_tied_integer_does_not_choose_a_range_end(self):
        for words in (["_8", "_6", "_4"], ["38", "26"], ["_M"], ["3_"]):
            result = read(words)
            self.assertIsNone(result.depth)
            self.assertEqual(result.debug_info["msg"], "ambiguous_scale")

    def test_companion_cannot_create_an_extra_row(self):
        result = read(["28", "26"], scores=[.12, .9, .12, .11], water_y=24)
        self.assertEqual([s.corrected for s in result.scales], ["28"])
        self.assertFalse(read(["28"], scores=[.25, .25]).success)

    def test_reflection_and_empty_water_columns(self):
        result = read(["3M", "28", "48"], water_y=35)
        self.assertEqual([s.corrected for s in result.scales], ["3M", "28"])
        self.assertIsNone(read(["18"], water_y=5).depth)
        mask = np.zeros((30, 12), dtype=np.uint8)
        mask[15:, 5:8] = 2
        mask[1, 5] = 2
        self.assertEqual(extract_waterline(mask, 2), 15)
        self.assertEqual(extract_waterline(mask, 2, (0, 4)), -1)

    def test_comparison_separates_coverage_changes_from_error_reductions(self):
        def rows(errors):
            return [dict(name=str(i), truth_m=2., error_cm=e) for i, e in enumerate(errors)]
        result = paired(rows([1., None, 120.]), rows([None, 30., 3.]))
        self.assertEqual((result["common"], result["lost"], result["gained"]), (1, 1, 1))
        self.assertEqual((result["old_mae_cm"], result["new_mae_cm"]), (120., 3.))
        with self.assertRaises(ValueError):
            paired(rows([1.]), rows([]))


if __name__ == "__main__":
    unittest.main()
