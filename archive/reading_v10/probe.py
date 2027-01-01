"""Controlled character recovery on annotated MLT-VDR validation rows, without depth or water."""
import argparse
from collections import Counter
import json
from pathlib import Path

from archive.reading_v9.probe import pairs
from archive.reading_v7.algorithm import DetBox, GridPatternMatcher
from shipdraft.data import DATA, load_split
from shipdraft.vision import CLASS_NAMES
from .matcher import ScaleMatcher


class BaselineMatcher(GridPatternMatcher):
    """Expose only the rows reconstructed after the original reader's score check."""

    def __init__(self):
        super().__init__()
        self.grid, self.consensus = [], []

    def _reconstruct_results(self, grid_rows, start_idx, row_step, min_proj):
        scales = super()._reconstruct_results(grid_rows, start_idx, row_step, min_proj)
        self.grid = grid_rows[:len(scales)]
        window = self.template.sequence[start_idx:start_idx + len(scales)]
        self.consensus = [item["int_char"] + item["dec_char"] for item in window]
        return scales


def replay(group, edits, matcher):
    """Locate each output by its surviving input boxes, never by predicted character or level."""
    boxes, identities = [], []
    for i, (coords, left, right, _) in enumerate(group):
        row = []
        for col, label in enumerate((left, right)):
            char = edits.get((i, col), CLASS_NAMES[label])
            if char is not None:
                row.append(DetBox(char, *map(float, coords[col]), .95))
        boxes.extend(row)
        identities.append(frozenset(map(id, row)))
    matcher.process(boxes)
    index = {frozenset(map(id, row.boxes)): k for k, row in enumerate(matcher.grid) if row.boxes}
    matched = [index.get(key) for key in identities]
    for i, key in enumerate(identities):
        if not key:  # A deleted interior row must be the sole empty row between its two neighbors.
            a, b = matched[i-1], matched[i+1]
            if a is not None and b == a + 2 and not matcher.grid[a+1].boxes:
                matched[i] = a + 1
    return {(i, col): matcher.consensus[k][col] if k is not None else "?"
            for i, k in enumerate(matched) for col in (0, 1)}


def trials(truth, ticks):
    yield "clean", {}
    for (i, col), char in truth.items():
        side = ("left", "right")[col]
        yield "missing_" + side, {(i, col): None}
        pair = [truth[i, 0], truth[i, 1]]
        for other in ("01234", "M2468")[col]:
            pair[col] = other
            if other != char and pair != ["0", "M"]:
                yield "wrong_" + side, {(i, col): other}
    for i in range(1, len(ticks) - 1):
        if ticks[i-1] - ticks[i] == ticks[i] - ticks[i+1] == 1:
            yield "missing_row", {(i, 0): None, (i, 1): None}


def record(counts, decoded, truth, targets):
    """Count individual target characters, fully recovered trials and damage to untouched text."""
    counts["trials"] += 1
    counts["targets_correct"] += all(decoded[k] == truth[k] for k in targets)
    counts["all_correct"] += decoded == truth
    for key, expected in truth.items():
        value = decoded[key]
        if key in targets:
            counts["correct" if value == expected else "undecided" if value == "?" else "wrong"] += 1
        else:
            counts["untouched"] += 1
            counts["corrupted"] += value not in ("?", expected)
            counts["untouched_undecided"] += value == "?"


def probe(root):
    groups = Counter()
    readers = {"baseline": BaselineMatcher, "v10": ScaleMatcher}
    results = {name: {"single": {}, "multiple": {}} for name in readers}
    for sample in load_split(root, "val"):
        group = sorted(pairs(sample), key=lambda p: p[0][:, [1, 3]].mean())
        ticks = [round(level * 5) for *_, level in group]
        if not group:
            groups["no_pairs"] += 1
            continue
        if any(a <= b for a, b in zip(ticks, ticks[1:])):
            groups["non_decreasing_step"] += 1
            continue
        kind = "single" if len(group) == 1 else "multiple"
        groups[kind] += 1
        truth = {(i, col): CLASS_NAMES[label] for i, (_, left, right, _) in enumerate(group)
                 for col, label in enumerate((left, right))}
        for case, edits in trials(truth, ticks):
            for name, reader in readers.items():
                counts = results[name][kind].setdefault(case, Counter(
                    trials=0, targets_correct=0, all_correct=0, correct=0, wrong=0, undecided=0,
                    untouched=0, corrupted=0, untouched_undecided=0))
                record(counts, replay(group, edits, reader()), truth, edits or truth)
    return dict(images=groups, **results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    print(json.dumps(probe(parser.parse_args().data), indent=2))
