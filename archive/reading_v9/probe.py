"""Controlled single-row tests on public validation glyphs. No draft references."""
import argparse
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from shipdraft.data import DATA, FOLDERS, load_split
from shipdraft.runtime import configure
from shipdraft.vision import CLASS_NAMES
from .glyph import WEIGHTS, load_model
from .rerank import predict


def pairs(row):
    """Select isolated, spatially adjacent integer/decimal pairs by annotation."""
    boxes = np.asarray(row["boxes"]).reshape(-1, 4)
    x, y = ((boxes[:, 2:] + boxes[:, :2])/2).T
    w, h = (boxes[:, 2:] - boxes[:, :2]).T
    for i, label in enumerate(row["labels"]):
        same = np.flatnonzero(abs(y - y[i]) < .4*h[i])
        if len(same) != 2 or CLASS_NAMES[label] not in "01234":
            continue
        j = same[same != i][0]
        second = CLASS_NAMES[row["labels"][j]]
        if .5*w[j] <= x[j]-x[i] <= 1.5*w[j] and second in "M2468":
            level = int(CLASS_NAMES[label]) + (0 if second == "M" else int(second)/10)
            if level > 0:
                yield boxes[[i, j]], label, row["labels"][j], level


def probe(model, root):
    totals = {}
    for row in load_split(root, "val"):
        image = cv2.imread(str(root / FOLDERS["val"] / row["name"]), cv2.IMREAD_GRAYSCALE)
        for boxes, left, right, expected in pairs(row):
            # Provide an artificial horizontal waterline below the row only to
            # invoke the reader. Evaluate the discrete scale, never this depth.
            mask = np.zeros_like(image)
            mask[int(boxes[:, 3].max()):] = 1
            if not mask.any():
                continue
            for case in ("clean", "wrong_integer", "wrong_without_support", "wrong_strong", "missing_left", "missing_right"):
                p = np.zeros((2, len(CLASS_NAMES)))
                p[0, left], p[1, right] = .85, .85
                if case.startswith("wrong"):
                    p[0, left] = .4 if case == "wrong_integer" else 0.
                    p[0, (4, 4, 3, 2, 0)[left]] = .9 if case == "wrong_strong" else .75
                elif case == "missing_left":
                    p[0] = 0.
                elif case == "missing_right":
                    p[1] = 0.
                prior, results, _ = predict(model, image, boxes, p, mask)
                stats = totals.setdefault(case, Counter())
                stats["total"] += 1
                for name, result in {"v8.3": prior, **results}.items():
                    stats[name] += int(result.get("levels_m") == [expected] and result["draft_m"] is not None)
    return totals


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    parser.add_argument("--data", type=Path, default=DATA)
    args = parser.parse_args()
    configure(threads=3)
    print(probe(load_model(args.weights, "cuda"), args.data))
