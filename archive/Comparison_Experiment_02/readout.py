"""VDDNet 的刻度图匹配算法。

wang_graph 从候选刻度构造有向无环图并选择路径。由 python archive/Comparison_Experiment_02/predict.py 调用。
原实现取自 ShipDraft-Paper 68d7f6f。
"""
from itertools import combinations
import math

import numpy as np


def wang_graph(scales):
    """Algorithm 1 and Eqs. 16–24. Graph vertices each contain two draft marks."""
    vertices = []
    for i, j in combinations(range(len(scales)), 2):
        first, second = scales[i], scales[j]
        dx, dy = second.x - first.x, second.y - first.y
        delta = first.units - second.units
        if dy > 0 and delta > 0:
            vertices.append((i, j, delta / math.hypot(dx, dy), math.atan2(abs(dx), dy),
                             first.score+second.score))
    if not vertices:
        return [max(scales, key=lambda scale: scale.score)] if scales else []
    # Sorting by start y is a topological order because all edges strictly descend.
    units = np.asarray(vertices)
    top = np.array([scales[i].y for i, _, _, _, _ in vertices])
    bottom = np.array([scales[j].y for _, j, _, _, _ in vertices])
    slopes, angles, confidence = units[:, 2:].T
    best = np.ones(len(vertices))  # virtual start edge, paper weight 1
    evidence = confidence.copy()
    parent = np.full(len(vertices), -1, dtype=int)
    for index in range(1, len(vertices)):
        possible = np.flatnonzero(bottom[:index] < top[index])
        if not len(possible):
            continue
        consistency = np.minimum(slopes[possible], slopes[index]) / np.maximum(slopes[possible], slopes[index])
        alignment = (1+np.cos(angles[possible]-angles[index])) / 2
        weights = best[possible] + 10 * (.7*consistency + .3*alignment)
        # Confidence breaks equal maximum-weight paths, including isolated vertices.
        tied = np.flatnonzero(np.isclose(weights, weights.max(), rtol=0, atol=1e-10))
        winner = tied[np.argmax(evidence[possible[tied]])]
        predecessor = possible[winner]
        best[index], evidence[index], parent[index] = weights[winner], evidence[predecessor]+confidence[index], predecessor
    tied = np.flatnonzero(np.isclose(best+1, best.max()+1, rtol=0, atol=1e-10))
    cursor = tied[np.argmax(evidence[tied])]
    path = []
    while cursor >= 0:
        path.extend(vertices[cursor][:2])
        cursor = parent[cursor]
    return [scales[i] for i in sorted(set(path))]
