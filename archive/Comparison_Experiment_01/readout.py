"""MTL-VDR 的刻度修正算法。

qu_correct 接受按纵坐标排序的候选刻度。由 python archive/Comparison_Experiment_01/predict.py 调用。
原实现取自 ShipDraft-Paper 68d7f6f。
"""
from dataclasses import replace


def qu_correct(scales):
    """Algorithm 1, with signed vertical displacements in Eq. 9."""
    trusted = [
        scale for index, scale in enumerate(scales)
        if any(abs(scale.units-other.units) == 2 and abs(scale.y-other.y) < 2.3 * scale.height
               for other in scales[max(index-1, 0):index] + scales[index+1:index+2])
    ]
    if len(trusted) < 2:
        return scales
    occupied = {scale.units for scale in trusted}
    corrected = []
    for scale in scales:
        if scale in trusted:
            corrected.append(scale)
            continue
        neighbors = sorted(trusted, key=lambda other: abs(scale.y - other.y))
        anchor = neighbors[0]
        neighbor = next((other for other in neighbors[1:] if abs(other.y-anchor.y) > 1e-6), None)
        if neighbor is None:
            continue
        estimate = anchor.units + (scale.y-anchor.y) * (neighbor.units-anchor.units) / (neighbor.y-anchor.y)
        step = 2 * round(estimate / 2)
        # Choose the nearest vacant 0.2 m tick, including on an exact tie.
        while step in occupied:
            distance = 2
            candidates = (step-distance, step+distance)
            while all(candidate in occupied for candidate in candidates):
                distance += 2
                candidates = (step-distance, step+distance)
            step = min((candidate for candidate in candidates if candidate not in occupied),
                       key=lambda candidate: abs(candidate-estimate))
        occupied.add(step)
        corrected.append(replace(scale, units=step))
    return sorted(corrected, key=lambda scale: scale.y)
