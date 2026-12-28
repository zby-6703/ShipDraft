"""Reading, coverage and paired bootstrap metrics used in the paper."""
import numpy as np


def rows_for(samples, readings, earlier=()):
    rows = []
    for sample, (draft, water, status) in zip(samples, readings, strict=True):
        truth, valid = sample["truth"], sample["reading_valid"]
        rows.append(dict(name=sample["name"], truth_m=truth, reading_valid=valid,
                         scales=len(sample["target"]["classes"]), overlap=sample["image_sha256"] in earlier,
                         draft_m=draft, water_y_px=water, status=status,
                         error_cm=100 * abs(draft - truth) if valid and draft is not None else None))
    return rows


def metrics(rows):
    valid = sum(bool(row["reading_valid"]) for row in rows)
    measured = np.array([row["error_cm"] for row in rows if row["error_cm"] is not None])
    missing, hits = valid-len(measured), int((measured <= 4).sum())
    return dict(images=len(rows), valid=valid, measured=len(measured), missing=missing, within4=hits,
                over20=int((measured > 20).sum()), at_least100=int((measured >= 100).sum()),
                mae_cm=float(measured.mean()) if len(measured) else None,
                median_cm=float(np.median(measured)) if len(measured) else None,
                p95_cm=float(np.percentile(measured, 95)) if len(measured) else None,
                max_cm=float(measured.max()) if len(measured) else None,
                coverage=len(measured)/valid if valid else None, within4_rate=hits/valid if valid else None,
                penalized_mae_cm=float((measured.sum()+missing*100.)/valid) if valid else None)


def bootstrap(values):
    if len(values) == 0:
        return None
    draws = np.random.default_rng(3408).integers(0, len(values), (5000, len(values)))
    return np.percentile(values[draws].mean(1), [2.5, 97.5]).tolist()


def paired(v5, direct):
    pairs = list(zip(v5, direct, strict=True))
    if any((a["name"], a["reading_valid"]) != (b["name"], b["reading_valid"]) for a, b in pairs):
        raise ValueError("Paired sample mismatch")
    errors = np.array([a["error_cm"]-b["error_cm"] for a, b in pairs
                       if a["error_cm"] is not None and b["error_cm"] is not None])
    hits = np.array([int(a["error_cm"] is not None and a["error_cm"] <= 4)
                     - int(b["error_cm"] is not None and b["error_cm"] <= 4)
                     for a, b in pairs if a["reading_valid"]])
    hit_interval = bootstrap(hits)
    return dict(common_readings=len(errors), common_mae_delta_cm=float(errors.mean()) if errors.size else None,
                all_image_within4_delta_pp=100 * float(hits.mean()) if hits.size else None,
                all_image_within4_image_bootstrap95_pp=[100 * x for x in hit_interval] if hit_interval else None,
                mae_delta_bootstrap95_cm=bootstrap(errors))


def summarize(records):
    filters = dict(all=lambda row: True, without_earlier_rgb=lambda row: not row["overlap"],
                   singleton=lambda row: row["scales"] == 1, multiple=lambda row: row["scales"] > 1)
    result = {}
    for name, keep in filters.items():
        groups = {key: [row for row in values if keep(row)] for key, values in records.items()}
        result[name] = {"metrics": {key: metrics(rows) for key, rows in groups.items()}}
        if {"v5", "direct"} <= groups.keys():
            result[name]["v5_minus_direct"] = paired(groups["v5"], groups["direct"])
    return result
