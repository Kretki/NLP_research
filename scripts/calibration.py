"""Fit text-conditioned score offsets on a partition held out from training and selection."""

import numpy as np

from detector.inference import adjust, script_group
from detector.metrics import metrics
from scripts.corpus import CFG


def cutoff(y, s, cap):
    # Evaluate full ties, using the midpoint between distinct scores for robustness.
    y = np.asarray(y, dtype=int)
    s = np.asarray(s, float)
    if not np.isfinite(s).all() or set(y) != {0, 1}:
        raise ValueError("Need finite scores and both classes")
    order = np.argsort(-s)
    ends = np.r_[np.where(np.diff(s[order]) != 0)[0], len(s) - 1]
    tp = y[order].cumsum()[ends]
    fp = ends + 1 - tp
    tpr = tp / sum(y)
    fpr = fp / (len(y) - sum(y))
    f = 2 * 0.24 * tpr / (0.24 * (1 + tpr) + 0.76 * fpr)
    ok = np.where((fpr <= cap) & (tp > 0))[0]
    if not len(ok):
        return float(np.nextafter(s.max(), np.inf))
    k = ends[ok[np.argmax(f[ok])]]
    return float((s[order[k]] + s[order[k + 1]]) / 2)


def calibrate(rows, raw):
    assert all(r["split"] in ("cal", "cal_human") for r in rows)
    texts = [r["text"] for r in rows]
    group = np.array([script_group(s) for s in texts])
    y = np.array([r["label"] for r in rows])
    specs = {}
    for g in ("ru", "default"):
        sel = group == g
        z = raw[sel]
        a = y[sel]
        specs[g] = dict(
            cut=cutoff(a, z, CFG["max_calibration_fpr"]),
            scale=max(0.20, float(np.std(z[a == 0]))),
            neg=int(sum(a == 0)),
            pos=int(sum(a)),
        )
    s = adjust(texts, raw, specs)
    # Strict secondary rule for <=1% in each calibration group.
    low = max(
        1.0,
        *[
            float(np.nextafter(z[int(0.01 * len(z))], np.inf))
            for z in (np.sort(s[(group == g) & (y == 0)])[::-1] for g in specs)
        ],
    )
    return specs, low, {g: metrics(y[group == g], s[group == g], 1.0, low) for g in specs}
