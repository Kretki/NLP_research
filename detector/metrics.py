"""Empirical ROC operating points include complete ties."""

import numpy as np
from scipy.special import expit
from scipy.stats import beta
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve


def ci(k, n):
    if not n:
        return None
    return [
        0.0 if k == 0 else float(beta.ppf(0.025, k, n - k + 1)),
        1.0 if k == n else float(beta.ppf(0.975, k + 1, n - k)),
    ]


def thresholds(y, s):
    weights = np.where(y == 1, 0.24 / sum(y == 1), 0.76 / sum(y == 0))
    p, r, t = precision_recall_curve(y, s, sample_weight=weights)
    f = 2 * p * r / (p + r + 1e-20)
    # First excluded negative, then step beyond all ties. No positive labels needed.
    neg = np.sort(s[np.asarray(y) == 0])[::-1]
    return float(t[np.argmax(f[:-1])]), float(np.nextafter(neg[int(0.01 * len(neg))], np.inf))


def metrics(y, s, th, low):
    y = np.asarray(y, dtype=int)
    s = np.asarray(s, float)
    assert np.isfinite(s).all() and len(y) == len(s)
    n = int(sum(y == 0))
    m = len(y) - n
    tp = int(sum((s >= th) & (y == 1)))
    fp = int(sum((s >= th) & (y == 0)))
    tn = n - fp
    fn = m - tp
    out = dict(
        n=len(y),
        n_neg=n,
        n_pos=m,
        threshold=th,
        low_threshold=low,
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
        fpr=fp / n if n else None,
        fpr_ci=ci(fp, n),
        recall=tp / m if m else None,
        recall_ci=ci(tp, m),
        fnr=fn / m if m else None,
        precision=tp / max(tp + fp, 1),
        f1=2 * tp / max(2 * tp + fp + fn, 1),
        fixed_fpr=float(sum((s >= low) & (y == 0)) / n) if n else None,
        fixed_tpr=float(sum((s >= low) & (y == 1)) / m) if m else None,
        brier=float(np.mean((expit(s) - y) ** 2)) if len(y) else None,
    )
    if n * m:
        f, t, _ = roc_curve(y, s, drop_intermediate=False)
        out.update(
            ap=float(average_precision_score(y, s)),
            auc=float(roc_auc_score(y, s)),
            tpr1=float(t[f <= 0.01].max()),
            tpr01=float(t[f <= 0.001].max()) if n >= 1000 else None,
            balanced_accuracy=(tp / m + tn / n) / 2,
        )
    return out


def evaluate(rows, s, th, low):
    return metrics([r["label"] for r in rows], s, th, low)
