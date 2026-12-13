"""Diagnostic refits using only the original train and validation groups."""

import json
import math
import re
from pathlib import Path

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from detector.data import lang
from detector.experiment import fit, get, labels, ordinary, score
from detector.metrics import evaluate, thresholds


def probes():
    train = get("train")
    val = ordinary(get("val"))
    out = {}
    for source in ("c4", "belebele"):
        a = [r for r in train if r["source"] != source]
        b = [r for r in val if r["source"] == source]
        m = fit("hybrid", a, b)
        z = score("hybrid", m, b)
        out["held_" + source] = evaluate(b, z, *thresholds(labels(b), z))
    for mode in ("length", "lang", "format", "all"):

        def inputs(rows):
            arr = []
            for r in rows:
                s = r["text"]
                feats = dict(
                    length=[math.log(len(s))],
                    lang=[int(lang(s) == "ru")],
                    format=[
                        s.count("\n"),
                        len(re.findall(r"[*#`_]", s)),
                        len(re.findall(r"(?m)^\s*(?:[-*]|\d+\.)", s)),
                    ],
                )
                arr.append(sum(feats.values(), []) if mode == "all" else feats[mode])
            return arr

        lr = make_pipeline(StandardScaler(), LogisticRegression()).fit(inputs(train), labels(train))
        z = lr.decision_function(inputs(val))
        out[mode] = evaluate(val, z, *thresholds(labels(val), z))
    Path("results/ablations.json").write_text(json.dumps(out, indent=2))
    print({k: v["ap"] for k, v in out.items()})


if __name__ == "__main__":
    probes()
