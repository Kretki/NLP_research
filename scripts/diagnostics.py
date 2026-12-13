"""Descriptive analysis after selection. Never changes the deployed detector."""

import csv
import json
import math
import re
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from sklearn.metrics import average_precision_score

from detector.data import PROC, RAW, SEED, norm, read, sha, shingles, write
from detector.experiment import filter_rows, fit, get, labels, ordinary, score
from detector.metrics import evaluate, metrics
from detector.runtime import Detector


def bootstrap(rows, pred):
    y = labels(rows)
    groups = list(dict.fromkeys(r["source_document_id"] for r in rows))
    idx = [np.flatnonzero([r["source_document_id"] == g for r in rows]) for g in groups]
    rng = np.random.default_rng(SEED)
    values = []
    for _ in range(1500):
        a = np.concatenate([idx[i] for i in rng.integers(len(idx), size=len(idx))])
        if len(set(y[a])) == 2:
            values.append(average_precision_score(y[a], pred[a]))
    return np.quantile(values, [0.025, 0.975]).tolist()


def main():
    det = Detector()
    t = det.threshold
    low = json.loads(Path("models/selected.json").read_text())["low_threshold"]
    pairs = ordinary(get("test"))
    web = get("web_test")
    report = {}
    for name, rows in [("pairs", pairs), ("web", web)]:
        xs = [r["text"] for r in rows]
        base = det.predict(xs)
        report[name + "_ap_ci"] = bootstrap(rows, base)
        transforms = {
            "original": lambda s: s,
            "short100": lambda s: s[:100],
            "short350": lambda s: s[:350],
            "punct": lambda s: re.sub(r"[^\w\s]", " ", s),
            "flatten": norm,
            "no_lists": lambda s: re.sub(r"(?m)^\s*(?:[-*]|\d+\.)\s+", "", s),
            "no_md": lambda s: re.sub(r"[*#_`]", "", s),
            "no_intro_outro": lambda s: " ".join(re.split(r"(?<=[.!?])\s+", s)[1:-1]) or s,
            "reformat": lambda s: "\n\n".join(s.split(". ")),
            "reverse_sections": lambda s: " ".join(re.split(r"(?<=[.!?])\s+", s)[::-1]),
            "repeat_12k": lambda s: (s + " ") * (12000 // len(s) + 1),
        }
        report[name] = {}
        for label, fn in transforms.items():
            texts = [fn(s) for s in xs]
            z = det.predict(texts)
            report[name][label] = dict(
                evaluate(rows, z, t, low),
                changed_text=sum(x != y for x, y in zip(xs, texts)),
                flips=int(sum((z >= t) != (base >= t))),
                mean_delta=float((z - base).mean()),
            )
        if name == "web":
            z = det.predict([r.get("with_disclosure", r["text"]) for r in rows])
            report[name]["add_disclosure"] = dict(
                evaluate(rows, z, t, low), flips=int(sum((z >= t) != (base >= t)))
            )
        else:
            report["by_similarity"] = {}
            for lo, hi in [(0, 0.25), (0.25, 0.5), (0.5, 1)]:
                sub = [r for r in rows if r["label"] and lo <= r["similarity"] < hi]
                if sub:
                    report["by_similarity"][str(lo)] = evaluate(
                        sub, det.predict([r["text"] for r in sub]), t, low
                    )
    borderline = [r for r in read(PROC / "borderline.jsonl") if r["split"] == "test"]
    report["borderline"] = {
        "n": len(borderline),
        "flags": int(sum(det.predict([r["text"] for r in borderline]) >= t)),
    }
    # Same text pairs, same source, close lengths. Exclude overlapping groups if no acceptable pair.
    match = []
    for h in filter_rows(pairs, label=0):
        pos = [r for r in pairs if r["label"] and r["source_document_id"] == h["id"]]
        if not pos:
            continue
        choice = min(pos, key=lambda r: abs(len(r["text"]) - len(h["text"])))
        if abs(len(choice["text"]) / len(h["text"]) - 1) < 0.1:
            match.extend([h, choice])
    report["matched_length"] = evaluate(match, det.predict([r["text"] for r in match]), t, low)
    # Training curve on nested subsets of complete source groups. Fixed hyperparameters.
    train = get("train")
    val = ordinary(get("val"))
    groups = sorted(set(r["source_document_id"] for r in train), key=lambda x: sha(str(SEED) + x))
    report["learning"] = []
    for frac in (0.15, 0.3, 0.5, 0.75, 1.0):
        use = set(groups[: math.ceil(frac * len(groups))])
        sub = [r for r in train if r["source_document_id"] in use]
        model = fit("hybrid", sub, val)
        report["learning"].append(
            [len(use), float(average_precision_score(labels(val), score("hybrid", model, val)))]
        )
    report["external"] = {}
    seen = set().union(*(shingles(r["text"]) for r in train))
    for src, key in [("sciq", "question"), ("humaneval", "prompt")]:
        texts = pq.read_table(RAW / (src + ".parquet")).column(key).to_pylist()
        s = [
            x
            for x in dict.fromkeys(texts)
            if not shingles(x) or len(shingles(x) & seen) < 0.5 * len(shingles(x))
        ]
        report["external"][src] = metrics([0] * len(s), det.predict(s), t, low)
    lookup = {r["id"]: r for r in get("test") + web + get("controlled") + get("silver")}
    examples = []
    for r in csv.DictReader(open("results/test_predictions.csv")):
        th = json.loads(Path("experiments/" + r["model"] + ".json").read_text())["thresholds"][0]
        if r["pred"] == r["label"] and abs(float(r["score"]) - th) > 0.1:
            continue
        q = lookup[r["id"]]
        examples.append(
            dict(
                r,
                domain=q["domain"],
                lang=q["lang"],
                generator=q["generator"],
                type=q["generation_type"],
                length=len(q["text"]),
                prefix=q["text"][:74] if r["model"] == "hybrid" else "",
            )
        )
    write("results/errors.jsonl", examples)
    Path("results/diagnostics.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
