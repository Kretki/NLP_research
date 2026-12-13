"""Evaluate the frozen research candidates with the supplied evaluate.py."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import evaluate
from detector.data import domain
from detector.experiment import CLASSICAL, score

DEST = Path("results/public")
CACHE = Path("data/cache/public")


def inputs():
    return pd.read_parquet("public.parquet")


def emit(frame, name, values, threshold):
    ids = frame.id
    y = np.asarray(values, dtype=float)
    assert np.isfinite(y).all() and len(y) == len(frame) == ids.nunique()
    p = pd.DataFrame(dict(id=ids, score=y, pred=(y >= threshold).astype(int)))
    p.to_csv(DEST / (name + ".csv"), index=False)
    m = evaluate.evaluate(frame, p, n_boot=0)
    (DEST / (name + ".json")).write_text(json.dumps(m, indent=2))
    print(name, round(m["pr_auc"], 5), round(m["f1"], 5), flush=True)


def cut(name):
    return json.loads(Path(f"experiments/{name}.json").read_text())["val"]["threshold"]


def classical(frame):
    rows = frame[["text"]].to_dict("records")
    for name in CLASSICAL:
        model = joblib.load(f"models/{name}.joblib")
        emit(frame, name, score(name, model, rows), cut(name))


def grouped(frame):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score
    from sklearn.model_selection import StratifiedGroupKFold, train_test_split
    from sklearn.pipeline import make_pipeline

    from baseline_tfidf import MAX_CHARS

    groups = frame.url.map(domain)
    texts = frame.text.str[:MAX_CHARS]
    y = frame.label.values
    scores = np.full(len(y), np.nan)
    cuts = scores.copy()
    log = []
    for i, (tr, te) in enumerate(
        StratifiedGroupKFold(3, shuffle=True, random_state=2721).split(frame, y, groups)
    ):
        assert not set(groups.iloc[tr]) & set(groups.iloc[te])
        a, b = train_test_split(tr, test_size=0.2, random_state=0, stratify=y[tr])
        pipe = make_pipeline(
            TfidfVectorizer(
                analyzer="char_wb", ngram_range=(2, 4), max_features=300000, sublinear_tf=True, min_df=3
            ),
            LogisticRegression(C=4, max_iter=2000, class_weight="balanced"),
        )
        pipe.fit(texts.iloc[a], y[a])
        s = pipe.decision_function(texts.iloc[b])
        vals = np.unique(np.quantile(s, np.linspace(0.01, 0.99, 197)))
        th = float(vals[np.argmax([f1_score(y[b], s >= v) for v in vals])])
        pipe.fit(texts.iloc[tr], y[tr])
        scores[te] = pipe.decision_function(texts.iloc[te])
        cuts[te] = th
        log.append(dict(fold=i, n=len(te), threshold=th, domains=groups.iloc[te].nunique()))
        print(log[-1], flush=True)
    (DEST / "folds.json").write_text(json.dumps(log, indent=2))
    emit(frame, "tfidf_oof", scores, cuts)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("method", choices=["classical", "grouped"])
    a = parser.parse_args()
    DEST.mkdir(parents=True, exist_ok=True)
    {"classical": classical, "grouped": grouped}[a.method](inputs())


if __name__ == "__main__":
    main()
