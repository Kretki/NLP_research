import json
import resource
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .classic import Style, bounded, classifier, fixed_windows, windows
from .data import PROC, PYTH, Q2, QW, SEED, read, sha
from .metrics import evaluate, thresholds

CLASSICAL = "confounds char word char24 char_svm full lexical boost plain window_mean window_max window_median window_head window_pair fixed matched hybrid fixed_hybrid pair rankmix".split()
NEURAL = "mean middle last prob prob_style judge partial".split()
NAMES = CLASSICAL + NEURAL


def get(split):
    path = {
        "train": "pairs",
        "val": "pairs",
        "test": "pairs",
        "controlled": "controlled",
        "borderline": "borderline",
    }.get(split, "web")
    return [r for r in read(PROC / (path + ".jsonl")) if r["split"] == split]


def ordinary(rows):
    return [r for r in rows if r["generation_type"] != "paraphrase"]


def filter_rows(rows, **filters):
    return [r for r in rows if all(r.get(k) == v for k, v in filters.items())]


def labels(rows):
    return np.array([r["label"] for r in rows])


def text(rows):
    return [r["text"] for r in rows]


def transform(name, rows):
    xs = bounded(text(rows))
    if name in CLASSICAL:
        return xs
    from .neural import cached

    if name == "prob_style":
        return np.hstack((cached(rows, "prob"), Style("lexical").transform(xs)))
    return cached(rows, name)


def fit(name, train, val):
    if name == "judge":
        return None
    if name == "partial":
        from .neural import tune

        return tune(train, val)
    if name in ("pair", "rankmix"):
        from scipy.sparse import vstack

        m = classifier("hybrid")
        xx = m[0].fit_transform(bounded(text(train)))
        idx = {r["id"]: i for i, r in enumerate(train)}
        pos = [i for i, r in enumerate(train) if r["label"]]
        orig = [idx[train[i]["source_document_id"]] for i in pos]
        delta = xx[pos] - xx[orig]
        design = [delta, -delta]
        target = [np.ones(len(pos)), np.zeros(len(pos))]
        if name == "rankmix":
            design.append(xx)
            target.append(labels(train))
        m[-1].fit(vstack(design), np.concatenate(target))
        return m
    if name in ("fixed", "matched", "fixed_hybrid"):
        from collections import Counter

        counts = Counter(r["source_document_id"] for r in train if r["label"])
        pieces = [
            (s, r, 1 / len(fixed_windows(r["text"]))) for r in train for s in fixed_windows(r["text"])
        ]
        weights = [w / (counts[r["source_document_id"]] if r["label"] else 1) for _, r, w in pieces]
        return classifier({"fixed": "lexical", "matched": "plain", "fixed_hybrid": "hybrid"}[name]).fit(
            [x for x, _, _ in pieces],
            [r["label"] for _, r, _ in pieces],
            logisticregression__sample_weight=weights,
        )
    if name.startswith("window"):
        pairs = [(s, r["label"]) for r in train for s in windows(r["text"], 380)]
        return classifier("lexical").fit([x for x, y in pairs], [y for x, y in pairs])
    if name in CLASSICAL:
        model = classifier(name)
    else:
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(C=0.025 if name in ["middle", "last", "mean"] else 0.12, max_iter=500),
        )
    return model.fit(transform(name, train), labels(train))


def score(name, m, rows):
    if name == "judge":
        from .neural import cached

        return cached(rows, "score").astype(float)
    if name == "partial":
        from .neural import tuned_score

        return tuned_score(m, rows).astype(float)
    if name in ("fixed", "matched", "fixed_hybrid"):
        parts = [fixed_windows(s) for s in text(rows)]
        pred = m.decision_function([s for p in parts for s in p])
        return np.array([a.mean() for a in np.split(pred, np.cumsum(list(map(len, parts)))[:-1])])
    if name.startswith("window"):
        fn = {"window_max": np.max, "window_median": np.median}.get(name, np.mean)
        parts = [windows(s, 380, {"window_head": 1, "window_pair": 2}.get(name, 3)) for s in text(rows)]
        scores = m.decision_function([s for p in parts for s in p])
        return np.array([fn(x) for x in np.split(scores, np.cumsum(list(map(len, parts)))[:-1])])
    return np.asarray(m.decision_function(transform(name, rows)), float)


def validate(name, train, val, web, keep=True):
    start = time.monotonic()
    m = fit(name, train, val)
    fitted = time.monotonic()
    v = score(name, m, val)
    w = score(name, m, web)
    dt = time.monotonic() - fitted
    th = thresholds(labels(val), v)
    res = {
        "val": evaluate(val, v, *th),
        "web_dev": evaluate(web, w, *th),
        "fit_s": fitted - start,
        "score_s": dt,
        "peak_process_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "thresholds": th,
        "seed": SEED,
        "n_train": 0 if name == "judge" else len(train),
    }
    for lang in ("en", "ru"):
        mask = np.array([r["lang"] == lang for r in val])
        res[lang] = evaluate(filter_rows(val, lang=lang), v[mask], *th)
    if keep:
        if name not in ["judge", "partial"]:
            joblib.dump(m, "models/" + name + ".joblib", compress=3)
        np.savez("experiments/" + name + ".npz", val=v, web_dev=w)
    # Strictly refit on each excluded generator or family. Groups already disjoint by construction.
    if name != "partial":
        for field, names in [("generator", [QW, Q2, PYTH]), ("generator_family", ["Qwen", "Pythia"])]:
            for g in names:
                sub = [r for r in train if r[field] != g]
                held = [r for r in val if r[field] in (g, "human")]
                if len(held) == sum(r["label"] == 0 for r in held):
                    continue
                ood = fit(name, sub, held)
                res[field + "_" + g] = evaluate(held, score(name, ood, held), *th)
        if name in ["lexical", "char", "prob", "mean", "judge", "window_mean"]:
            for source in ("c4", "belebele"):
                sub = [r for r in train if r["source"] != source]
                held = filter_rows(val, source=source)
                ood = fit(name, sub, held)
                res["held_" + source] = evaluate(held, score(name, ood, held), *th)
    return res


def validate_all(names=NAMES, pilot=False):
    if pilot:
        rows = list(read(PROC / "partial.jsonl"))
        train = filter_rows(rows, split="train")
        val = filter_rows(rows, split="val")
    else:
        train = get("train")
        val = ordinary(get("val"))
    assert not {x["source_document_id"] for x in train} & {x["source_document_id"] for x in val}
    web = get("web_dev")
    for name in names:
        res = validate(name, train, val, web, not pilot)
        res.update(
            model=name,
            data_sha=sha(json.dumps([r["text_hash"] for r in train + val + web])),
            split="source document grouped",
            protocol="train -> val and web_dev",
        )
        print(
            name,
            *[
                round(res[k]["ap"], 3) if k in res else "-"
                for k in ("val", "web_dev", "ru", "generator_family_Qwen", "generator_family_Pythia")
            ],
            "dev FPR",
            round(res["web_dev"]["fpr"], 3),
            "fit",
            round(res["fit_s"], 3),
            flush=True,
        )
        Path("experiments/" + ("pilot-" if pilot else "") + name + ".json").write_text(
            json.dumps(res, indent=2, allow_nan=False)
        )


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--models", nargs="+", default=NAMES, choices=NAMES)
    a = p.parse_args()
    validate_all(a.models, a.pilot)
