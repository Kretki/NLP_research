"""Text-only CPU estimators. Bound the text before any regex or vectorization."""

import math
import re
from collections import Counter

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC


def windows(s, width=1100, count=3):
    if len(s) <= width:
        return [s]
    if count == 1:
        return [s[:width]]
    k = min(count, math.ceil(len(s) / width))
    if len(s) <= k * width:
        return [s[i * len(s) // k : (i + 1) * len(s) // k] for i in range(k)]
    return [
        s[i * (len(s) - width) // (k - 1) : i * (len(s) - width) // (k - 1) + width] for i in range(k)
    ]


FUN = "a the of and to in for is it that this with on as by or but at from was have be are he she you i we their its и в на с а что не как по для из это он она я но от о к его или при у за".split()


def dist(x):
    if not x:
        return [0.0] * 5
    return [np.mean(x), np.std(x), *np.percentile(x, [10, 50, 90])]


def entropy(xs):
    n = len(xs) or 1
    return -sum(v / n * math.log(v / n) for v in Counter(xs).values())


def features(s, mode):
    n = len(s) or 1
    fmt = [
        math.log(n),
        len(re.findall("[А-Яа-яЁё]", s)) / n,
        len(re.findall("[a-zA-Z]", s)) / n,
        len(s.splitlines()) / n,
        len(re.findall(r"(?m)^\s*(?:[-*#]|\d+\.)", s)) / n,
        len(re.findall(r"[*#`|_]", s)) / n,
        sum(map(str.isspace, s)) / n,
    ]
    if mode == "confounds":
        return fmt
    toks = re.findall(r"[^\W\d_]+(?:['’][^\W\d_]+)?", s)
    w = [x.lower() for x in toks]
    word_lengths = [len(x) for x in w]
    cnt = Counter(w)
    m = len(w) or 1
    sentences = [re.findall(r"\w+", x.lower()) for x in re.split("[.!?。！？]+", s) if x.strip()]
    starts = [x[0] for x in sentences if x]
    content = [
        *dist(word_lengths),
        *dist([len(x) for x in sentences]),
        entropy(w),
        entropy(s.lower()),
        len(cnt) / m,
        sum(v == 1 for v in cnt.values()) / m,
        max(cnt.values(), default=0) / m,
        len(set(starts)) / max(1, len(starts)),
        sum(c.isdigit() for c in s) / n,
        sum(c.isupper() for c in s) / n,
        sum(x.istitle() for x in toks) / m,
        sum(x > 8 for x in word_lengths) / m,
        sum(x <= 3 for x in word_lengths) / m,
        sum(cnt[x] for x in FUN) / m,
    ]
    for j in (2, 3, 4):
        seq = list(zip(*(w[i:] for i in range(j))))
        content.append(1 - len(set(seq)) / len(seq) if seq else 0)
    if mode != "lexical":
        content.extend(s.count(ch) / n for ch in '.,!?;:—–-"()‘’/…%')
    if mode == "full":
        content += fmt
    return content + [cnt[x] / m for x in FUN]


class Style(TransformerMixin, BaseEstimator):
    def __init__(self, mode="full"):
        self.mode = mode

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return np.array([features(x, self.mode) for x in X])


def classifier(name):
    if name == "hybrid":
        parts = FeatureUnion(
            [
                ("lex", make_pipeline(Style("lexical"), StandardScaler())),
                ("char", classifier("char24")[0]),
                ("word", classifier("word")[0]),
            ],
            transformer_weights={"lex": 0.12, "char": 1.5, "word": 1.5},
        )
        return make_pipeline(parts, LogisticRegression(C=2, max_iter=500))
    if name.startswith(("char", "word")):
        char = name.startswith("char")
        vec = TfidfVectorizer(
            analyzer="char" if char else "word",
            ngram_range=(2, 4) if name == "char24" else (3, 5) if char else (1, 2),
            min_df=2,
            max_features=40000,
            sublinear_tf=True,
        )
        return make_pipeline(
            vec, LinearSVC(C=1) if name == "char_svm" else LogisticRegression(C=4, max_iter=600)
        )
    if name == "boost":
        return make_pipeline(
            Style(),
            HistGradientBoostingClassifier(
                max_iter=70,
                max_leaf_nodes=7,
                l2_regularization=2,
                random_state=1731,
                early_stopping=False,
            ),
        )
    return make_pipeline(Style(name), StandardScaler(), LogisticRegression(C=0.08, max_iter=600))


def bounded(texts, width=1100, count=3):
    return [" ".join(windows(x, width, count)) for x in texts]


def fixed_windows(s, width=240):
    """Use up to three full fragments. No short residual near the document end."""
    k = max(1, min(3, len(s) // width))
    if k == 1:
        return [s[:width]]
    starts = [i * (len(s) - width) // (k - 1) for i in range(k)]
    return [s[i : i + width] for i in starts]
