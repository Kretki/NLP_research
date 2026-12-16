"""Текстовые признаки и линейные модели."""

import math
import re
from collections import Counter
from dataclasses import dataclass

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC


def windows(document_text, window_width=1100, window_limit=3):
    if len(document_text) <= window_width:
        return [document_text]
    if window_limit == 1:
        return [document_text[:window_width]]
    window_count = min(window_limit, math.ceil(len(document_text) / window_width))
    if len(document_text) <= window_count * window_width:
        return [
            document_text[
                window_index * len(document_text) // window_count : (window_index + 1)
                * len(document_text)
                // window_count
            ]
            for window_index in range(window_count)
        ]
    return [
        document_text[
            window_index * (len(document_text) - window_width) // (window_count - 1) : window_index
            * (len(document_text) - window_width)
            // (window_count - 1)
            + window_width
        ]
        for window_index in range(window_count)
    ]


function_words = "a the of and to in for is it that this with on as by or but at from was have be are he she you i we their its и в на с а что не как по для из это он она я но от о к его или при у за".split()


def dist(observations):
    if not observations:
        return [0.0] * 5
    return [np.mean(observations), np.std(observations), *np.percentile(observations, [10, 50, 90])]


def entropy(observations):
    observation_count = len(observations) or 1
    return -sum(
        frequency / observation_count * math.log(frequency / observation_count)
        for frequency in Counter(observations).values()
    )


def features(document_text, feature_mode):
    character_count = len(document_text) or 1
    format_features = [
        math.log(character_count),
        len(re.findall("[А-Яа-яЁё]", document_text)) / character_count,
        len(re.findall("[a-zA-Z]", document_text)) / character_count,
        len(document_text.splitlines()) / character_count,
        len(re.findall(r"(?m)^\s*(?:[-*#]|\d+\.)", document_text)) / character_count,
        len(re.findall(r"[*#`|_]", document_text)) / character_count,
        sum(map(str.isspace, document_text)) / character_count,
    ]
    if feature_mode == "confounds":
        return format_features
    word_tokens = re.findall(r"[^\W\d_]+(?:['’][^\W\d_]+)?", document_text)
    word_list = [word_token.lower() for word_token in word_tokens]
    word_lengths = [len(word_token) for word_token in word_list]
    word_counts = Counter(word_list)
    word_count = len(word_list) or 1
    sentences = [
        re.findall(r"\w+", sentence_text.lower())
        for sentence_text in re.split("[.!?。！？]+", document_text)
        if sentence_text.strip()
    ]
    sentence_starts = [sentence_text[0] for sentence_text in sentences if sentence_text]
    page_content = [
        *dist(word_lengths),
        *dist([len(sentence_text) for sentence_text in sentences]),
        entropy(word_list),
        entropy(document_text.lower()),
        len(word_counts) / word_count,
        sum(frequency == 1 for frequency in word_counts.values()) / word_count,
        max(word_counts.values(), default=0) / word_count,
        len(set(sentence_starts)) / max(1, len(sentence_starts)),
        sum(character.isdigit() for character in document_text) / character_count,
        sum(character.isupper() for character in document_text) / character_count,
        sum(word_token.istitle() for word_token in word_tokens) / word_count,
        sum(word_length > 8 for word_length in word_lengths) / word_count,
        sum(word_length <= 3 for word_length in word_lengths) / word_count,
        sum(word_counts[function_word] for function_word in function_words) / word_count,
    ]
    for ngram_size in (2, 3, 4):
        word_ngrams = list(zip(*(word_list[word_offset:] for word_offset in range(ngram_size))))
        page_content.append(1 - len(set(word_ngrams)) / len(word_ngrams) if word_ngrams else 0)
    if feature_mode != "lexical":
        page_content.extend(
            document_text.count(punctuation_mark) / character_count
            for punctuation_mark in '.,!?;:—–-"()‘’/…%'
        )
    if feature_mode == "full":
        page_content += format_features
    return page_content + [word_counts[function_word] / word_count for function_word in function_words]


@dataclass(eq=False)
class Style(TransformerMixin, BaseEstimator):
    feature_mode: str = "full"

    def __setstate__(style_transformer, saved_state):
        if "mode" in saved_state:
            saved_state["feature_mode"] = saved_state.pop("mode")
        super().__setstate__(saved_state)

    def fit(style_transformer, feature_inputs, true_labels=None):
        return style_transformer

    def transform(style_transformer, feature_inputs):
        return np.array(
            [features(input_text, style_transformer.feature_mode) for input_text in feature_inputs]
        )


def classifier(model_name):
    if model_name == "hybrid":
        text_parts = FeatureUnion(
            [
                ("lex", make_pipeline(Style("lexical"), StandardScaler())),
                ("char", classifier("char24")[0]),
                ("word", classifier("word")[0]),
            ],
            transformer_weights={"lex": 0.12, "char": 1.5, "word": 1.5},
        )
        return make_pipeline(text_parts, LogisticRegression(C=2, max_iter=500))
    if model_name.startswith(("char", "word")):
        character_model = model_name.startswith("char")
        embedding_vector = TfidfVectorizer(
            analyzer="char" if character_model else "word",
            ngram_range=(2, 4) if model_name == "char24" else (3, 5) if character_model else (1, 2),
            min_df=2,
            max_features=40000,
            sublinear_tf=True,
        )
        return make_pipeline(
            embedding_vector,
            LinearSVC(C=1) if model_name == "char_svm" else LogisticRegression(C=4, max_iter=600),
        )
    if model_name == "boost":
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
    return make_pipeline(Style(model_name), StandardScaler(), LogisticRegression(C=0.08, max_iter=600))


def bounded(document_texts, window_width=1100, window_limit=3):
    return [" ".join(windows(input_text, window_width, window_limit)) for input_text in document_texts]


def fixed_windows(document_text, window_width=240):
    """До трёх полных фрагментов."""
    window_count = max(1, min(3, len(document_text) // window_width))
    if window_count == 1:
        return [document_text[:window_width]]
    start_positions = [
        row_index * (len(document_text) - window_width) // (window_count - 1)
        for row_index in range(window_count)
    ]
    return [document_text[start_index : start_index + window_width] for start_index in start_positions]
