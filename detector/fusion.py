"""Объединение признаков и расчёт оценок деревьев."""

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.preprocessing import normalize

from detector.study import language


def counts(document_texts, ngram_type):
    character_model = ngram_type == "char"
    hashing_vectorizer = HashingVectorizer(
        analyzer="char_wb" if character_model else "word",
        ngram_range=(2, 4) if character_model else (1, 2),
        n_features=2**18,
        alternate_sign=False,
        norm=None,
        dtype=np.float32,
    )
    count_matrix = hashing_vectorizer.transform(document_texts)
    count_matrix.data = 1 + np.log(count_matrix.data)
    return count_matrix


def lex_score(count_matrix, model_state):
    return (
        normalize(count_matrix.multiply(model_state["idf"]).tocsr(), copy=False) @ model_state["coef"]
        + model_state["bias"]
    )


def meta_score(feature_matrix, model_state):
    if "coef" in model_state:
        return feature_matrix @ model_state["coef"] + model_state["bias"]
    ensemble_scores = np.full(len(feature_matrix), float(model_state["bias"]))
    for tree_index in range(len(model_state["root"])):
        node_indices = np.full(len(feature_matrix), model_state["root"][tree_index], dtype=int)
        while True:
            active_mask = np.where(model_state["left"][node_indices] >= 0)[0]
            if not len(active_mask):
                break
            active_nodes = node_indices[active_mask]
            test_rows = (
                feature_matrix[active_mask, model_state["feature"][active_nodes]]
                <= model_state["threshold"][active_nodes]
            )
            node_indices[active_mask] = np.where(
                test_rows, model_state["left"][active_nodes], model_state["right"][active_nodes]
            )
        ensemble_scores += model_state["value"][node_indices]
    return ensemble_scores


feature_blocks = {
    "word_lengths": range(5),
    "sentence_lengths": range(5, 10),
    "entropy": [10, 11],
    "lexical": [12, 13, 14, 15, 18, 19, 20],
    "digits_case": [16, 17],
    "frequency": [21, *range(49, 103)],
    "repeat": [22, 23, 24],
    "punctuation": range(25, 42),
    "endings": [25, 27, 28],
    "length": [42],
    "alphabet": [43, 44],
    "format": [45, 48],
    "markdown": [46, 47],
}


def columns(feature_group):
    if feature_group == "robust":
        excluded_blocks = ["length", "format", "markdown", "alphabet", "digits_case", "punctuation"]
    elif feature_group == "style":
        excluded_blocks = []
    else:
        excluded_blocks = [feature_group.removeprefix("no-")]
    return sorted(
        set(range(103))
        - set(
            feature_index
            for excluded_group in excluded_blocks
            for feature_index in feature_blocks[excluded_group]
        )
    )


def combine(model_inputs, branch_spec):
    token_chunks = []
    for branch_name in branch_spec:
        if branch_name in ["robust", "style"] or branch_name.startswith("no-"):
            feature_block = model_inputs["style"][:, columns(branch_name)]
        elif branch_name.endswith("_mil"):
            feature_block = model_inputs[branch_name[:-4]]
        else:
            feature_block = model_inputs[branch_name][:, :1]
        token_chunks.append(feature_block)
    return np.hstack(token_chunks).astype(float)


def cat_score(feature_matrix, model_state):
    """Симметричные деревья CatBoost с числовыми признаками."""
    feature_matrix = np.asarray(feature_matrix, np.float32)
    if not np.isfinite(feature_matrix).all():
        raise ValueError("В признаках обнаружены NaN или бесконечные значения.")
    ensemble_scores = np.zeros(len(feature_matrix))
    for tree_index, text_length in enumerate(model_state["depth"]):
        leaf_indices = np.zeros(len(feature_matrix), dtype=np.int32)
        for level_index in range(text_length):
            leaf_indices |= (
                feature_matrix[:, model_state["col"][tree_index, level_index]]
                > model_state["border"][tree_index, level_index]
            ).astype(np.int32) << level_index
        ensemble_scores += model_state["leaves"][tree_index, leaf_indices]
    return ensemble_scores * float(model_state["scale"]) + float(model_state["bias"])


def adjusted(raw_scores, document_texts, language_offsets):
    return np.asarray(raw_scores) - np.array(
        [language_offsets.get(language(input_text), 0.0) for input_text in document_texts]
    )
