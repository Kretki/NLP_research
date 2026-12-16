"""TF-IDF и линейный SVM для каждого разбиения."""

import sys
import time

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.preprocessing import normalize
from sklearn.svm import LinearSVC

from detector.fusion import counts, lex_score
from detector.study import view
from scripts.study_data import dataset_dir, digest, random_seed, read, results_dir, uid

cache_dir = dataset_dir / "lex"
cache_dir.mkdir(exist_ok=True)


def matrix(dataset_name, vectorizer_type, run_mode="canonical"):
    dataset_path = dataset_dir / (dataset_name + ".jsonl")
    lookup_key = uid(
        str(
            [
                digest(dependency_path)
                for dependency_path in (dataset_path, "detector/fusion.py", "detector/study.py")
            ]
        )
        + run_mode
    )
    cache_path = cache_dir / f"{dataset_name}-{vectorizer_type}-{lookup_key}.npz"
    if cache_path.exists():
        return sparse.load_npz(cache_path)
    feature_matrix = counts(
        [view(document_record["text"], run_mode) for document_record in read(dataset_path)],
        vectorizer_type,
    )
    sparse.save_npz(cache_path, feature_matrix, compressed=False)
    return feature_matrix


def fit(feature_matrix, true_labels):
    inverse_document_frequency = (
        1
        + np.log(
            (len(true_labels) + 1)
            / (1 + np.bincount(feature_matrix.indices, minlength=feature_matrix.shape[1]))
        )
    ).astype(np.float32)
    classifier = LinearSVC(C=2, dual=True, random_state=random_seed, tol=0.001, max_iter=500)
    classifier.fit(
        normalize(feature_matrix.multiply(inverse_document_frequency).tocsr(), copy=False), true_labels
    )
    return dict(idf=inverse_document_frequency, coef=classifier.coef_[0], bias=classifier.intercept_[0])


def cross(feature_matrix, true_labels, fold_indices):
    prediction_scores = np.empty(len(true_labels))
    for fold_index in sorted(set(fold_indices[fold_indices >= 0])):
        training_mask = (fold_indices >= 0) & (fold_indices != fold_index)
        prediction_scores[fold_indices == fold_index] = lex_score(
            feature_matrix[fold_indices == fold_index],
            fit(feature_matrix[training_mask], true_labels[training_mask]),
        )
    full_dataset = fit(feature_matrix[fold_indices >= 0], true_labels[fold_indices >= 0])
    if (fold_indices < 0).any():
        prediction_scores[fold_indices < 0] = lex_score(feature_matrix[fold_indices < 0], full_dataset)
    return prediction_scores, full_dataset


def run(data_kind, dataset_splits):
    started_at = time.monotonic()
    feature_matrix = matrix("public", data_kind)
    true_labels = np.array(
        [document_record["label"] for document_record in read(dataset_dir / "public.jsonl")]
    )
    fold_assignments = pd.read_csv(results_dir / "folds.csv")
    for column_name in ["fit", "all"] + [
        fold_column for fold_column in fold_assignments if fold_column.startswith("inner")
    ]:
        fold_indices = fold_assignments[column_name].values
        file_path = cache_dir / f"{data_kind}-{column_name}.npz"
        lookup_key = uid(
            str(
                [
                    digest(source_path)
                    for source_path in [
                        "detector/fusion.py",
                        "detector/study.py",
                        "scripts/study_lex.py",
                        dataset_dir / "public.jsonl",
                        results_dir / "folds.csv",
                    ]
                ]
            )
            + column_name
            + data_kind
        )
        if file_path.exists() and np.load(file_path)["key"].item() == lookup_key:
            continue
        model_scores, model_state = cross(feature_matrix, true_labels, fold_indices)
        np.savez_compressed(file_path, key=lookup_key, score=model_scores, **model_state)
        print(data_kind, column_name, round(time.monotonic() - started_at, 2), flush=True)
    for input_data in dataset_splits:
        second_matrix = matrix(input_data, data_kind)
        for column_name in ["fit", "all"]:
            model_scores = lex_score(
                second_matrix, np.load(cache_dir / f"{data_kind}-{column_name}.npz")
            )
            np.save(cache_dir / f"{input_data}-{data_kind}-{column_name}.npy", model_scores)
        print(data_kind, input_data, round(time.monotonic() - started_at, 2), flush=True)


if __name__ == "__main__":
    for data_kind in ["char", "word"]:
        run(data_kind, sys.argv[1:])
