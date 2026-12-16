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
from .data import (
    processed_dir,
    pythia_model,
    qwen_instruct_model,
    qwen_small_model,
    random_seed,
    read,
    sha,
)
from .metrics import evaluate, thresholds

classical_models = "confounds char word char24 char_svm full lexical boost plain window_mean window_max window_median window_head window_pair fixed matched hybrid fixed_hybrid pair rankmix".split()
neural_models = "mean middle last prob prob_style judge partial".split()
model_names = classical_models + neural_models


def get(dataset_split):
    file_path = {
        "train": "pairs",
        "val": "pairs",
        "test": "pairs",
        "controlled": "controlled",
        "borderline": "borderline",
    }.get(dataset_split, "web")
    return [
        document_record
        for document_record in read(processed_dir / (file_path + ".jsonl"))
        if document_record["split"] == dataset_split
    ]


def ordinary(document_rows):
    return [
        document_record
        for document_record in document_rows
        if document_record["generation_type"] != "paraphrase"
    ]


def filter_rows(document_rows, **filter_values):
    return [
        document_record
        for document_record in document_rows
        if all(
            document_record.get(filter_field) == filter_value
            for filter_field, filter_value in filter_values.items()
        )
    ]


def labels(document_rows):
    return np.array([document_record["label"] for document_record in document_rows])


def text(document_rows):
    return [document_record["text"] for document_record in document_rows]


def transform(model_name, document_rows):
    input_sequence = bounded(text(document_rows))
    if model_name in classical_models:
        return input_sequence
    from .neural import cached

    if model_name == "prob_style":
        return np.hstack((cached(document_rows, "prob"), Style("lexical").transform(input_sequence)))
    return cached(document_rows, model_name)


def fit(model_name, training_rows, validation_rows):
    if model_name == "judge":
        return None
    if model_name == "partial":
        from .neural import tune

        return tune(training_rows, validation_rows)
    if model_name in ("pair", "rankmix"):
        from scipy.sparse import vstack

        fitted_model = classifier("hybrid")
        training_features = fitted_model[0].fit_transform(bounded(text(training_rows)))
        row_by_id = {
            document_record["id"]: row_index for row_index, document_record in enumerate(training_rows)
        }
        positive_indices = [
            row_index
            for row_index, document_record in enumerate(training_rows)
            if document_record["label"]
        ]
        original_indices = [
            row_by_id[training_rows[row_index]["source_document_id"]] for row_index in positive_indices
        ]
        feature_differences = training_features[positive_indices] - training_features[original_indices]
        design_matrix = [feature_differences, -feature_differences]
        target_value = [np.ones(len(positive_indices)), np.zeros(len(positive_indices))]
        if model_name == "rankmix":
            design_matrix.append(training_features)
            target_value.append(labels(training_rows))
        fitted_model[-1].fit(vstack(design_matrix), np.concatenate(target_value))
        return fitted_model
    if model_name in ("fixed", "matched", "fixed_hybrid"):
        from collections import Counter

        frequency_counts = Counter(
            document_record["source_document_id"]
            for document_record in training_rows
            if document_record["label"]
        )
        text_pieces = [
            (window_text, document_record, 1 / len(fixed_windows(document_record["text"])))
            for document_record in training_rows
            for window_text in fixed_windows(document_record["text"])
        ]
        model_weights = [
            window_weight
            / (
                frequency_counts[document_record["source_document_id"]]
                if document_record["label"]
                else 1
            )
            for unused_item, document_record, window_weight in text_pieces
        ]
        return classifier(
            {"fixed": "lexical", "matched": "plain", "fixed_hybrid": "hybrid"}[model_name]
        ).fit(
            [window_text for window_text, unused_item, unused_item in text_pieces],
            [document_record["label"] for unused_item, document_record, unused_item in text_pieces],
            logisticregression__sample_weight=model_weights,
        )
    if model_name.startswith("window"):
        document_pairs = [
            (window_text, document_record["label"])
            for document_record in training_rows
            for window_text in windows(document_record["text"], 380)
        ]
        return classifier("lexical").fit(
            [window_text for window_text, window_label in document_pairs],
            [window_label for window_text, window_label in document_pairs],
        )
    if model_name in classical_models:
        prediction_model = classifier(model_name)
    else:
        prediction_model = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=0.025 if model_name in ["middle", "last", "mean"] else 0.12, max_iter=500
            ),
        )
    return prediction_model.fit(transform(model_name, training_rows), labels(training_rows))


def score(model_name, fitted_model, document_rows):
    if model_name == "judge":
        from .neural import cached

        return cached(document_rows, "score").astype(float)
    if model_name == "partial":
        from .neural import tuned_score

        return tuned_score(fitted_model, document_rows).astype(float)
    if model_name in ("fixed", "matched", "fixed_hybrid"):
        text_parts = [fixed_windows(document_text) for document_text in text(document_rows)]
        window_margins = fitted_model.decision_function(
            [window_text for document_windows in text_parts for window_text in document_windows]
        )
        return np.array(
            [
                window_scores.mean()
                for window_scores in np.split(
                    window_margins, np.cumsum(list(map(len, text_parts)))[:-1]
                )
            ]
        )
    if model_name.startswith("window"):
        window_reducer = {"window_max": np.max, "window_median": np.median}.get(model_name, np.mean)
        text_parts = [
            windows(document_text, 380, {"window_head": 1, "window_pair": 2}.get(model_name, 3))
            for document_text in text(document_rows)
        ]
        prediction_scores = fitted_model.decision_function(
            [window_text for document_windows in text_parts for window_text in document_windows]
        )
        return np.array(
            [
                window_reducer(window_scores)
                for window_scores in np.split(
                    prediction_scores, np.cumsum(list(map(len, text_parts)))[:-1]
                )
            ]
        )
    return np.asarray(fitted_model.decision_function(transform(model_name, document_rows)), float)


def validate(model_name, training_rows, validation_rows, web_rows, run_holdouts=True):
    start_time = time.monotonic()
    fitted_model = fit(model_name, training_rows, validation_rows)
    fitted_at = time.monotonic()
    validation_scores = score(model_name, fitted_model, validation_rows)
    web_scores = score(model_name, fitted_model, web_rows)
    elapsed_seconds = time.monotonic() - fitted_at
    decision_thresholds = thresholds(labels(validation_rows), validation_scores)
    evaluation_results = {
        "val": evaluate(validation_rows, validation_scores, *decision_thresholds),
        "web_dev": evaluate(web_rows, web_scores, *decision_thresholds),
        "fit_s": fitted_at - start_time,
        "score_s": elapsed_seconds,
        "peak_process_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "thresholds": decision_thresholds,
        "seed": random_seed,
        "n_train": 0 if model_name == "judge" else len(training_rows),
    }
    for language_code in ("en", "ru"):
        selection_mask = np.array(
            [document_record["lang"] == language_code for document_record in validation_rows]
        )
        evaluation_results[language_code] = evaluate(
            filter_rows(validation_rows, lang=language_code),
            validation_scores[selection_mask],
            *decision_thresholds,
        )
    if run_holdouts:
        if model_name not in ["judge", "partial"]:
            joblib.dump(fitted_model, "models/" + model_name + ".joblib", compress=3)
        np.savez("experiments/" + model_name + ".npz", val=validation_scores, web_dev=web_scores)
    if model_name != "partial":
        for field_name, field_names in [
            ("generator", [qwen_small_model, qwen_instruct_model, pythia_model]),
            ("generator_family", ["Qwen", "Pythia"]),
        ]:
            for holdout_name in field_names:
                training_subset = [
                    document_record
                    for document_record in training_rows
                    if document_record[field_name] != holdout_name
                ]
                held_out_rows = [
                    document_record
                    for document_record in validation_rows
                    if document_record[field_name] in (holdout_name, "human")
                ]
                if len(held_out_rows) == sum(
                    document_record["label"] == 0 for document_record in held_out_rows
                ):
                    continue
                unseen_rows = fit(model_name, training_subset, held_out_rows)
                evaluation_results[field_name + "_" + holdout_name] = evaluate(
                    held_out_rows, score(model_name, unseen_rows, held_out_rows), *decision_thresholds
                )
        if model_name in ["lexical", "char", "prob", "mean", "judge", "window_mean"]:
            for source_name in ("c4", "belebele"):
                training_subset = [
                    document_record
                    for document_record in training_rows
                    if document_record["source"] != source_name
                ]
                held_out_rows = filter_rows(validation_rows, source=source_name)
                unseen_rows = fit(model_name, training_subset, held_out_rows)
                evaluation_results["held_" + source_name] = evaluate(
                    held_out_rows, score(model_name, unseen_rows, held_out_rows), *decision_thresholds
                )
    return evaluation_results


def validate_all(candidate_names=model_names, pilot_run=False):
    if pilot_run:
        document_rows = list(read(processed_dir / "partial.jsonl"))
        training_rows = filter_rows(document_rows, split="train")
        validation_rows = filter_rows(document_rows, split="val")
    else:
        training_rows = get("train")
        validation_rows = ordinary(get("val"))
    assert not {sample_record["source_document_id"] for sample_record in training_rows} & {
        input_values["source_document_id"] for input_values in validation_rows
    }
    web_rows = get("web_dev")
    for model_name in candidate_names:
        evaluation_results = validate(
            model_name, training_rows, validation_rows, web_rows, not pilot_run
        )
        evaluation_results.update(
            model=model_name,
            data_sha=sha(
                json.dumps(
                    [
                        document_record["text_hash"]
                        for document_record in training_rows + validation_rows + web_rows
                    ]
                )
            ),
            split="source document grouped",
            protocol="train -> val and web_dev",
        )
        print(
            model_name,
            *[
                round(evaluation_results[metric_group]["ap"], 3)
                if metric_group in evaluation_results
                else "-"
                for metric_group in (
                    "val",
                    "web_dev",
                    "ru",
                    "generator_family_Qwen",
                    "generator_family_Pythia",
                )
            ],
            "dev FPR",
            round(evaluation_results["web_dev"]["fpr"], 3),
            "fit",
            round(evaluation_results["fit_s"], 3),
            flush=True,
        )
        Path("experiments/" + ("pilot-" if pilot_run else "") + model_name + ".json").write_text(
            json.dumps(evaluation_results, indent=2, allow_nan=False)
        )


if __name__ == "__main__":
    import argparse

    argument_parser = argparse.ArgumentParser()
    argument_parser.add_argument("--pilot", action="store_true")
    argument_parser.add_argument("--models", nargs="+", default=model_names, choices=model_names)
    arguments = argument_parser.parse_args()
    validate_all(arguments.models, arguments.pilot)
