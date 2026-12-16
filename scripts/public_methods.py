import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import evaluate
from detector.data import domain
from detector.experiment import classical_models, score

output_dir = Path("results/public")
cache_dir = Path("data/cache/public")


def inputs():
    return pd.read_parquet("public.parquet")


def emit(document_frame, model_name, data_values, threshold):
    document_ids = document_frame.id
    score_values = np.asarray(data_values, dtype=float)
    assert (
        np.isfinite(score_values).all()
        and len(score_values) == len(document_frame) == document_ids.nunique()
    )
    prediction_frame = pd.DataFrame(
        dict(id=document_ids, score=score_values, pred=(score_values >= threshold).astype(int))
    )
    prediction_frame.to_csv(output_dir / (model_name + ".csv"), index=False)
    evaluation_metrics = evaluate.evaluate(document_frame, prediction_frame, bootstrap_count=0)
    (output_dir / (model_name + ".json")).write_text(json.dumps(evaluation_metrics, indent=2))
    print(
        model_name,
        round(evaluation_metrics["pr_auc"], 5),
        round(evaluation_metrics["f1"], 5),
        flush=True,
    )


def cut(model_name):
    return json.loads(Path(f"experiments/{model_name}.json").read_text())["val"]["threshold"]


def classical(document_frame):
    document_rows = document_frame[["text"]].to_dict("records")
    for model_name in classical_models:
        prediction_model = joblib.load(f"models/{model_name}.joblib")
        emit(
            document_frame,
            model_name,
            score(model_name, prediction_model, document_rows),
            cut(model_name),
        )


def grouped(document_frame):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score
    from sklearn.model_selection import StratifiedGroupKFold, train_test_split
    from sklearn.pipeline import make_pipeline

    from baseline_tfidf import maximum_characters

    document_groups = document_frame.url.map(domain)
    document_texts = document_frame.text.str[:maximum_characters]
    true_labels = document_frame.label.values
    prediction_scores = np.full(len(true_labels), np.nan)
    thresholds_list = prediction_scores.copy()
    fold_log = []
    for row_index, (outer_training_indices, test_indices) in enumerate(
        StratifiedGroupKFold(3, shuffle=True, random_state=2721).split(
            document_frame, true_labels, document_groups
        )
    ):
        assert not set(document_groups.iloc[outer_training_indices]) & set(
            document_groups.iloc[test_indices]
        )
        inner_training_indices, validation_indices = train_test_split(
            outer_training_indices,
            test_size=0.2,
            random_state=0,
            stratify=true_labels[outer_training_indices],
        )
        pipeline = make_pipeline(
            TfidfVectorizer(
                analyzer="char_wb", ngram_range=(2, 4), max_features=300000, sublinear_tf=True, min_df=3
            ),
            LogisticRegression(C=4, max_iter=2000, class_weight="balanced"),
        )
        pipeline.fit(document_texts.iloc[inner_training_indices], true_labels[inner_training_indices])
        decision_scores = pipeline.decision_function(document_texts.iloc[validation_indices])
        sample_values = np.unique(np.quantile(decision_scores, np.linspace(0.01, 0.99, 197)))
        decision_threshold = float(
            sample_values[
                np.argmax(
                    [
                        f1_score(true_labels[validation_indices], decision_scores >= field_value)
                        for field_value in sample_values
                    ]
                )
            ]
        )
        pipeline.fit(document_texts.iloc[outer_training_indices], true_labels[outer_training_indices])
        prediction_scores[test_indices] = pipeline.decision_function(document_texts.iloc[test_indices])
        thresholds_list[test_indices] = decision_threshold
        fold_log.append(
            dict(
                fold=row_index,
                n=len(test_indices),
                threshold=decision_threshold,
                domains=document_groups.iloc[test_indices].nunique(),
            )
        )
        print(fold_log[-1], flush=True)
    (output_dir / "folds.json").write_text(json.dumps(fold_log, indent=2))
    emit(document_frame, "tfidf_oof", prediction_scores, thresholds_list)


def main():
    argument_parser = argparse.ArgumentParser()
    argument_parser.add_argument("method", choices=["classical", "grouped"])
    arguments = argument_parser.parse_args()
    output_dir.mkdir(parents=True, exist_ok=True)
    {"classical": classical, "grouped": grouped}[arguments.method](inputs())


if __name__ == "__main__":
    main()
