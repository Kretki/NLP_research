"""Проверка на новых шаблонах заданий."""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from detector.study import style, view
from scripts.study_data import dataset_dir, random_seed, read, results_dir
from scripts.study_features import load
from scripts.study_metrics import metrics, threshold
from scripts.study_stack import frame


def main():
    document_pairs = pd.DataFrame(
        document_record
        for document_record in read(dataset_dir / "own.jsonl")
        if document_record["part"] == "fit"
    )
    assert set(document_pairs.prompt_id) == {0, 1, 2, 3}
    assert document_pairs.groupby("group").prompt_id.nunique().max() == 1
    assert (document_pairs.groupby("group").label.nunique() == 2).all()
    archive_rows = frame("archive")
    calibration_mask = archive_rows.part.eq("dev")
    assert not set(document_pairs.group) & set(archive_rows[calibration_mask].group)
    calibration = load("archive", "style")[calibration_mask]
    style_matrix = style([view(input_text) for input_text in document_pairs.text])
    true_labels = document_pairs.label.values
    result_rows = []
    for process_id in sorted(set(document_pairs.prompt_id)):
        test_mask = document_pairs.prompt_id.eq(process_id).values
        prediction_model = make_pipeline(
            StandardScaler(), LogisticRegression(C=0.1, random_state=random_seed)
        )
        prediction_model.fit(style_matrix[~test_mask], true_labels[~test_mask])
        negative_count = prediction_model.decision_function(calibration)
        score_cutoff = threshold(np.zeros(len(negative_count)), negative_count, "strict")
        model_scores = prediction_model.decision_function(style_matrix)
        for language_code in ["all", "en", "ru"]:
            row_indices = (
                test_mask
                if language_code == "all"
                else test_mask & document_pairs.lang.eq(language_code).values
            )
            result_rows.append(
                dict(
                    prompt_id=process_id,
                    lang=language_code,
                    train=int(sum(~test_mask)),
                    cal=len(negative_count),
                    cut=score_cutoff,
                    **metrics(true_labels[row_indices], model_scores[row_indices], score_cutoff),
                )
            )
    output_data = pd.DataFrame(result_rows)
    output_data.to_csv(results_dir / "prompts.csv", index=False)
    document_pairs[["id", "group", "lang", "prompt_id", "label"]].to_csv(
        results_dir / "prompt_folds.csv", index=False
    )
    print(output_data.query("lang=='all'")[["prompt_id", "n", "ap", "tpr1", "tp", "fp"]])


if __name__ == "__main__":
    main()
