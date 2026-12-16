import argparse
import json
import pickle

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

maximum_characters = 10000


def train(public_path, model_path):
    document_table = pd.read_parquet(public_path)
    training_indices, validation_indices = train_test_split(
        np.arange(len(document_table)), test_size=0.2, random_state=0, stratify=document_table.label
    )
    classification_pipeline = make_pipeline(
        TfidfVectorizer(
            analyzer="char_wb", ngram_range=(2, 4), max_features=300000, sublinear_tf=True, min_df=3
        ),
        LogisticRegression(C=4, max_iter=2000, class_weight="balanced"),
    )
    classification_pipeline.fit(
        document_table.text.str[:maximum_characters].iloc[training_indices],
        document_table.label.iloc[training_indices],
    )
    decision_scores = classification_pipeline.decision_function(
        document_table.text.str[:maximum_characters].iloc[validation_indices]
    )
    true_labels = document_table.label.iloc[validation_indices].values
    score_thresholds = np.unique(np.quantile(decision_scores, np.linspace(0.01, 0.99, 197)))
    threshold_value = float(
        score_thresholds[
            int(
                np.argmax(
                    [
                        f1_score(true_labels, decision_scores >= candidate_cutoff)
                        for candidate_cutoff in score_thresholds
                    ]
                )
            )
        ]
    )
    classification_pipeline.fit(document_table.text.str[:maximum_characters], document_table.label)
    pickle.dump({"pipe": classification_pipeline, "threshold": threshold_value}, open(model_path, "wb"))
    print(json.dumps({"threshold": threshold_value}))


def predict(model_path, input_path, output_path):
    saved_pipeline = pickle.load(open(model_path, "rb"))
    document_table = pd.read_json(input_path, lines=True, dtype={"id": str})
    decision_scores = saved_pipeline["pipe"].decision_function(
        document_table.text.str[:maximum_characters]
    )
    pd.DataFrame(
        {
            "id": document_table.id,
            "score": decision_scores,
            "pred": (decision_scores >= saved_pipeline["threshold"]).astype(int),
        }
    ).to_csv(output_path, index=False)


def main():
    average_precision_value = argparse.ArgumentParser()
    subparsers = average_precision_value.add_subparsers(dest="cmd", required=True)
    training_parser = subparsers.add_parser("train")
    training_parser.add_argument("--public", required=True)
    training_parser.add_argument("--model", required=True)
    prediction_parser = subparsers.add_parser("predict")
    prediction_parser.add_argument("--model", required=True)
    prediction_parser.add_argument("--input", required=True)
    prediction_parser.add_argument("--output", required=True)
    arguments = average_precision_value.parse_args()
    if arguments.cmd == "train":
        train(arguments.public, arguments.model)
    else:
        predict(arguments.model, arguments.input, arguments.output)


if __name__ == "__main__":
    main()
