import json
import math
import re
from pathlib import Path

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from detector.data import lang
from detector.experiment import fit, get, labels, ordinary, score
from detector.metrics import evaluate, thresholds


def probes():
    training_rows = get("train")
    validation_rows = ordinary(get("val"))
    output_rows = {}
    for source_name in ("c4", "belebele"):
        training_subset = [
            document_record
            for document_record in training_rows
            if document_record["source"] != source_name
        ]
        validation_subset = [
            document_record
            for document_record in validation_rows
            if document_record["source"] == source_name
        ]
        classifier = fit("hybrid", training_subset, validation_subset)
        model_scores = score("hybrid", classifier, validation_subset)
        output_rows["held_" + source_name] = evaluate(
            validation_subset, model_scores, *thresholds(labels(validation_subset), model_scores)
        )
    for run_mode in ("length", "lang", "format", "all"):

        def inputs(input_rows):
            data_array = []
            for document_record in input_rows:
                document_text = document_record["text"]
                feature_matrix = dict(
                    length=[math.log(len(document_text))],
                    lang=[int(lang(document_text) == "ru")],
                    format=[
                        document_text.count("\n"),
                        len(re.findall(r"[*#`_]", document_text)),
                        len(re.findall(r"(?m)^\s*(?:[-*]|\d+\.)", document_text)),
                    ],
                )
                data_array.append(
                    sum(feature_matrix.values(), []) if run_mode == "all" else feature_matrix[run_mode]
                )
            return data_array

        learning_rate = make_pipeline(StandardScaler(), LogisticRegression()).fit(
            inputs(training_rows), labels(training_rows)
        )
        model_scores = learning_rate.decision_function(inputs(validation_rows))
        output_rows[run_mode] = evaluate(
            validation_rows, model_scores, *thresholds(labels(validation_rows), model_scores)
        )
    Path("results/ablations.json").write_text(json.dumps(output_rows, indent=2))
    print({field_name: field_value["ap"] for field_name, field_value in output_rows.items()})


if __name__ == "__main__":
    probes()
