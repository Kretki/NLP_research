import csv
import json
import math
import re
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from sklearn.metrics import average_precision_score

from detector.data import norm, processed_dir, random_seed, raw_data_dir, read, sha, shingles, write
from detector.experiment import filter_rows, fit, get, labels, ordinary, score
from detector.metrics import evaluate, metrics
from detector.runtime import Detector


def bootstrap(document_rows, predicted_scores):
    true_labels = labels(document_rows)
    document_groups = list(
        dict.fromkeys(document_record["source_document_id"] for document_record in document_rows)
    )
    row_indices = [
        np.flatnonzero(
            [document_record["source_document_id"] == group_id for document_record in document_rows]
        )
        for group_id in document_groups
    ]
    random_generator = np.random.default_rng(random_seed)
    data_values = []
    for unused_item in range(1500):
        sample_indices = np.concatenate(
            [
                row_indices[row_index]
                for row_index in random_generator.integers(len(row_indices), size=len(row_indices))
            ]
        )
        if len(set(true_labels[sample_indices])) == 2:
            data_values.append(
                average_precision_score(true_labels[sample_indices], predicted_scores[sample_indices])
            )
    return np.quantile(data_values, [0.025, 0.975]).tolist()


def main():
    detector_model = Detector()
    detector_threshold = detector_model.threshold
    low_threshold = json.loads(Path("models/selected.json").read_text())["low_threshold"]
    document_pairs = ordinary(get("test"))
    web_rows = get("web_test")
    report_data = {}
    for model_name, document_rows in [("pairs", document_pairs), ("web", web_rows)]:
        input_sequence = [input_record["text"] for input_record in document_rows]
        base_model = detector_model.predict(input_sequence)
        report_data[model_name + "_ap_ci"] = bootstrap(document_rows, base_model)
        transforms = {
            "original": lambda document_text: document_text,
            "short100": lambda document_text: document_text[:100],
            "short350": lambda document_text: document_text[:350],
            "punct": lambda document_text: re.sub(r"[^\w\s]", " ", document_text),
            "flatten": norm,
            "no_lists": lambda document_text: re.sub(r"(?m)^\s*(?:[-*]|\d+\.)\s+", "", document_text),
            "no_md": lambda document_text: re.sub(r"[*#_`]", "", document_text),
            "no_intro_outro": lambda document_text: (
                " ".join(re.split(r"(?<=[.!?])\s+", document_text)[1:-1]) or document_text
            ),
            "reformat": lambda document_text: "\n\n".join(document_text.split(". ")),
            "reverse_sections": lambda document_text: " ".join(
                re.split(r"(?<=[.!?])\s+", document_text)[::-1]
            ),
            "repeat_12k": lambda document_text: (
                (document_text + " ") * (12000 // len(document_text) + 1)
            ),
        }
        report_data[model_name] = {}
        for transformation_name, transform_text in transforms.items():
            document_texts = [
                transform_text(normalized_sources) for normalized_sources in input_sequence
            ]
            prediction_scores = detector_model.predict(document_texts)
            report_data[model_name][transformation_name] = dict(
                evaluate(document_rows, prediction_scores, detector_threshold, low_threshold),
                changed_text=sum(
                    transformed_text != original_text
                    for transformed_text, original_text in zip(input_sequence, document_texts)
                ),
                flips=int(
                    sum((prediction_scores >= detector_threshold) != (base_model >= detector_threshold))
                ),
                mean_delta=float((prediction_scores - base_model).mean()),
            )
        if model_name == "web":
            prediction_scores = detector_model.predict(
                [
                    input_record.get("with_disclosure", input_record["text"])
                    for input_record in document_rows
                ]
            )
            report_data[model_name]["add_disclosure"] = dict(
                evaluate(document_rows, prediction_scores, detector_threshold, low_threshold),
                flips=int(
                    sum((prediction_scores >= detector_threshold) != (base_model >= detector_threshold))
                ),
            )
        else:
            report_data["by_similarity"] = {}
            for lower_bound, upper_bound in [(0, 0.25), (0.25, 0.5), (0.5, 1)]:
                subset_rows = [
                    input_record
                    for input_record in document_rows
                    if input_record["label"] and lower_bound <= input_record["similarity"] < upper_bound
                ]
                if subset_rows:
                    report_data["by_similarity"][str(lower_bound)] = evaluate(
                        subset_rows,
                        detector_model.predict([input_record["text"] for input_record in subset_rows]),
                        detector_threshold,
                        low_threshold,
                    )
    borderline = [
        input_record
        for input_record in read(processed_dir / "borderline.jsonl")
        if input_record["split"] == "test"
    ]
    report_data["borderline"] = {
        "n": len(borderline),
        "flags": int(
            sum(
                detector_model.predict([input_record["text"] for input_record in borderline])
                >= detector_threshold
            )
        ),
    }
    text_match = []
    for human_record in filter_rows(document_pairs, label=0):
        machine_rows = [
            input_record
            for input_record in document_pairs
            if input_record["label"] and input_record["source_document_id"] == human_record["id"]
        ]
        if not machine_rows:
            continue
        selected_option = min(
            machine_rows,
            key=lambda document_record: abs(len(document_record["text"]) - len(human_record["text"])),
        )
        if abs(len(selected_option["text"]) / len(human_record["text"]) - 1) < 0.1:
            text_match.extend([human_record, selected_option])
    report_data["matched_length"] = evaluate(
        text_match,
        detector_model.predict([input_record["text"] for input_record in text_match]),
        detector_threshold,
        low_threshold,
    )
    training_rows = get("train")
    validation_rows = ordinary(get("val"))
    document_groups = sorted(
        set(input_record["source_document_id"] for input_record in training_rows),
        key=lambda input_values: sha(str(random_seed) + input_values),
    )
    report_data["learning"] = []
    for fraction in (0.15, 0.3, 0.5, 0.75, 1.0):
        selected_groups = set(document_groups[: math.ceil(fraction * len(document_groups))])
        subset_rows = [
            input_record
            for input_record in training_rows
            if input_record["source_document_id"] in selected_groups
        ]
        prediction_model = fit("hybrid", subset_rows, validation_rows)
        report_data["learning"].append(
            [
                len(selected_groups),
                float(
                    average_precision_score(
                        labels(validation_rows), score("hybrid", prediction_model, validation_rows)
                    )
                ),
            ]
        )
    report_data["external"] = {}
    known_shingles = set().union(*(shingles(input_record["text"]) for input_record in training_rows))
    for data_source, lookup_key in [("sciq", "question"), ("humaneval", "prompt")]:
        document_texts = (
            pq.read_table(raw_data_dir / (data_source + ".parquet")).column(lookup_key).to_pylist()
        )
        normalized_sources = [
            input_values
            for input_values in dict.fromkeys(document_texts)
            if not shingles(input_values)
            or len(shingles(input_values) & known_shingles) < 0.5 * len(shingles(input_values))
        ]
        report_data["external"][data_source] = metrics(
            [0] * len(normalized_sources),
            detector_model.predict(normalized_sources),
            detector_threshold,
            low_threshold,
        )
    lookup_table = {
        input_record["id"]: input_record
        for input_record in get("test") + web_rows + get("controlled") + get("silver")
    }
    examples = []
    for input_record in csv.DictReader(open("results/test_predictions.csv")):
        decision_threshold = json.loads(
            Path("experiments/" + input_record["model"] + ".json").read_text()
        )["thresholds"][0]
        if (
            input_record["pred"] == input_record["label"]
            and abs(float(input_record["score"]) - decision_threshold) > 0.1
        ):
            continue
        matched_record = lookup_table[input_record["id"]]
        examples.append(
            dict(
                input_record,
                domain=matched_record["domain"],
                lang=matched_record["lang"],
                generator=matched_record["generator"],
                type=matched_record["generation_type"],
                length=len(matched_record["text"]),
                prefix=matched_record["text"][:74] if input_record["model"] == "hybrid" else "",
            )
        )
    write("results/errors.jsonl", examples)
    Path("results/diagnostics.json").write_text(json.dumps(report_data, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
