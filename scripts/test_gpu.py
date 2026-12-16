import csv
import html
import json
from pathlib import Path

import numpy as np

from detector.data import norm, processed_dir, read
from detector.experiment import get, ordinary
from detector.metrics import evaluate
from detector.runtime import Detector
from detector.torch_model import TorchDetector, digest, results_dir
from detector.web import extract

output_dir = Path("results/gpu")


def views():
    test_rows = get("test")
    existing_rows = ordinary(test_rows)
    fresh_rows = list(read(processed_dir / "fresh_web.jsonl"))
    beemo_rows = list(read(processed_dir / "beemo.jsonl"))
    field_names = {
        "previous_test": existing_rows,
        "previous_web": get("web_test"),
        "previous_paraphrase": [
            article_record
            for article_record in test_rows
            if article_record["generation_type"] == "paraphrase"
        ],
        "previous_controlled": get("controlled"),
        "fresh_web": fresh_rows,
        "fresh_phi": [
            article_record
            for article_record in read(processed_dir / "gpu_pairs.jsonl")
            if article_record["split"] == "fresh"
        ],
        "fresh_ru": list(read(processed_dir / "ru_pairs.jsonl")),
        "beemo_raw": [
            article_record
            for article_record in beemo_rows
            if article_record["generation_type"] != "expert"
        ],
        "beemo_edited": [
            article_record
            for article_record in beemo_rows
            if article_record["generation_type"] != "raw"
        ],
    }
    field_names["fresh_web_1000"] = [
        dict(article_record, id=article_record["id"] + "-1k", text=article_record["text"][:1000])
        for article_record in fresh_rows
    ]
    for lookup_key in ["fresh_phi", "fresh_ru"]:
        for article_record in field_names[lookup_key]:
            extracted_text = norm(
                extract("<article><p>" + html.escape(article_record["text"]) + "</p></article>")
            )
            assert extracted_text == article_record["text"]
    return field_names


def score_batched(prediction_model, document_rows):
    return np.concatenate(
        [
            prediction_model.predict(
                [input_values["text"] for input_values in document_rows[batch_start : batch_start + 32]]
            )
            for batch_start in range(0, len(document_rows), 32)
        ]
    )


def run():
    model_config = json.loads((results_dir / "selected.json").read_text())
    for dataset_path, expected_digest in model_config["datasets"].items():
        assert digest(dataset_path) == expected_digest
    test_cases = views()
    records_by_id = {}
    for document_rows in test_cases.values():
        for document_record in document_rows:
            assert (
                records_by_id.setdefault(document_record["id"], document_record)["text"]
                == document_record["text"]
            )
    unique_records = list(records_by_id.values())
    checkpoint = json.loads(Path("models/selected.json").read_text())
    for prediction_model, low_threshold in [
        (TorchDetector(), model_config["low_threshold"]),
        (Detector(), checkpoint["low_threshold"]),
    ]:
        prediction_scores = dict(
            zip(records_by_id, score_batched(prediction_model, unique_records), strict=True)
        )
        output_data = {}
        output_rows = []
        for dataset_split, document_rows in test_cases.items():
            sample_values = np.array(
                [prediction_scores[document_record["id"]] for document_record in document_rows]
            )
            output_data[dataset_split] = evaluate(
                document_rows, sample_values, prediction_model.threshold, low_threshold
            )
            print(
                prediction_model.model_name,
                dataset_split,
                len(document_rows),
                output_data[dataset_split].get("ap"),
                output_data[dataset_split]["fp"],
                output_data[dataset_split]["tp"],
                flush=True,
            )
            for scored_record, prediction_score in zip(document_rows, sample_values, strict=True):
                output_rows.append(
                    dict(
                        id=scored_record["id"],
                        split=dataset_split,
                        lang=scored_record["lang"],
                        label=scored_record["label"],
                        score=prediction_score,
                        pred=int(prediction_score >= prediction_model.threshold),
                        generator=scored_record["generator"],
                        length=len(scored_record["text"]),
                        domain=scored_record["domain"],
                        group=scored_record.get("source_document_id", scored_record["id"]),
                    )
                )
            for field_name in (
                ["pair_model", "domain"] if dataset_split.startswith("beemo") else ["lang", "generator"]
            ):
                for current_value in sorted(
                    {document_record[field_name] for document_record in document_rows}
                ):
                    if current_value == "human":
                        continue
                    data_subset = [
                        document_record
                        for document_record in document_rows
                        if document_record[field_name] == current_value
                        or (field_name == "generator" and not document_record["label"])
                    ]
                    output_data[f"{dataset_split}/{field_name}/{current_value}"] = evaluate(
                        data_subset,
                        [prediction_scores[document_record["id"]] for document_record in data_subset],
                        prediction_model.threshold,
                        low_threshold,
                    )
            for lower_bound, upper_bound in [(0, 200), (200, 1000), (1000, 3500), (3500, 10000000)]:
                data_subset = [
                    document_record
                    for document_record in document_rows
                    if lower_bound <= len(document_record["text"]) < upper_bound
                ]
                if data_subset:
                    output_data[f"{dataset_split}/chars/{lower_bound}"] = evaluate(
                        data_subset,
                        [prediction_scores[document_record["id"]] for document_record in data_subset],
                        prediction_model.threshold,
                        low_threshold,
                    )
        with (output_dir / f"{prediction_model.model_name}.csv").open("w") as output_stream:
            csv_writer = csv.DictWriter(output_stream, fieldnames=output_rows[0])
            csv_writer.writeheader()
            csv_writer.writerows(output_rows)
        (output_dir / f"{prediction_model.model_name}.json").write_text(
            json.dumps(output_data, indent=2)
        )
        if hasattr(prediction_model, "profile"):
            (output_dir / "test_profile.json").write_text(
                json.dumps(prediction_model.profile(), indent=2)
            )


if __name__ == "__main__":
    run()
