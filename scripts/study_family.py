"""Оценка на исключённых семействах моделей."""

import numpy as np
import pandas as pd

from detector.study import view
from detector.torch_model import infer
from scripts.study_data import dataset_dir, digest, domain, manifest_dir, read, results_dir, uid
from scripts.study_metrics import metrics, threshold
from scripts.study_train import corpora, load_model, train


def held(document_record):
    generator_name = str(document_record.get("generator", "")).lower()
    return "gemini" in generator_name or "deepseek" in generator_name


def main():
    output_path = manifest_dir / "exclusions"
    output_path.mkdir(exist_ok=True)
    # Исключается вся группа связанного генератора.
    blocked_ids = {
        document_record["group"]
        for document_record in read(dataset_dir / "external.jsonl")
        if held(document_record)
    }
    document_pairs, validation_rows, unused_item = corpora()
    for source_name in document_pairs:
        document_pairs[source_name] = [
            (original_record, machine_records)
            for original_record, machine_records in document_pairs[source_name]
            if original_record["group"] not in blocked_ids and not any(map(held, machine_records))
        ]
    validation_rows = [
        sample_record
        for sample_record in validation_rows
        if sample_record["source"] == "web" and not held(sample_record)
    ]
    assert not any(held(document_record) for document_record in validation_rows)
    used_ids = {
        original_record["group"]
        for source_name in document_pairs
        for original_record, machine_records in document_pairs[source_name]
    }
    assert not used_ids & blocked_ids
    model_name = "E5strong"
    train(model_name, (document_pairs, validation_rows, []), destination=output_path)
    encoder_model = load_model(model_name, destination=output_path)

    def predict(document_rows):
        return infer(
            encoder_model,
            encoder_model.tokenize([view(sample_record["text"]) for sample_record in document_rows]),
            batch_size=64,
        )

    archive_rows = [
        sample_record
        for sample_record in read(dataset_dir / "archive.jsonl")
        if sample_record["part"] == "cal"
    ]
    raw_scores = predict(archive_rows)
    score_cutoff = threshold(np.zeros(len(raw_scores)), raw_scores, "strict")
    development_sets = {
        uid("host:" + domain(sample_record["source_url"]))
        for sample_record in read("data/processed/dataset.jsonl")
    }
    family_tests = {
        "DeepSeek": [
            sample_record
            for sample_record in read(dataset_dir / "public.jsonl")
            if sample_record["group"] not in development_sets
            and (sample_record["label"] == 0 or held(sample_record))
        ],
        "Gemini": [
            sample_record
            for sample_record in read(dataset_dir / "locked.jsonl")
            if sample_record["source"] == "detect"
            and sample_record["kind"] in ["generated", "original"]
        ],
    }
    result_rows = []
    document_ids = []
    for model_family, document_rows in family_tests.items():
        assert not {document_record["group"] for document_record in document_rows} & used_ids
        assert all(
            not document_record["label"] or model_family.lower() in document_record["generator"].lower()
            for document_record in document_rows
        )
        model_scores = predict(document_rows)
        true_labels = np.array([document_record["label"] for document_record in document_rows])
        for language_code in ["all", "ru", "en"]:
            selection_mask = np.array(
                [
                    language_code == "all" or document_record["lang"] == language_code
                    for document_record in document_rows
                ]
            )
            result_rows.append(
                dict(
                    family=model_family,
                    lang=language_code,
                    cut=score_cutoff,
                    **metrics(true_labels[selection_mask], model_scores[selection_mask], score_cutoff),
                )
            )
        document_ids.extend(
            dict(id=sample_record["id"], family=model_family, score=predicted_score)
            for sample_record, predicted_score in zip(document_rows, model_scores)
        )
    pd.DataFrame(document_ids).to_csv(dataset_dir / "family_predictions.csv", index=False)
    data_frame = pd.DataFrame(result_rows)
    data_frame["weights"] = digest(output_path / (model_name + ".safetensors"))
    data_frame.to_csv(results_dir / "family_encoder.csv", index=False)
    print(data_frame[["family", "lang", "n", "ap", "tpr1", "fp", "fpr", "recall"]].round(4))


if __name__ == "__main__":
    main()
