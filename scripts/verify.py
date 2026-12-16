"""Сверка контрольной модели и её прогнозов."""

import csv
import json
import zipfile
from pathlib import Path

import numpy as np

from detector.data import read, sha, shingles
from detector.inference import config_path
from detector.metrics import metrics
from detector.torch_model import digest
from scripts.corpus import dataset_dir, manifest_dir
from scripts.package import control_archive
from scripts.train import data, training_log

output_dir = Path("results/detector")


def table(file_path):
    with open(file_path) as input_stream:
        return list(csv.DictReader(input_stream))


def verify():
    execution_record = json.loads((output_dir / "evaluation.json").read_text())
    model_config = json.loads(config_path.read_text())
    assert digest(config_path) == execution_record["frozen"]
    for file_path, signature in model_config["files"].items():
        assert digest(file_path) == signature
    for split_name, signature in execution_record["test"].items():
        assert digest(dataset_dir / split_name) == signature
    assert digest("configs/training.json") == model_config["settings_hash"]
    training_rows, validation_checks, calibration_rows = data()
    tagged_rows = training_rows + sum(validation_checks.values(), []) + calibration_rows
    assert model_config["data_hash"] == sha(
        json.dumps(
            [
                (document_record["id"], document_record["label"], sha(document_record["text"]))
                for document_record in tagged_rows
            ]
        )
    )
    assert not any(document_record.get("generator_family") == "Phi" for document_record in tagged_rows)
    for section_name in ["final", "web", "train", "originals"]:
        for document_record, expected_digest in zip(
            read(dataset_dir / (section_name + ".jsonl")),
            read(manifest_dir / (section_name + ".jsonl")),
            strict=True,
        ):
            assert (
                sha(document_record.pop("text")) == document_record["text_hash"]
                and document_record == expected_digest
            )
    for document_record in json.loads((manifest_dir / "ranges.json").read_text()):
        assert digest(document_record["file"]) == document_record["sha256"]
    validation_table = table(training_log / "validation.csv")
    assert (
        max(validation_table, key=lambda document_record: float(document_record["objective"]))["trial"]
        == model_config["trial"]
    )
    for document_record in validation_table:
        model_name = document_record["trial"]
        report_data = json.loads((training_log / (model_name + ".json")).read_text())
        assert float(document_record["objective"]) == max(
            expected_digest["objective"] for expected_digest in report_data["history"]
        )
    previous_value = {sample_record["domain"] for sample_record in tagged_rows}
    current_value = list(read(dataset_dir / "web.jsonl")) + [
        document_record
        for document_record in read(dataset_dir / "final.jsonl")
        if document_record["split"].startswith("test")
    ]
    assert not previous_value & {sample_record["domain"] for sample_record in current_value}
    assert not {sample_record["text_hash"] for sample_record in tagged_rows} & {
        document_record["text_hash"] for document_record in current_value
    }
    signature = set().union(
        *(shingles(input_record["text"]) for input_record in read(dataset_dir / "final.jsonl"))
    )
    for input_record in read("data/processed/beemo.jsonl"):
        word_ngrams = shingles(input_record["text"])
        assert not word_ngrams or len(word_ngrams & signature) < 0.5 * len(word_ngrams)
    predictions = 0
    for lookup_key in ["detector", "reference", "reference_recal", "detector_global"]:
        document_rows = table(output_dir / (lookup_key + ".csv"))
        predictions += len(document_rows)
        statistics = json.loads((output_dir / (lookup_key + ".json")).read_text())
        assert {document_record["split"] for document_record in document_rows} == set(statistics)
        for field_name, metric_record in statistics.items():
            split_records = [
                document_record
                for document_record in document_rows
                if document_record["split"] == field_name
            ]
            assert (
                metric_record["n"]
                == len(split_records)
                == len({document_record["id"] for document_record in split_records})
            )
            prediction_scores = np.array(
                [float(document_record["score"]) for document_record in split_records]
            )
            assert np.isfinite(prediction_scores).all()
            assert np.array_equal(
                prediction_scores >= metric_record["threshold"],
                [int(document_record["pred"]) for document_record in split_records],
            )
            if "positive" in metric_record:
                assert all(not document_record["label"] for document_record in split_records)
                assert metric_record["positive"] == int(
                    sum(prediction_scores >= metric_record["threshold"])
                )
            else:
                recomputed = metrics(
                    [int(document_record["label"]) for document_record in split_records],
                    prediction_scores,
                    metric_record["threshold"],
                    metric_record["low_threshold"],
                )
                del recomputed["brier"]
                assert recomputed == metric_record
    print(predictions, "строк прогнозов проверено", flush=True)
    benchmark_report = json.loads((output_dir / "benchmark.json").read_text())
    assert (
        benchmark_report["docs"] == 3000
        and benchmark_report["max_chars"] == 650000
        and benchmark_report["max_delta"] <= 0.001
        and benchmark_report["changed"] == 0
        and benchmark_report["device"] == "cuda"
    )
    for row_index, document_record in enumerate(benchmark_report["runs"]):
        assert document_record["sha256"] == digest(output_dir / f"bench{row_index}.csv")
        assert (
            0 < document_record["elapsed_s"] <= 1800
            and document_record["peak_mib"] < 32768
            and 0 < document_record["profile"]["vram_mib"] < 16384
        )
    source_names = json.loads((output_dir / "cc_assumptions.json").read_text())
    crawl_rows = list(read(output_dir / "cc_predictions.jsonl"))
    assert len(crawl_rows) == len({document_record["id"] for document_record in crawl_rows}) == 7680
    assert not {
        document_record["domain"] for document_record in read(dataset_dir / "originals.jsonl")
    } & {document_record["domain"] for document_record in crawl_rows}
    for document_record in table(output_dir / "cc_share.csv"):
        subset_rows = [
            sample_record
            for sample_record in crawl_rows
            if str(sample_record["year"]) == document_record["year"]
            and sample_record["lang"] == document_record["lang"]
            and document_record["domain"]
            in ["ALL", sample_record["domain"], "topic/" + sample_record["topic"]]
        ]
        metric_record = source_names[document_record["lang"]]
        split_name, reference_tpr = (
            metric_record["fp"] / metric_record["n_neg"],
            metric_record["tp"] / metric_record["n_pos"],
        )
        assert len(subset_rows) == int(document_record["n_docs"])
        raw_share = np.mean([sample_record["pred"] for sample_record in subset_rows])
        assert np.isclose(raw_share, float(document_record["raw_share"])) and np.isclose(
            (raw_share - split_name) / (reference_tpr - split_name),
            float(document_record["corrected_share"]),
        )
        assert float(document_record["ci_low"]) <= float(document_record["ci_high"])
    portable_report = json.loads((output_dir / "portable.json").read_text())
    assert (
        portable_report["sha256"] == digest(control_archive) and portable_report["max_delta"] <= 0.001
    )
    with zipfile.ZipFile(control_archive) as release_zip:
        assert release_zip.testzip() is None
        for model_name in release_zip.namelist():
            if model_name not in model_config["files"] and model_name != str(config_path):
                continue
            with release_zip.open(model_name) as split_name:
                import hashlib

                assert hashlib.file_digest(split_name, "sha256").hexdigest() == digest(model_name)
    print("Проверены веса, разбиения, метрики, срезы Common Crawl, скорость и архив.")


if __name__ == "__main__":
    verify()
