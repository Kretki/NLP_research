import collections
import csv
import json
import math
from pathlib import Path

import pyarrow.parquet as pq

from detector.data import domain, read, sha, write
from detector.inference import config_path
from detector.torch_model import digest
from scripts.corpus import dataset_dir, manifest_dir
from scripts.train import data

dataset_path = Path("data/processed/dataset.jsonl")
column_names = "year lang domain n_docs raw_share corrected_share ci_low ci_high".split()


def assemble():
    training_rows, validation_checks, calibration_rows = data()
    documents = {}
    document_groups = {}
    text_hashes = {}

    def add(document_rows, dataset_split, data_subset):
        for input_record in document_rows:
            lookup_key = input_record["id"]
            assert sha(input_record["text"]) == input_record["text_hash"] and input_record["label"] in (
                0,
                1,
            )
            assert (
                document_groups.setdefault(input_record["source_document_id"], dataset_split)
                == dataset_split
            )
            assert text_hashes.setdefault(input_record["text_hash"], dataset_split) == dataset_split
            if lookup_key in documents:
                assert (
                    documents[lookup_key]["text"] == input_record["text"]
                    and documents[lookup_key]["split"] == dataset_split
                )
                documents[lookup_key]["subsets"].append(data_subset)
                documents[lookup_key].update(
                    {
                        field_name: field_value
                        for field_name, field_value in input_record.items()
                        if field_name not in documents[lookup_key]
                    }
                )
            else:
                documents[lookup_key] = dict(
                    input_record,
                    source_split=input_record["split"],
                    split=dataset_split,
                    subsets=[data_subset],
                )

    add(training_rows, "train", "train")
    for field_name, sample_rows in validation_checks.items():
        add(sample_rows, "validation", field_name)
    add(calibration_rows, "calibration", "calibration")
    for document_record in read(dataset_dir / "final.jsonl"):
        if document_record["split"].startswith("test"):
            add(
                [document_record],
                "test",
                document_record["lang"]
                + ("_phi" if document_record["split"] == "test" else "_archive"),
            )
    add(
        [
            input_record
            for input_record in read(dataset_dir / "web.jsonl")
            if input_record["label_confidence"] != "Silver"
        ],
        "test",
        "web",
    )
    document_rows = list(documents.values())
    model_config = json.loads(config_path.read_text())
    calibration_data = [
        (sample_record["id"], sample_record["label"], sample_record["text_hash"])
        for sample_record in document_rows
        if sample_record["split"] != "test"
    ]
    assert sha(json.dumps(calibration_data)) == model_config["data_hash"]
    write(dataset_path, document_rows)
    write(
        manifest_dir / "dataset.jsonl",
        [
            {
                field_name: field_value
                for field_name, field_value in document_record.items()
                if field_name not in ("text", "source_url", "archive", "provenance")
            }
            for document_record in document_rows
        ],
    )
    assert len(document_rows) == len(list(read(dataset_path))) == 3317
    return document_rows


def cc():
    file_path = Path("results/detector/cc_share.csv")
    memory_samples = list(read("results/detector/cc_predictions.jsonl"))
    reference_data = json.loads(Path("results/detector/cc_assumptions.json").read_text())
    with file_path.open() as input_stream:
        input_reader = csv.DictReader(input_stream)
        assert input_reader.fieldnames == column_names
        source_records = list(input_reader)
    lookup_keys = set()
    for document_record in source_records:
        crawl_year, language_code, category_tag = (
            document_record["year"],
            document_record["lang"],
            document_record["domain"],
        )
        assert (crawl_year, language_code, category_tag) not in lookup_keys
        lookup_keys.add((crawl_year, language_code, category_tag))
        data_subset = [
            sample_record
            for sample_record in memory_samples
            if str(sample_record["year"]) == crawl_year
            and sample_record["lang"] == language_code
            and category_tag in ("ALL", sample_record["domain"], "topic/" + sample_record["topic"])
        ]
        assert len(data_subset) == int(document_record["n_docs"]) > 0
        flagged_share = sum(sample_record["pred"] for sample_record in data_subset) / len(data_subset)
        reference_metrics = reference_data[language_code]
        false_positive_rate, true_positive_rate = (
            reference_metrics["fp"] / reference_metrics["n_neg"],
            reference_metrics["tp"] / reference_metrics["n_pos"],
        )
        assert math.isclose(flagged_share, float(document_record["raw_share"])) and math.isclose(
            (flagged_share - false_positive_rate) / (true_positive_rate - false_positive_rate),
            float(document_record["corrected_share"]),
        )
        lower_bound, upper_bound = float(document_record["ci_low"]), float(document_record["ci_high"])
        assert math.isfinite(lower_bound) and math.isfinite(upper_bound) and lower_bound <= upper_bound
    assert (
        sum(
            int(sample_record["n_docs"])
            for sample_record in source_records
            if sample_record["domain"] == "ALL"
        )
        == len(memory_samples)
        == 7680
    )
    return dict(
        columns=column_names,
        rows=len(source_records),
        documents=len(memory_samples),
        sha256=digest(file_path),
    )


def main():
    document_rows = assemble()
    public_data = pq.read_table("public.parquet", columns=["text", "url"]).to_pylist()
    source_records = [
        document_record for document_record in document_rows if document_record["split"] != "test"
    ]
    audit_results = {}
    for field_name in ["text", "url", "domain"]:

        def field(document_record):
            source_url = document_record.get("source_url") or document_record.get("url") or ""
            return (
                sha(" ".join(document_record["text"].casefold().split()))
                if field_name == "text"
                else (domain(source_url) if field_name == "domain" else source_url)
            )

        known_groups = {field(document_record) for document_record in source_records}
        audit_results[field_name] = sum(
            field(document_record) in known_groups for document_record in public_data
        )
    model_config = json.loads(config_path.read_text())
    for asset_path, expected_digest in model_config["files"].items():
        assert digest(asset_path) == expected_digest
    frequency_counts = {
        split_name: dict(
            collections.Counter(
                "llm" if document_record["label"] else "human"
                for document_record in document_rows
                if document_record["split"] == split_name
            )
        )
        for split_name in ["train", "validation", "calibration", "test"]
    }
    file_info = dict(
        dataset=str(dataset_path),
        rows=len(document_rows),
        classes=frequency_counts,
        sha256=digest(dataset_path),
        overlap_public=audit_results,
        weights=model_config["files"],
        freeze=digest(config_path),
        cc=cc(),
    )
    print(json.dumps(file_info, indent=2))
    (manifest_dir / "delivery.json").write_text(json.dumps(file_info, indent=2))


if __name__ == "__main__":
    main()
