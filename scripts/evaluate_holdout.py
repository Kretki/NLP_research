import csv
import html
import json
import re
from pathlib import Path

import numpy as np

from detector.data import norm, read
from detector.inference import WebDetector, adjust, config_path
from detector.metrics import evaluate
from detector.torch_model import TorchDetector, digest
from detector.web import extract
from scripts.assemble import prose
from scripts.clean_pairs import quality
from scripts.corpus import dataset_dir, generated_dir
from scripts.test_gpu import score_batched, views

output_dir = Path("results/detector")


def slices():
    document_rows = list(read(dataset_dir / "final.jsonl"))
    assert [
        document_record
        for document_record in document_rows
        if not document_record["split"].startswith("test")
    ] == list(read(dataset_dir / "train.jsonl"))
    text_parts = {}
    for language_code in ["ru", "en"]:
        document_pairs = [
            document_record
            for document_record in document_rows
            if document_record["lang"] == language_code and document_record["split"] == "test"
        ]
        assert document_pairs and all(
            document_record["generator"] == "Phi-4-mini-instruct"
            for document_record in document_pairs
            if document_record["label"]
        )
        records_by_id = {
            document_record["id"]: document_record["text"]
            for document_record in document_pairs
            if not document_record["label"]
        }
        for document_record in document_pairs:
            assert (
                norm(extract("<article><p>" + html.escape(document_record["text"]) + "</p></article>"))
                == document_record["text"]
            )
        text_parts[language_code + "_phi"] = document_pairs
        text_parts[language_code + "_archive"] = [
            document_record
            for document_record in document_rows
            if document_record["lang"] == language_code and document_record["split"] == "test_human"
        ]
        # Для смешанных текстов нет бинарной метки.
        mixed_rows = []
        for document_record in document_pairs:
            if document_record["label"]:
                source_record = records_by_id[document_record["source_document_id"]]
                rewritten_text = document_record["text"]
                mixed_rows.append(
                    dict(
                        document_record,
                        id=document_record["id"] + "-mix",
                        text=source_record[: len(source_record) // 2]
                        + " "
                        + rewritten_text[len(rewritten_text) // 2 :],
                    )
                )
        text_parts[language_code + "_mixed"] = mixed_rows
    originals = {
        document_record["id"]: document_record
        for document_record in read(dataset_dir / "originals.jsonl")
        if document_record["split"] == "test"
    }
    for file_path in sorted(generated_dir.glob("test-*.jsonl")):
        for response in read(file_path):
            original_record = originals[response["parent_id"]]
            if quality(response, original_record)[0] != "copy":
                continue
            source_record = prose(re.sub(r"<think>.*?</think>", "", response["raw"], flags=re.S | re.I))
            if source_record.casefold() == original_record["text"].casefold():
                continue
            text_parts.setdefault(original_record["lang"] + "_light", []).append(
                dict(
                    original_record,
                    id=original_record["id"] + "-light",
                    text=source_record,
                    generator=response["generator"],
                )
            )
    web_rows = list(read(dataset_dir / "web.jsonl"))
    text_parts["web"] = [
        document_record
        for document_record in web_rows
        if document_record["label_confidence"] != "Silver"
    ]
    text_parts["silver"] = [
        document_record
        for document_record in web_rows
        if document_record["label_confidence"] == "Silver"
    ]
    text_parts["web_1000"] = [
        dict(document_record, id=document_record["id"] + "-clip", text=document_record["text"][:1000])
        for document_record in text_parts["web"]
    ]
    text_parts["web_mask"] = [
        dict(
            document_record,
            id=document_record["id"] + "-mask",
            text=re.sub(
                r"(?i)\b(?:ChatGPT|Claude(?: Code)?|OpenAI|Anthropic|GPT[- ]?\d*|AI|LLMs?|artificial intelligence)\b",
                "[term]",
                document_record["text"],
            ),
        )
        for document_record in text_parts["web"]
    ]
    for view_name, sample_rows in views().items():
        text_parts["reg_" + view_name] = sample_rows
    return text_parts


def report(lookup_key, evaluation_sets, prediction_scores, decision_threshold, low_threshold):
    summary_rows = {}
    with (output_dir / (lookup_key + ".csv")).open("w") as output_stream:
        csv_writer = csv.writer(output_stream)
        csv_writer.writerow(
            ["split", "id", "lang", "domain", "generator", "group", "length", "label", "score", "pred"]
        )
        for evaluation_slice, document_rows in evaluation_sets.items():
            sample_values = np.array(
                [prediction_scores[document_record["id"]] for document_record in document_rows]
            )
            uncertain = evaluation_slice == "silver" or evaluation_slice.endswith(("_mixed", "_light"))
            if uncertain:
                summary_rows[evaluation_slice] = dict(
                    n=len(document_rows),
                    positive=int((sample_values >= decision_threshold).sum()),
                    threshold=decision_threshold,
                )
            else:
                summary_rows[evaluation_slice] = evaluate(
                    document_rows, sample_values, decision_threshold, low_threshold
                )
                del summary_rows[evaluation_slice]["brier"]
            for document_record, document_score in zip(document_rows, sample_values, strict=True):
                csv_writer.writerow(
                    [
                        evaluation_slice,
                        document_record["id"],
                        document_record["lang"],
                        document_record["domain"],
                        document_record["generator"],
                        document_record.get("source_document_id", document_record["id"]),
                        len(document_record["text"]),
                        "" if uncertain else document_record["label"],
                        document_score,
                        int(document_score >= decision_threshold),
                    ]
                )
            summary_metrics = summary_rows[evaluation_slice]
            if evaluation_slice in ("web", "ru_phi", "en_phi", "ru_archive", "en_archive"):
                print(
                    lookup_key,
                    evaluation_slice,
                    summary_metrics["n"],
                    round(summary_metrics.get("ap", 0), 4),
                    summary_metrics["tp"],
                    summary_metrics["fp"],
                    flush=True,
                )
    (output_dir / (lookup_key + ".json")).write_text(json.dumps(summary_rows, indent=2))
    return summary_rows


def run():
    output_dir.mkdir(parents=True, exist_ok=True)
    frozen_model = digest(config_path)
    model_config = json.loads(config_path.read_text())
    text_parts = slices()
    unique_records = {}
    for sample_rows in text_parts.values():
        for document_record in sample_rows:
            assert (
                unique_records.setdefault(document_record["id"], document_record)["text"]
                == document_record["text"]
            )
    document_rows = list(unique_records.values())
    document_texts = [document_record["text"] for document_record in document_rows]
    file_info = dict(
        frozen=frozen_model,
        n=len(document_rows),
        test={file_name: digest(dataset_dir / file_name) for file_name in ("final.jsonl", "web.jsonl")},
    )
    output_values = {}
    for lookup_key in ["detector", "reference"]:
        prediction_model = WebDetector() if lookup_key == "detector" else TorchDetector()
        data_values = score_batched(prediction_model, document_rows)
        output_values[lookup_key] = report(
            lookup_key,
            text_parts,
            dict(zip(unique_records, data_values, strict=True)),
            prediction_model.threshold,
            prediction_model.model_config["low_threshold"],
        )
        if lookup_key == "reference":
            reference_data = json.loads(Path("experiments/detector/reference.json").read_text())["cfg"]
            calibrated = adjust(document_texts, data_values, reference_data["calibration"])
            output_values["reference_recal"] = report(
                "reference_recal",
                text_parts,
                dict(zip(unique_records, calibrated, strict=True)),
                1.0,
                reference_data["low_threshold"],
            )
        else:
            from detector.inference import script_group

            model_specs = model_config["calibration"]
            original = [
                (model_score - 1) * model_specs[script_group(document_text)]["scale"]
                + model_specs[script_group(document_text)]["cut"]
                for document_text, model_score in zip(document_texts, data_values, strict=True)
            ]
            output_values["detector_global"] = report(
                "detector_global",
                text_parts,
                dict(zip(unique_records, original, strict=True)),
                model_config["global_cut"],
                model_config["global_cut"],
            )
        file_info[lookup_key] = prediction_model.profile()
        del prediction_model
    assert digest(config_path) == frozen_model
    (output_dir / "evaluation.json").write_text(json.dumps(file_info, indent=2))
    field_names = (
        "n n_neg n_pos ap auc tpr1 f1 precision recall fpr fp tp fixed_fpr fixed_tpr positive".split()
    )
    with (output_dir / "comparison.csv").open("w") as file_name:
        csv_writer = csv.writer(file_name)
        csv_writer.writerow(["model", "slice", *field_names])
        for lookup_key, split_results in output_values.items():
            for slice_name, metric_record in split_results.items():
                csv_writer.writerow(
                    [
                        lookup_key,
                        slice_name,
                        *[metric_record.get(field_name) for field_name in field_names],
                    ]
                )


if __name__ == "__main__":
    run()
