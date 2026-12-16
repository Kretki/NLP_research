import json
import re

import numpy as np

from detector.data import processed_dir, read
from detector.metrics import evaluate
from detector.torch_model import TorchDetector
from scripts.test_gpu import output_dir, score_batched, views


def trim(document_text):
    sentences = re.split(r"(?<=[.!?])\s+", document_text)
    return " ".join(sentences[1:-1]) if len(sentences) > 3 else document_text


def shift(document_text):
    split_offset = document_text.find(" ", len(document_text) // 2)
    return (
        (document_text[split_offset:] + " " + document_text[:split_offset]).strip()
        if split_offset > 0
        else document_text
    )


def main():
    detector_model = TorchDetector()
    input_data = views()
    output_data = {}
    test_cases = {
        "base": lambda document_text: document_text,
        "whitespace": lambda document_text: "\n\n".join(document_text.split()),
        "punctuation": lambda document_text: re.sub(r"[!?;:—–]", ".", document_text),
        "no_format": lambda document_text: re.sub(
            r"[*#_\u2022]|(?:^|\n)\s*(?:\d+[.)]|-)\s*", " ", document_text
        ),
        "strip_edges": trim,
        "prefix_180": lambda document_text: document_text[:180],
        "relocate": shift,
        "mask_models": lambda document_text: re.sub(
            r"(?i)\b(?:ChatGPT|GPT[- ]?\d\w*|Claude|AI|artificial intelligence)\b",
            "the system",
            document_text,
        ),
    }
    for dataset_split in ["fresh_web", "fresh_ru", "fresh_phi"]:
        document_rows = input_data[dataset_split]
        for field_name, transform_text in test_cases.items():
            transformed = [
                dict(document_record, text=transform_text(document_record["text"]))
                for document_record in document_rows
            ]
            transformed_scores = score_batched(detector_model, transformed)
            if field_name == "base":
                reference_data = transformed_scores
            metric_values = evaluate(
                document_rows,
                transformed_scores,
                detector_model.threshold,
                detector_model.model_config["low_threshold"],
            )
            output_data[dataset_split + "/" + field_name] = dict(
                modified=sum(
                    document_record["text"] != generated_record["text"]
                    for document_record, generated_record in zip(document_rows, transformed)
                ),
                flips=int(
                    np.sum(
                        (transformed_scores >= detector_model.threshold)
                        != (reference_data >= detector_model.threshold)
                    )
                ),
                mean_delta=float(np.mean(abs(transformed_scores - reference_data))),
                **metric_values,
            )
        if dataset_split != "fresh_web":
            document_pairs = [
                (document_record["text"], generated_record["text"])
                for document_record, generated_record in zip(
                    document_rows[::2], document_rows[1::2], strict=True
                )
                if generated_record["parent_id"] == document_record["id"]
            ]
            assert len(document_pairs) * 2 == len(document_rows)
            for position in range(3):
                documents = []
                for human_record, generated_record in document_pairs:
                    text_pieces = [human_record] * 3
                    text_pieces[position] = generated_record
                    documents.append(dict(text=" ".join(text_pieces)))
                transformed_scores = score_batched(detector_model, documents)
                output_data[dataset_split + "/mixed_" + str(position)] = dict(
                    n=len(document_pairs),
                    flagged=int(sum(transformed_scores >= detector_model.threshold)),
                    mean=float(np.mean(transformed_scores)),
                )
    ambiguous = list(read(processed_dir / "borderline.jsonl"))
    prediction_scores = score_batched(detector_model, ambiguous)
    output_data["ambiguous_edits"] = dict(
        n=len(prediction_scores), flagged=int(sum(prediction_scores >= detector_model.threshold))
    )
    (output_dir / "robustness.json").write_text(json.dumps(output_data, indent=2))
    print("Completed", len(output_data), "diagnostics")


if __name__ == "__main__":
    main()
