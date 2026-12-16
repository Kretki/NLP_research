import json
from pathlib import Path

from detector.data import read
from detector.inference import WebDetector, config_path
from detector.metrics import evaluate
from detector.torch_model import TorchDetector, digest
from scripts.corpus import dataset_dir
from scripts.test_gpu import score_batched

output_dir = Path("results/detector")


def run():
    assert digest(config_path) == json.loads((output_dir / "evaluation.json").read_text())["frozen"]
    document_rows = [
        sample_record
        for sample_record in read(dataset_dir / "web.jsonl")
        if sample_record["label_confidence"] != "Silver"
    ]
    fragment_length = 480
    assert min(len(sample_record["text"]) for sample_record in document_rows) >= fragment_length
    output_records = {}
    for detector_name, detector_class in [("reference", TorchDetector), ("detector", WebDetector)]:
        prediction_model = detector_class()
        output_records[detector_name] = {}
        for row_index, window_position in enumerate(["first", "middle", "last"]):
            window_records = []
            for sample_record in document_rows:
                start_offset = (len(sample_record["text"]) - fragment_length) * row_index // 2
                window_records.append(
                    dict(
                        sample_record,
                        text=sample_record["text"][start_offset : start_offset + fragment_length],
                    )
                )
            prediction_scores = score_batched(prediction_model, window_records)
            data_values = evaluate(
                window_records,
                prediction_scores,
                prediction_model.threshold,
                prediction_model.model_config["low_threshold"],
            )
            del data_values["brier"]
            output_records[detector_name][window_position] = dict(
                metrics=data_values,
                scores=dict(
                    zip(
                        [document_record["id"] for document_record in document_rows],
                        prediction_scores,
                        strict=True,
                    )
                ),
            )
            print(
                detector_name,
                window_position,
                data_values["ap"],
                data_values["tp"],
                data_values["fp"],
                flush=True,
            )
        del prediction_model
    (output_dir / "matched.json").write_text(json.dumps(output_records, indent=2))


if __name__ == "__main__":
    run()
