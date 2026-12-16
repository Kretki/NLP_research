import json
from pathlib import Path

from detector.data import read, write
from detector.inference import WebDetector, config_path
from detector.torch_model import digest
from scripts.cc_gpu import summarize
from scripts.test_gpu import score_batched

output_dir = Path("results/detector")


def run():
    assert digest(config_path) == json.loads((output_dir / "evaluation.json").read_text())["frozen"]
    metadata = json.loads(Path("data/manifests/fw_sample.json").read_text())
    file_path = Path("data/cache/fw_inputs.jsonl")
    assert digest(file_path) == metadata["sha256"]
    document_rows = list(read(file_path))
    prediction_model = WebDetector()
    prediction_scores = score_batched(prediction_model, document_rows)
    for document_record, model_score in zip(document_rows, prediction_scores, strict=True):
        del document_record["text"]
        document_record.update(
            score=float(model_score), pred=int(model_score >= prediction_model.threshold)
        )
    write(output_dir / "cc_predictions.jsonl", document_rows)
    statistics = json.loads((output_dir / "detector.json").read_text())
    # Сценарная оценка для архивов и Phi.
    reference_sets = {
        language_code: dict(
            fp=statistics[language_code + "_archive"]["fp"],
            n_neg=statistics[language_code + "_archive"]["n_neg"],
            tp=statistics[language_code + "_phi"]["tp"],
            n_pos=statistics[language_code + "_phi"]["n_pos"],
        )
        for language_code in ["ru", "en"]
    }
    (output_dir / "cc_assumptions.json").write_text(json.dumps(reference_sets, indent=2))
    summarize(
        reference_sets,
        document_rows,
        metadata["eligible"],
        prediction_model.profile(),
        destination=output_dir,
        references={"en": "en", "ru": "ru"},
    )


if __name__ == "__main__":
    run()
