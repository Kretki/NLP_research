import csv
import hashlib
import json
import time
from pathlib import Path

import joblib

from detector.data import granite_model, processed_dir
from detector.experiment import filter_rows, get, model_names, ordinary, score
from detector.metrics import evaluate


def restore(model_name):
    if model_name == "judge":
        return None
    if model_name == "partial":
        import torch

        from detector.neural import LastBlock, base_language_model, load

        neural_model = LastBlock(load(base_language_model)[1])
        neural_model.load_state_dict(torch.load("models/last_block.pt", weights_only=True))
        return neural_model.eval()
    return joblib.load("models/" + model_name + ".joblib")


def main():
    model_config = json.loads(Path("models/selected.json").read_text())
    for lookup_key in ("web", "pairs"):
        assert (
            hashlib.sha256((processed_dir / (lookup_key + ".jsonl")).read_bytes()).hexdigest()
            == model_config[lookup_key + "_sha256"]
        )
    primary_rows = ordinary(get("test"))
    paraphrase_rows = filter_rows(get("test"), generation_type="paraphrase")
    feature_arrays = {
        "test": primary_rows,
        "paraphrase": paraphrase_rows,
        "web_test": get("web_test"),
        "controlled": get("controlled"),
        "silver": get("silver"),
    }
    all_rows = sum(feature_arrays.values(), [])
    lookup_index = {
        document_record["id"]: row_index for row_index, document_record in enumerate(all_rows)
    }
    assert len(lookup_index) == len(all_rows)
    human_text = filter_rows(primary_rows, label=0)
    unknown_rows = filter_rows(primary_rows, generator=granite_model)
    metric_slices = dict(feature_arrays)
    metric_slices.update(
        unknown=human_text + unknown_rows,
        known=[
            document_record
            for document_record in primary_rows
            if document_record["generator"] != granite_model
        ],
        ru=filter_rows(primary_rows, lang="ru"),
        en=filter_rows(primary_rows, lang="en"),
        unknown_matched=[
            document_record
            for document_record in human_text
            if document_record["source_document_id"]
            in {model_scores["source_document_id"] for model_scores in unknown_rows}
        ]
        + unknown_rows,
    )
    for slice_name in ("generator", "generation_type"):
        for slice_value in sorted(
            {
                document_record[slice_name]
                for document_record in primary_rows
                if document_record["label"]
            }
        ):
            metric_slices[slice_name + "_" + slice_value] = human_text + filter_rows(
                primary_rows, **{slice_name: slice_value}
            )
    for slice_name, lower_bound, upper_bound in [
        ("tiny", 0, 250),
        ("short", 250, 1000),
        ("medium", 1000, 10000),
        ("long", 10000, 100000),
        ("extreme", 100000, 1000000),
    ]:
        for source_dataset in ("test", "web_test"):
            metric_slices[source_dataset + "_" + slice_name] = [
                document_record
                for document_record in feature_arrays[source_dataset]
                if lower_bound <= len(document_record["text"]) < upper_bound
            ]
    evaluation_results = {}
    predicted_class = []
    for model_name in model_names:
        event_log = json.loads(Path("experiments/" + model_name + ".json").read_text())
        assert event_log["data_sha"] == model_config["train_val_dev"], model_name
        decision_threshold = event_log["thresholds"]
        start_time = time.perf_counter()
        restored_model = restore(model_name)
        loaded_data = time.perf_counter()
        prediction_scores = score(model_name, restored_model, all_rows)
        statistics = dict(load_s=loaded_data - start_time, head_s=time.perf_counter() - loaded_data)
        for slice_name, subset_rows in metric_slices.items():
            if subset_rows:
                statistics[slice_name] = evaluate(
                    subset_rows,
                    prediction_scores[
                        [lookup_index[document_record["id"]] for document_record in subset_rows]
                    ],
                    *decision_threshold,
                )
        evaluation_results[model_name] = statistics
        print(
            model_name,
            *[round(statistics[slice_name]["ap"], 3) for slice_name in ("test", "unknown", "web_test")],
            flush=True,
        )
        for slice_name, subset_rows in feature_arrays.items():
            for document_record in subset_rows:
                slice_value = prediction_scores[lookup_index[document_record["id"]]]
                predicted_class.append(
                    dict(
                        model=model_name,
                        split=slice_name,
                        id=document_record["id"],
                        label=document_record["label"],
                        score=float(slice_value),
                        pred=int(slice_value >= decision_threshold[0]),
                    )
                )
    Path("results/test.json").write_text(json.dumps(evaluation_results, indent=2, allow_nan=False))
    with open("results/test_predictions.csv", "w", newline="") as output_stream:
        csv_writer = csv.DictWriter(output_stream, fieldnames=list(predicted_class[0]))
        csv_writer.writeheader()
        csv_writer.writerows(predicted_class)


if __name__ == "__main__":
    main()
