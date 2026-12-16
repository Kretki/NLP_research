"""Чувствительность к экспертной правке."""

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from detector.ensemble import Stack
from detector.inference import WebDetector
from scripts.study_data import Index, dataset_dir, random_seed, read, results_dir, uid
from scripts.study_metrics import metrics


def panel():
    duplicate_index = Index()
    for file_path in [
        dataset_dir / "public.jsonl",
        dataset_dir / "archive.jsonl",
        dataset_dir / "external.jsonl",
        dataset_dir / "own.jsonl",
        "data/processed/dataset.jsonl",
    ]:
        for document_record in read(file_path):
            duplicate_index.add(document_record["text"], skip_similarity=True)
    input_data = pd.DataFrame(read("data/processed/beemo.jsonl"))
    document_groups = []
    for document_group, sample_triple in input_data.groupby("source_document_id", sort=False):
        assert len(sample_triple) == 3 and sample_triple.generation_type.tolist() == [
            "human",
            "raw",
            "expert",
        ]
        group_start = len(duplicate_index.documents)
        if not any(
            duplicate_index.add(text_item, group_start=group_start) for text_item in sample_triple.text
        ):
            document_groups.append(document_group)
    input_data = input_data[input_data.source_document_id.isin(document_groups)].reset_index(drop=True)
    input_data["group"] = input_data.source_document_id.map(uid)
    print("kept", len(document_groups), "triplets", flush=True)
    input_data[["id", "group", "generation_type", "domain", "pair_model", "text_hash"]].to_csv(
        results_dir / "beemo_groups.csv", index=False
    )
    return input_data


def paired(true_labels, model_scores):
    model_scores = model_scores.reshape(-1, 3)
    random_generator = np.random.default_rng(random_seed)
    data_values = []
    for unused_item in range(400):
        sample_rows = model_scores[random_generator.integers(len(model_scores), size=len(model_scores))]
        data_values.append(
            average_precision_score(true_labels, sample_rows[:, [0, 2]].ravel())
            - average_precision_score(true_labels, sample_rows[:, [0, 1]].ravel())
        )
    return np.quantile(data_values, [0.025, 0.975])


def main():
    input_data = panel()
    true_labels = input_data.label.values
    output_data = []
    for model_name in ["control", "ensemble"]:
        prediction_model = WebDetector("cuda") if model_name == "control" else Stack("cuda")
        model_scores = np.concatenate(
            [
                prediction_model.predict(input_data.text.iloc[batch_start : batch_start + 32].tolist())
                for batch_start in range(0, len(input_data), 32)
            ]
        )
        input_data[model_name] = model_scores
        print(model_name, len(model_scores), flush=True)
        lower_bound, upper_bound = paired(true_labels.reshape(-1, 3)[:, :2].ravel(), model_scores)
        for variant_name in ["raw", "expert"]:
            subset_rows = input_data[input_data.generation_type.isin(["human", variant_name])]
            for field_name in ["all", "domain", "pair_model"]:
                for lookup_key, group_name in (
                    [("all", subset_rows)] if field_name == "all" else subset_rows.groupby(field_name)
                ):
                    output_data.append(
                        dict(
                            model=model_name,
                            variant=variant_name,
                            field=field_name,
                            key=lookup_key,
                            ap_change_low=lower_bound if field_name == "all" else None,
                            ap_change_high=upper_bound if field_name == "all" else None,
                            **metrics(group_name.label.values, group_name[model_name].values, 1),
                        )
                    )
        del prediction_model
    input_data[["id", "control", "ensemble"]].to_csv(dataset_dir / "beemo.csv", index=False)
    results_table = pd.DataFrame(output_data)
    results_table.to_csv(results_dir / "beemo.csv", index=False)
    print(
        results_table.query("field=='all'")[
            [
                "model",
                "variant",
                "n",
                "ap",
                "tpr1",
                "fp",
                "tp",
                "f1",
                "ap_change_low",
                "ap_change_high",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
