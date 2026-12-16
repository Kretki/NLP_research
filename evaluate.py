import argparse
import json
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score, roc_curve

length_boundaries = [0, 1000, 3000, 8000, np.inf]
length_categories = ["<1k", "1k-3k", "3k-8k", ">=8k"]


def tpr_at_fpr(true_labels, prediction_scores, max_false_positive_rate):
    false_positive_rate, true_positive_rate, unused_item = roc_curve(true_labels, prediction_scores)
    return float(true_positive_rate[false_positive_rate <= max_false_positive_rate].max())


def core(true_labels, prediction_scores, predicted_labels):
    return {
        "pr_auc": float(average_precision_score(true_labels, prediction_scores)),
        "roc_auc": float(roc_auc_score(true_labels, prediction_scores)),
        "tpr_at_fpr_1pct": tpr_at_fpr(true_labels, prediction_scores, 0.01),
        "f1": float(f1_score(true_labels, predicted_labels)),
        "fpr": float(predicted_labels[true_labels == 0].mean()),
        "tpr": float(predicted_labels[true_labels == 1].mean()),
    }


def by_slice(dataset_frame, slice_column):
    evaluation_results = {}
    human_rows = dataset_frame[dataset_frame.label == 0]
    for group_name, data_partition in dataset_frame[dataset_frame.label == 1].groupby(slice_column):
        group_frame = (
            pd.concat([human_rows, data_partition])
            if slice_column == "generator"
            else dataset_frame[dataset_frame[slice_column] == group_name]
        )
        if group_frame.label.nunique() < 2:
            continue
        evaluation_results[str(group_name)] = {
            "n": int(len(group_frame)),
            "n_llm": int(group_frame.label.sum()),
            **core(group_frame.label.values, group_frame.score.values, group_frame.pred.values),
        }
    return evaluation_results


def bootstrap(dataset_frame, bootstrap_count, random_seed_value):
    random_generator = np.random.default_rng(random_seed_value)
    document_groups = dataset_frame.group_id.unique()
    group_indices = dataset_frame.groupby("group_id").indices
    sample_values = []
    for unused_item in range(bootstrap_count):
        sampled_groups = random_generator.choice(document_groups, len(document_groups), replace=True)
        document_rows = np.concatenate([group_indices[group_id] for group_id in sampled_groups])
        bootstrap_frame = dataset_frame.iloc[document_rows]
        sample_values.append(
            [
                average_precision_score(bootstrap_frame.label, bootstrap_frame.score),
                roc_auc_score(bootstrap_frame.label, bootstrap_frame.score),
            ]
        )
    lower_bound, upper_bound = np.percentile(np.array(sample_values), [2.5, 97.5], axis=0)
    return {
        "pr_auc_ci95": [float(lower_bound[0]), float(upper_bound[0])],
        "roc_auc_ci95": [float(lower_bound[1]), float(upper_bound[1])],
    }


def evaluate(class_labels, predictions_list, bootstrap_count=1000, random_seed_value=0):
    predictions_list = predictions_list.assign(id=predictions_list.id.astype(str))
    dataset_frame = class_labels.merge(predictions_list[["id", "score", "pred"]], on="id", how="left")
    missing_rows = int(dataset_frame.score.isna().sum())
    if missing_rows:
        raise ValueError(f"Число документов без прогноза — {missing_rows}")
    dataset_frame["pred"] = dataset_frame.pred.astype(int)
    if "group_id" not in dataset_frame:
        dataset_frame["group_id"] = dataset_frame.id
    dataset_frame["len_bin"] = pd.cut(
        dataset_frame.length, length_boundaries, labels=length_categories, right=False
    ).astype(str)
    generator_metrics = by_slice(dataset_frame, "generator")
    evaluation_results = {
        "n": int(len(dataset_frame)),
        "n_llm": int(dataset_frame.label.sum()),
        **core(dataset_frame.label.values, dataset_frame.score.values, dataset_frame.pred.values),
        "worst_generator_roc_auc": min(
            metric_record["roc_auc"] for metric_record in generator_metrics.values()
        ),
        "by_generator": generator_metrics,
        "by_lang": by_slice(dataset_frame, "lang"),
        "by_length": by_slice(dataset_frame, "len_bin"),
    }
    if "generator_in_public" in dataset_frame and (~dataset_frame.generator_in_public).any():
        human_rows = dataset_frame[dataset_frame.label == 0]
        for model_name, selection_mask in (
            ("seen", dataset_frame.generator_in_public),
            ("unseen", ~dataset_frame.generator_in_public),
        ):
            subset_frame = pd.concat(
                [human_rows, dataset_frame[(dataset_frame.label == 1) & selection_mask]]
            )
            evaluation_results[f"{model_name}_generators"] = {
                "n_llm": int(subset_frame.label.sum()),
                **core(subset_frame.label.values, subset_frame.score.values, subset_frame.pred.values),
            }
    if bootstrap_count:
        evaluation_results.update(bootstrap(dataset_frame, bootstrap_count, random_seed_value))
    return evaluation_results


def main():
    argument_parser = argparse.ArgumentParser()
    argument_parser.add_argument("--labels", required=True)
    argument_parser.add_argument("--predictions", required=True)
    argument_parser.add_argument("--n_boot", type=int, default=1000)
    argument_parser.add_argument("--out")
    arguments = argument_parser.parse_args()
    class_labels = pd.read_parquet(arguments.labels)
    predictions_list = (
        pd.read_csv(arguments.predictions, dtype={"id": str})
        if arguments.predictions.endswith(".csv")
        else pd.read_json(arguments.predictions, lines=True, dtype={"id": str})
    )
    if predictions_list.id.duplicated().any():
        sys.exit("В прогнозах повторяются идентификаторы документов.")
    evaluation_results = evaluate(class_labels, predictions_list, arguments.n_boot)
    document_text = json.dumps(evaluation_results, indent=1, ensure_ascii=False)
    if arguments.out:
        open(arguments.out, "w").write(document_text)
    print(
        json.dumps(
            {
                field_name: field_value
                for field_name, field_value in evaluation_results.items()
                if not field_name.startswith("by_")
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
