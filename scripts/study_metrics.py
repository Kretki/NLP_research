"""Калибровка порогов и интервалы по группам."""

import numpy as np
from scipy.stats import binom
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)


def threshold(true_labels, model_scores, run_mode):
    if run_mode in ["strict", "np"]:
        human_scores = np.sort(model_scores[true_labels == 0])[::-1]
        allowed_errors = int(len(human_scores) * 0.01)
        if run_mode == "np":
            allowed_errors = max(0, int(binom.ppf(0.05, len(human_scores), 0.01)) - 1)
        return float(np.nextafter(human_scores[allowed_errors], np.inf))
    precision_values, recall_values, candidate_cutoffs = precision_recall_curve(
        true_labels, model_scores
    )
    if run_mode == "precision":
        valid_mask = np.flatnonzero(precision_values[:-1] >= 0.95)
        return (
            float(candidate_cutoffs[valid_mask[0]])
            if len(valid_mask)
            else float(np.nextafter(candidate_cutoffs[-1], np.inf))
        )
    return float(
        candidate_cutoffs[
            np.argmax(
                (2 * precision_values * recall_values / (precision_values + recall_values + 1e-14))[:-1]
            )
        ]
    )


def metrics(true_labels, model_scores, score_cutoff=0):
    true_labels, model_scores = np.asarray(true_labels, dtype=int), np.asarray(model_scores, float)
    assert np.isfinite(model_scores).all() and set(true_labels) <= {0, 1}
    human_mask = true_labels == 0
    machine_mask = ~human_mask
    predicted_positive = model_scores >= score_cutoff
    false_positives = int(predicted_positive[human_mask].sum())
    true_positives = int(predicted_positive[machine_mask].sum())
    true_negatives = int(human_mask.sum() - false_positives)
    false_negatives = int(machine_mask.sum() - true_positives)
    metric_values = dict(
        n=len(true_labels),
        tp=true_positives,
        fp=false_positives,
        tn=true_negatives,
        fn=false_negatives,
        precision=true_positives / max(1, true_positives + false_positives),
        recall=true_positives / max(1, true_positives + false_negatives),
        f1=2 * true_positives / max(1, 2 * true_positives + false_positives + false_negatives),
        fpr=false_positives / (true_negatives + false_positives) if human_mask.any() else np.nan,
        fnr=false_negatives / max(1, true_positives + false_negatives),
    )
    if not machine_mask.any():
        for metric_name in ("precision", "recall", "f1", "fnr"):
            metric_values[metric_name] = np.nan
    if human_mask.any() and machine_mask.any():
        false_positive_rates, true_positive_rates, unused_item = roc_curve(
            true_labels, model_scores, drop_intermediate=False
        )
        metric_values.update(
            ap=average_precision_score(true_labels, model_scores),
            auc=roc_auc_score(true_labels, model_scores),
            tpr1=true_positive_rates[false_positive_rates <= 0.01][-1],
            tpr05=true_positive_rates[false_positive_rates <= 0.005][-1],
            tpr01=true_positive_rates[false_positive_rates <= 0.001][-1]
            if human_mask.sum() >= 1000
            else np.nan,
            balanced=(1 - metric_values["fpr"] + metric_values["recall"]) / 2,
        )
        token_rank = true_labels[np.argsort(-model_scores, kind="stable")]
        for metric_name in [50, 100, 200, 500]:
            if metric_name <= len(token_rank):
                metric_values["p" + str(metric_name)] = token_rank[:metric_name].mean()
    return metric_values


def by(data_frame, model_scores, score_cutoff=0, metric_details=False):
    for source_name, subset_rows in data_frame.groupby("source"):
        for slice_field in (
            ["all", "lang", "kind", "family", "genre", "length"] if metric_details else ["all", "lang"]
        ):
            if slice_field == "all":
                data_items = [("all", subset_rows)]
            else:
                data_items = subset_rows.groupby(slice_field, dropna=False)
            for slice_value, subgroup in data_items:
                if slice_field in ("kind", "family"):
                    if (subgroup.label == 0).all():
                        continue
                    subgroup = subset_rows[
                        (subset_rows[slice_field] == slice_value)
                        | ((subset_rows.label == 0) & subset_rows.group.isin(subgroup.group))
                    ]
                    if source_name == "public":
                        subgroup = subset_rows[
                            (subset_rows[slice_field] == slice_value) | (subset_rows.label == 0)
                        ]
                subgroup_indices = subgroup.index.to_numpy()
                yield dict(
                    source=source_name,
                    slice=slice_field,
                    key=slice_value,
                    **metrics(
                        subgroup.label,
                        model_scores[subgroup_indices],
                        score_cutoff if np.ndim(score_cutoff) == 0 else score_cutoff[subgroup_indices],
                    ),
                )


def interval(
    true_labels, model_scores, document_groups, score_cutoff, comparison_scores=None, repetitions=400
):
    unused_item, group_indices = np.unique(document_groups, return_inverse=True)
    rows_per_group = [
        np.flatnonzero(group_indices == row_index) for row_index in range(group_indices.max() + 1)
    ]
    random_generator = np.random.default_rng(47291)

    def val(sample_indices):
        metric_record = metrics(
            true_labels[sample_indices],
            model_scores[sample_indices],
            score_cutoff if np.ndim(score_cutoff) == 0 else score_cutoff[sample_indices],
        )
        if comparison_scores is not None and "ap" in metric_record:
            metric_record["ap_gain"] = metric_record["ap"] - average_precision_score(
                true_labels[sample_indices], comparison_scores[sample_indices]
            )
        return metric_record

    sample_rows = [
        val(
            np.concatenate(
                [
                    rows_per_group[group_index]
                    for group_index in random_generator.integers(
                        len(rows_per_group), size=len(rows_per_group)
                    )
                ]
            )
        )
        for unused_item in range(repetitions)
    ]
    for metric_name in ["ap", "auc", "tpr1", "fpr", "f1", "recall", "ap_gain"]:
        data_array = [
            document_record[metric_name]
            for document_record in sample_rows
            if np.isfinite(document_record.get(metric_name, np.nan))
        ]
        if data_array:
            yield dict(
                metric=metric_name,
                lo=np.quantile(data_array, 0.025),
                hi=np.quantile(data_array, 0.975),
                replicates=len(data_array),
            )
