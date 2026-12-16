"""Пороговые метрики с учётом совпадающих оценок."""

import numpy as np
from scipy.special import expit
from scipy.stats import beta
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve


def ci(success_count, trial_count):
    if not trial_count:
        return None
    return [
        0.0
        if success_count == 0
        else float(beta.ppf(0.025, success_count, trial_count - success_count + 1)),
        1.0
        if success_count == trial_count
        else float(beta.ppf(0.975, success_count + 1, trial_count - success_count)),
    ]


def thresholds(true_labels, prediction_scores):
    sample_weights = np.where(
        true_labels == 1, 0.24 / sum(true_labels == 1), 0.76 / sum(true_labels == 0)
    )
    precision_values, recall_values, candidate_cutoffs = precision_recall_curve(
        true_labels, prediction_scores, sample_weight=sample_weights
    )
    f1_values = 2 * precision_values * recall_values / (precision_values + recall_values + 1e-20)
    # Равные оценки остаются по одну сторону порога.
    negative_scores = np.sort(prediction_scores[np.asarray(true_labels) == 0])[::-1]
    return float(candidate_cutoffs[np.argmax(f1_values[:-1])]), float(
        np.nextafter(negative_scores[int(0.01 * len(negative_scores))], np.inf)
    )


def metrics(true_labels, prediction_scores, decision_threshold, low_threshold):
    true_labels = np.asarray(true_labels, dtype=int)
    prediction_scores = np.asarray(prediction_scores, float)
    assert np.isfinite(prediction_scores).all() and len(true_labels) == len(prediction_scores)
    human_count = int(sum(true_labels == 0))
    generated_count = len(true_labels) - human_count
    true_positives = int(sum((prediction_scores >= decision_threshold) & (true_labels == 1)))
    false_positives = int(sum((prediction_scores >= decision_threshold) & (true_labels == 0)))
    true_negatives = human_count - false_positives
    false_negatives = generated_count - true_positives
    metric_report = dict(
        n=len(true_labels),
        n_neg=human_count,
        n_pos=generated_count,
        threshold=decision_threshold,
        low_threshold=low_threshold,
        tp=true_positives,
        fp=false_positives,
        tn=true_negatives,
        fn=false_negatives,
        fpr=false_positives / human_count if human_count else None,
        fpr_ci=ci(false_positives, human_count),
        recall=true_positives / generated_count if generated_count else None,
        recall_ci=ci(true_positives, generated_count),
        fnr=false_negatives / generated_count if generated_count else None,
        precision=true_positives / max(true_positives + false_positives, 1),
        f1=2 * true_positives / max(2 * true_positives + false_positives + false_negatives, 1),
        fixed_fpr=float(sum((prediction_scores >= low_threshold) & (true_labels == 0)) / human_count)
        if human_count
        else None,
        fixed_tpr=float(
            sum((prediction_scores >= low_threshold) & (true_labels == 1)) / generated_count
        )
        if generated_count
        else None,
        brier=float(np.mean((expit(prediction_scores) - true_labels) ** 2))
        if len(true_labels)
        else None,
    )
    if human_count * generated_count:
        false_positive_rates, true_positive_rates, unused_item = roc_curve(
            true_labels, prediction_scores, drop_intermediate=False
        )
        metric_report.update(
            ap=float(average_precision_score(true_labels, prediction_scores)),
            auc=float(roc_auc_score(true_labels, prediction_scores)),
            tpr1=float(true_positive_rates[false_positive_rates <= 0.01].max()),
            tpr01=float(true_positive_rates[false_positive_rates <= 0.001].max())
            if human_count >= 1000
            else None,
            balanced_accuracy=(true_positives / generated_count + true_negatives / human_count) / 2,
        )
    return metric_report


def evaluate(document_rows, prediction_scores, decision_threshold, low_threshold):
    return metrics(
        [document_record["label"] for document_record in document_rows],
        prediction_scores,
        decision_threshold,
        low_threshold,
    )
