"""Настройка порогов на отдельной выборке."""

import numpy as np

from detector.inference import adjust, script_group
from detector.metrics import metrics
from scripts.corpus import training_config


def cutoff(true_labels, input_scores, sample_limit):
    true_labels = np.asarray(true_labels, dtype=int)
    input_scores = np.asarray(input_scores, float)
    if not np.isfinite(input_scores).all() or set(true_labels) != {0, 1}:
        raise ValueError("Требуются конечные оценки и примеры обоих классов.")
    sort_order = np.argsort(-input_scores)
    end_positions = np.r_[np.where(np.diff(input_scores[sort_order]) != 0)[0], len(input_scores) - 1]
    true_positives = true_labels[sort_order].cumsum()[end_positions]
    false_positives = end_positions + 1 - true_positives
    true_positive_rate = true_positives / sum(true_labels)
    false_positive_rate = false_positives / (len(true_labels) - sum(true_labels))
    objective_scores = (
        2 * 0.24 * true_positive_rate / (0.24 * (1 + true_positive_rate) + 0.76 * false_positive_rate)
    )
    is_valid = np.where((false_positive_rate <= sample_limit) & (true_positives > 0))[0]
    if not len(is_valid):
        return float(np.nextafter(input_scores.max(), np.inf))
    selected_index = end_positions[is_valid[np.argmax(objective_scores[is_valid])]]
    return float(
        (input_scores[sort_order[selected_index]] + input_scores[sort_order[selected_index + 1]]) / 2
    )


def calibrate(document_rows, raw_scores):
    assert all(document_record["split"] in ("cal", "cal_human") for document_record in document_rows)
    document_texts = [document_record["text"] for document_record in document_rows]
    document_group = np.array([script_group(calibrated_scores) for calibrated_scores in document_texts])
    true_labels = np.array([document_record["label"] for document_record in document_rows])
    model_specs = {}
    for language_group in ("ru", "default"):
        selected_indices = document_group == language_group
        group_scores = raw_scores[selected_indices]
        group_labels = true_labels[selected_indices]
        model_specs[language_group] = dict(
            cut=cutoff(group_labels, group_scores, training_config["max_calibration_fpr"]),
            scale=max(0.20, float(np.std(group_scores[group_labels == 0]))),
            neg=int(sum(group_labels == 0)),
            pos=int(sum(group_labels)),
        )
    calibrated_scores = adjust(document_texts, raw_scores, model_specs)
    low_threshold = max(
        1.0,
        *[
            float(np.nextafter(group_scores[int(0.01 * len(group_scores))], np.inf))
            for group_scores in (
                np.sort(calibrated_scores[(document_group == language_group) & (true_labels == 0)])[
                    ::-1
                ]
                for language_group in model_specs
            )
        ],
    )
    return (
        model_specs,
        low_threshold,
        {
            language_group: metrics(
                true_labels[document_group == language_group],
                calibrated_scores[document_group == language_group],
                1.0,
                low_threshold,
            )
            for language_group in model_specs
        },
    )
