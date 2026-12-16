"""Оценка на отложенных группах после фиксации модели."""

import json

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import beta, spearmanr

from detector.ensemble import decision, ensemble_dir
from detector.fusion import cat_score, combine
from detector.inference import adjust, config_path
from scripts.study_data import dataset_dir, digest, results_dir
from scripts.study_metrics import by, interval, metrics
from scripts.study_select import basekeys
from scripts.study_stack import frame, inputs, valid


def evaluate():
    freeze_record = json.loads((results_dir / "frozen.json").read_text())
    assert digest(ensemble_dir / "manifest.json") == freeze_record["manifest"]
    model_config = json.loads((ensemble_dir / "manifest.json").read_text())
    decision_rules = model_config["rules"]
    branch_spec = model_config["spec"]
    with np.load(ensemble_dir / "trees.npz") as parameter_archive:
        model_state = dict(parameter_archive)
    lookup_keys = sorted(set(basekeys(branch_spec)) | {"control"})
    data_frames = []
    score_batches = []
    control_scores = []
    for data_source in ["archive", "locked", "practical", "tune"]:
        data_frame = frame(data_source)
        selection_mask = (
            data_frame.part.eq("locked") if data_source != "tune" else data_frame.source.eq("news")
        )
        input_data = inputs(data_source, lookup_keys, "all")
        tree_scores = cat_score(combine(input_data, branch_spec), model_state)
        source_control_scores = adjust(
            data_frame.text,
            input_data["control"][:, 0],
            json.loads(config_path.read_text())["calibration"],
        )
        score_batches.extend(tree_scores[selection_mask])
        control_scores.extend(source_control_scores[selection_mask])
        data_frames.append(data_frame[selection_mask])
    evaluation_frame = pd.concat(data_frames, ignore_index=True)
    raw_scores = np.array(score_batches)
    source_control_scores = np.array(control_scores)
    mode_names = {
        run_mode: decision(raw_scores, evaluation_frame.route, decision_rules, run_mode)
        for run_mode in ["strict", "global", "f1", "precision"]
    }
    mode_names["control_replay"] = source_control_scores
    evaluation_frame["raw"] = raw_scores
    for operating_mode, tree_scores in mode_names.items():
        evaluation_frame[operating_mode] = tree_scores
    column_names = [
        "id",
        "group",
        "source",
        "kind",
        "lang",
        "family",
        "genre",
        "label",
        "length",
        "raw",
        *mode_names,
    ]
    evaluation_frame[column_names].to_csv(dataset_dir / "locked_predictions.csv", index=False)
    true_labels = evaluation_frame.label.values
    source_records = []
    bootstrap = []
    calibration = []
    matched_rows = []
    error_records = []
    main_score = evaluation_frame[valid(evaluation_frame)]
    for operating_mode, tree_scores in mode_names.items():
        for metric_record in by(
            main_score, tree_scores, 1.0, metric_details=operating_mode in ["strict", "f1"]
        ):
            source_records.append(dict(mode=operating_mode, **metric_record))
        for data_source, subset_rows in main_score.groupby("source"):
            subset_indices = subset_rows.index
            if len(subset_rows) < 10:
                continue
            if operating_mode == "strict":
                for metric_record in interval(
                    true_labels[subset_indices],
                    tree_scores[subset_indices],
                    subset_rows.group.values,
                    1.0,
                    source_control_scores[subset_indices],
                ):
                    bootstrap.append(dict(source=data_source, **metric_record))
                for data_kind, row_indices in [
                    (
                        "FP",
                        subset_rows.index[
                            (true_labels[subset_indices] == 0) & (tree_scores[subset_indices] >= 1)
                        ],
                    ),
                    (
                        "FN",
                        subset_rows.index[
                            (true_labels[subset_indices] == 1) & (tree_scores[subset_indices] < 1)
                        ],
                    ),
                    ("border", subset_rows.index[np.argsort(abs(tree_scores[subset_indices] - 1))[:5]]),
                ]:
                    for example_index in row_indices[:8]:
                        error_records.append(
                            dict(
                                error=data_kind,
                                **{
                                    filtered_rows: evaluation_frame.at[example_index, filtered_rows]
                                    for filtered_rows in column_names
                                },
                            )
                        )
                for calibration_name, probabilities in [
                    ("raw", expit(raw_scores)),
                    (
                        "platt",
                        expit(raw_scores * decision_rules["platt"][0] + decision_rules["platt"][1]),
                    ),
                    ("temperature", expit(raw_scores / decision_rules["temperature"])),
                    ("isotonic", np.interp(raw_scores, *decision_rules["isotonic"])),
                ]:
                    calibration.append(
                        dict(
                            source=data_source,
                            method=calibration_name,
                            brier=(
                                (probabilities[subset_indices] - true_labels[subset_indices]) ** 2
                            ).mean(),
                            **metrics(true_labels[subset_indices], probabilities[subset_indices], 0.5),
                        )
                    )
            human_rows = subset_rows[subset_rows.label == 0].set_index("group").text.str.len()
            if human_rows.empty or human_rows.index.has_duplicates:
                continue
            for data_kind, positive_rows in subset_rows[subset_rows.label == 1].groupby("kind"):
                length_ratio = positive_rows.text.str.len() / positive_rows.group.map(human_rows)
                for comparison_name, selection_mask in [
                    ("pairs", length_ratio.notna()),
                    ("matched", length_ratio.between(0.8, 1.25)),
                ]:
                    selected_edits = positive_rows[selection_mask]
                    comparison_rows = subset_rows[
                        (subset_rows.label == 0) & subset_rows.group.isin(selected_edits.group)
                    ]
                    if len(selected_edits) == 0:
                        continue
                    row_indices = list(comparison_rows.index) + list(selected_edits.index)
                    matched_rows.append(
                        dict(
                            source=data_source,
                            mode=operating_mode,
                            kind=data_kind,
                            test=comparison_name,
                            **metrics(true_labels[row_indices], tree_scores[row_indices], 1.0),
                        )
                    )
    for metric_record in source_records:
        human_count = metric_record["fp"] + metric_record["tn"]
        false_positives = metric_record["fp"]
        if human_count > 0:
            metric_record["fpr_low"] = (
                float(beta.ppf(0.025, false_positives, human_count - false_positives + 1))
                if false_positives
                else 0
            )
            metric_record["fpr_high"] = (
                float(beta.ppf(0.975, false_positives + 1, human_count - false_positives))
                if false_positives < human_count
                else 1.0
            )
    pd.DataFrame(source_records).to_csv(results_dir / "final.csv", index=False)
    pd.DataFrame(bootstrap).to_csv(results_dir / "bootstrap.csv", index=False)
    pd.DataFrame(calibration).to_csv(results_dir / "probability_calibration.csv", index=False)
    pd.DataFrame(matched_rows).to_csv(results_dir / "matched.csv", index=False)
    pd.DataFrame(error_records).to_csv(results_dir / "errors.csv", index=False)
    edited_texts = []
    for data_kind, subset_rows in evaluation_frame[evaluation_frame.source == "slop"].groupby("kind"):
        if data_kind != "human":
            edited_texts.append(
                dict(
                    kind=data_kind,
                    n=len(subset_rows),
                    flagged=int((subset_rows.strict >= 1).sum()),
                    rho=spearmanr(subset_rows.intensity, subset_rows.raw).statistic
                    if subset_rows.intensity.nunique() > 1
                    else None,
                )
            )
    for filtered_rows, subset_rows in evaluation_frame[
        (evaluation_frame.source == "slop") & (evaluation_frame.label == -1)
    ].groupby(evaluation_frame.intensity >= 0.15):
        edited_texts.append(
            dict(
                kind="medium" if filtered_rows else "light",
                n=len(subset_rows),
                flagged=int((subset_rows.strict >= 1).sum()),
            )
        )
    update_rows = evaluation_frame[evaluation_frame.kind == "update"]
    edited_texts.append(
        dict(kind="update", n=len(update_rows), flagged=int((update_rows.strict >= 1).sum()))
    )
    pd.DataFrame(edited_texts).to_csv(results_dir / "edits.csv", index=False)
    print(
        pd.DataFrame(source_records)
        .query("slice=='all' and mode=='strict'")[
            ["source", "n", "ap", "tpr1", "fp", "tp", "f1", "fpr"]
        ]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    evaluate()
