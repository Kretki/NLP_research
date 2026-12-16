"""Вложенная проверка по сайтам."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from detector.ensemble import decision
from detector.fusion import cat_score, combine, lex_score
from scripts.study_data import dataset_dir, results_dir
from scripts.study_lex import matrix
from scripts.study_metrics import by, interval
from scripts.study_select import basekeys, calibrate, catfit
from scripts.study_stack import lexical_cache, mixed_data, valid


def prepare():
    fold_assignments = pd.read_csv(results_dir / "folds.csv")
    for data_source in ["archive", "tune"]:
        for branch_name in ["char", "word"]:
            feature_matrix = matrix(data_source, branch_name)
            for column_name in [
                fold_column for fold_column in fold_assignments if fold_column.startswith("inner")
            ]:
                lexical_weights = np.load(lexical_cache / f"{branch_name}-{column_name}.npz")
                np.save(
                    lexical_cache / f"{data_source}-{branch_name}-{column_name}.npy",
                    lex_score(feature_matrix, lexical_weights),
                )
            print(data_source, branch_name, flush=True)


def evaluate():
    model_config = json.loads(Path("configs/ensemble.json").read_text())
    branch_spec = model_config["spec"]
    combined_frame, branch_inputs = mixed_data(basekeys(branch_spec))
    public_rows = combined_frame.source.eq("public").values
    selected_mask = (combined_frame.part == "stack").values & valid(combined_frame)
    sample_weights = np.where(
        public_rows,
        1.0,
        np.where(
            combined_frame.source == "archive",
            0.23,
            2 / combined_frame.groupby("group").id.transform("size"),
        ),
    )
    data_frame = combined_frame[public_rows].copy()
    fold_assignments = pd.read_csv(results_dir / "folds.csv", dtype={"id": str})
    assert np.array_equal(fold_assignments.id, data_frame.id)
    true_labels = combined_frame.label.values
    output_rows = []
    intervals = []
    for random_seed_value in [2721, 9517]:
        mode_names = ["strict", "f1", "precision", "global"]
        prediction_scores = {run_mode: np.zeros(len(data_frame)) for run_mode in mode_names}
        for row_index in range(3):
            column_name = f"inner{random_seed_value}_{row_index}"
            fold_indices = fold_assignments[column_name].values
            for branch_name in ["char", "word"]:
                if branch_name not in branch_spec:
                    continue
                branch_inputs[branch_name] = np.concatenate(
                    [np.load(lexical_cache / f"{branch_name}-{column_name}.npz")["score"]]
                    + [
                        np.load(lexical_cache / f"{data_source}-{branch_name}-{column_name}.npy")
                        for data_source in ["tune", "archive"]
                    ]
                )[:, None]
            training_mask = selected_mask.copy()
            training_mask[public_rows] = fold_indices >= 0
            test_indices = np.flatnonzero(fold_indices == -1)
            feature_matrix = combine(branch_inputs, branch_spec)
            prediction_model = catfit(
                feature_matrix[training_mask], true_labels[training_mask], sample_weights[training_mask]
            )
            tree_scores = cat_score(feature_matrix, prediction_model)
            fold_data = combined_frame.copy()
            fold_data.loc[public_rows, "part"] = np.where(fold_indices == -2, "cal", "unused")
            decision_rules = calibrate(fold_data, tree_scores, write_results=False)
            for run_mode in prediction_scores:
                prediction_scores[run_mode][test_indices] = decision(
                    tree_scores[test_indices],
                    data_frame.route.values[test_indices],
                    decision_rules,
                    run_mode,
                )
        for run_mode, tree_scores in prediction_scores.items():
            for metric_record in by(data_frame, tree_scores, 1.0, metric_details=True):
                output_rows.append(dict(seed=random_seed_value, mode=run_mode, **metric_record))
            if run_mode not in ["strict", "f1"]:
                continue
            file_path = dataset_dir / f"oof-{random_seed_value}-{run_mode}.csv"
            pd.DataFrame(
                dict(id=data_frame.id, score=tree_scores, pred=(tree_scores >= 1).astype(int))
            ).to_csv(file_path, index=False)
            metric_name = results_dir / f"public_{random_seed_value}_{run_mode}.json"
            subprocess.run(
                [
                    sys.executable,
                    "evaluate.py",
                    "--labels",
                    "public.parquet",
                    "--predictions",
                    str(file_path),
                    "--out",
                    str(metric_name),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
            )
            if run_mode == "strict":
                previous_scores = np.load(dataset_dir / f"oof-{random_seed_value}.npz")["base_hgb"][
                    :, 0
                ]
                for metric_record in interval(
                    data_frame.label.values, tree_scores, data_frame.group.values, 1.0, previous_scores
                ):
                    intervals.append(dict(seed=random_seed_value, **metric_record))
            print(random_seed_value, run_mode, flush=True)
    pd.DataFrame(output_rows).to_csv(results_dir / "public_stack.csv", index=False)
    pd.DataFrame(intervals).to_csv(results_dir / "public_intervals.csv", index=False)


if __name__ == "__main__":
    if "prepare" in sys.argv:
        prepare()
    if "evaluate" in sys.argv:
        evaluate()
