"""Обучение метамодели по групповым разбиениям."""

import argparse
import json
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from detector.fusion import combine, feature_blocks, meta_score
from detector.study import language, view
from scripts.study_data import dataset_dir, random_seed, read, results_dir
from scripts.study_features import load
from scripts.study_metrics import by, metrics, threshold

lexical_cache = dataset_dir / "lex"
all_branches = ["partial", "rank", "control", "ruai", "voi", "style", "char", "word"]


def frame(data_source):
    data_frame = pd.DataFrame(read(dataset_dir / f"{data_source}.jsonl"))
    data_frame["length"] = pd.cut(
        data_frame.text.str.len(),
        [-1, 249, 999, 7999, 29999, 1e9],
        labels=["tiny", "short", "medium", "long", "extreme"],
    ).astype(str)
    data_frame["route"] = data_frame.text.map(lambda document_text: language(view(document_text)))
    if data_source == "public":
        data_frame["genre"] = "web"
    if data_source == "archive":
        data_frame["source"] = "archive"
        data_frame.loc[
            ~data_frame.id.isin(json.loads((dataset_dir / "archive_keep.json").read_text())), "part"
        ] = "excluded"
    return data_frame


def inputs(data_source, lookup_keys, column_name="fit"):
    branch_inputs = {}
    for branch_name in lookup_keys:
        base_branch = branch_name.removesuffix("_mil")
        if base_branch in ["char", "word"]:
            prediction_scores = (
                np.load(lexical_cache / f"{base_branch}-{column_name}.npz")["score"]
                if data_source == "public"
                else np.load(lexical_cache / f"{data_source}-{base_branch}-{column_name}.npy")
            )
            branch_inputs[base_branch] = prediction_scores[:, None]
        else:
            branch_inputs[base_branch] = load(data_source, base_branch)
    return branch_inputs


def make_model(feature_matrix, true_labels, data_kind, sample_weight=None):
    if data_kind == "lr":
        scale_factor = StandardScaler().fit(feature_matrix, sample_weight=sample_weight)
        fitted_model = LogisticRegression(C=0.08, max_iter=400).fit(
            scale_factor.transform(feature_matrix), true_labels, sample_weight=sample_weight
        )
        coefficients = fitted_model.coef_[0] / scale_factor.scale_
        return dict(
            coef=coefficients, bias=fitted_model.intercept_[0] - scale_factor.mean_ @ coefficients
        )
    if data_kind == "hgb":
        fitted_model = HistGradientBoostingClassifier(
            max_iter=130,
            learning_rate=0.085,
            max_leaf_nodes=15,
            min_samples_leaf=24,
            l2_regularization=2,
            early_stopping=False,
            random_state=random_seed,
        ).fit(feature_matrix, true_labels, sample_weight=sample_weight)
        tree_parameters = [tree_predictor[0].nodes for tree_predictor in fitted_model._predictors]
        tree_starts = np.cumsum(
            [0] + [len(tree_nodes_array) for tree_nodes_array in tree_parameters[:-1]]
        )
        tree_nodes = np.concatenate(tree_parameters)
        node_offsets = np.repeat(tree_starts, list(map(len, tree_parameters)))
        tree_state = dict(
            root=tree_starts,
            value=tree_nodes["value"],
            bias=fitted_model._baseline_prediction.item(),
            feature=tree_nodes["feature_idx"].astype(int),
            threshold=tree_nodes["num_threshold"],
            left=np.where(tree_nodes["is_leaf"], -1, tree_nodes["left"] + node_offsets),
            right=tree_nodes["right"] + node_offsets,
        )
        assert np.allclose(
            meta_score(feature_matrix[:128], tree_state),
            fitted_model.decision_function(feature_matrix[:128]),
        )
        return tree_state
    if data_kind == "cat":
        from catboost import CatBoostClassifier

        return CatBoostClassifier(
            iterations=210,
            depth=6,
            learning_rate=0.1,
            verbose=False,
            allow_writing_files=False,
            random_seed=random_seed,
            thread_count=4,
        ).fit(feature_matrix, true_labels, sample_weight=sample_weight)
    if data_kind == "light":
        from lightgbm import LGBMClassifier

        return LGBMClassifier(
            n_estimators=130,
            learning_rate=0.085,
            num_leaves=15,
            n_jobs=4,
            verbosity=-1,
            random_state=random_seed,
        ).fit(feature_matrix, true_labels, sample_weight=sample_weight)
    raise ValueError(f"Неизвестный тип классификатора {data_kind}")


def score(feature_matrix, prediction_model):
    if isinstance(prediction_model, dict):
        return meta_score(feature_matrix, prediction_model)
    return prediction_model.predict_proba(
        pd.DataFrame(feature_matrix, columns=prediction_model.feature_name_)
        if hasattr(prediction_model, "feature_name_")
        else feature_matrix
    )[:, 1]


def valid(data_frame):
    return (
        (data_frame.label >= 0) & (data_frame.kind != "update") & (data_frame.part != "excluded")
    ).values


def mixed_data(lookup_keys, column_name="fit"):
    source_frames = []
    features = []
    for data_source in ["public", "tune", "archive"]:
        source_frame = frame(data_source)
        if data_source == "archive":
            source_frame.loc[source_frame.part == "fit", "part"] = "stack"
        source_features = inputs(data_source, lookup_keys, column_name)
        assert all(
            len(branch_values) == len(source_frame) for branch_values in source_features.values()
        )
        source_frames.append(source_frame)
        features.append(source_features)
    source_frame = pd.concat(source_frames, ignore_index=True)
    return source_frame, {
        branch_name: np.vstack([feature_mapping[branch_name] for feature_mapping in features])
        for branch_name in features[0]
    }


def mask_weights(data_frame, column_name, external_weight):
    public_rows = (data_frame.source == "public").values
    selected_mask = (
        public_rows & data_frame.part.isin(["fit"] if column_name == "fit" else ["fit", "dev"]).values
    )
    external_mask = (data_frame.part == "stack").values & valid(data_frame)
    if external_weight > 0:
        selected_mask |= external_mask
    group_sizes = data_frame.groupby("group").id.transform("size").values
    sample_weights = np.where(
        public_rows,
        1,
        np.where(
            data_frame.source == "archive", external_weight * 0.23, 2 * external_weight / group_sizes
        ),
    )
    return selected_mask, sample_weights


def development(extra_data):
    lookup_keys = all_branches + extra_data
    data_frame, branch_inputs = mixed_data(lookup_keys)
    true_labels = data_frame.label.values
    validation_mask = (data_frame.part == "dev").values & valid(data_frame)
    output_rows = []
    predicted_class = {}
    field_names = ["partial", "rank", "char", "robust", "ruai", "voi"]
    model_configs = [
        ("lex", ["char", "word"]),
        ("basic", ["control", "style"]),
        ("partial", ["partial", "style"]),
        ("pair", ["partial", "rank", "style"]),
        ("initial", field_names),
        ("full", lookup_keys),
        (
            "mil",
            [
                branch_name + "_mil"
                if branch_name in ["partial", "rank", "control"] + extra_data
                else branch_name
                for branch_name in lookup_keys
            ],
        ),
        ("specialists", ["ruai", "voi", "style"]),
        (
            "noformat",
            [branch_name if branch_name != "style" else "robust" for branch_name in lookup_keys],
        ),
    ]
    for branch_name in lookup_keys:
        model_configs.append(
            (
                "drop_" + branch_name,
                [field_value for field_value in lookup_keys if branch_name != field_value],
            )
        )
    for branch_name in feature_blocks:
        model_configs.append(
            (
                "no-" + branch_name,
                [
                    field_value if field_value != "style" else "no-" + branch_name
                    for field_value in lookup_keys
                ],
            )
        )
    for category_tag, branch_spec in model_configs:
        feature_matrix = combine(branch_inputs, branch_spec)
        main_score = category_tag in ["full", "mil", "initial", "noformat"]
        for data_kind in ["lr", "hgb", "cat", "light"] if main_score else ["hgb"]:
            for external_weight in (
                [0, 0.35, 1]
                if main_score
                else [0, 0.35]
                if not category_tag.startswith("no-")
                else [0.35]
            ):
                selected_mask, sample_weights = mask_weights(data_frame, "fit", external_weight)
                start_time = time.monotonic()
                prediction_model = make_model(
                    feature_matrix[selected_mask],
                    true_labels[selected_mask],
                    data_kind,
                    sample_weights[selected_mask],
                )
                training_seconds = time.monotonic() - start_time
                model_scores = score(feature_matrix, prediction_model)
                model_name = f"{category_tag}_{data_kind}_{external_weight}"
                predicted_class[model_name] = model_scores
                score_cutoff = threshold(
                    true_labels[selected_mask], model_scores[selected_mask], "strict"
                )
                for metric_record in by(data_frame[validation_mask], model_scores, score_cutoff):
                    output_rows.append(
                        dict(
                            model=model_name,
                            branches=",".join(branch_spec),
                            fit_s=training_seconds,
                            seconds=time.monotonic() - start_time,
                            train_n=selected_mask.sum(),
                            **metric_record,
                        )
                    )
        print(category_tag, flush=True)
        pd.DataFrame(output_rows).to_csv(results_dir / "dev.csv", index=False)
    for branch_name in lookup_keys:
        if branch_name not in ["style"]:
            for metric_record in by(data_frame[validation_mask], branch_inputs[branch_name][:, 0]):
                output_rows.append(dict(model=branch_name, branches=branch_name, **metric_record))
    pd.DataFrame(output_rows).to_csv(results_dir / "dev.csv", index=False)
    np.savez_compressed(dataset_dir / "dev_scores.npz", **predicted_class)
    pd.DataFrame(
        {
            branch_name: branch_inputs[branch_name][validation_mask, 0]
            for branch_name in lookup_keys
            if branch_name != "style"
        }
    ).corr("spearman").to_csv(results_dir / "correlations.csv")
    print(
        pd.DataFrame(output_rows)
        .query("slice=='all'")
        .pivot(index="model", columns="source", values="ap")
        .mean(axis=1)
        .nlargest(6)
    )


def oof(lookup_keys):
    data_frame = frame("public")
    true_labels = data_frame.label.values
    fold_assignments = pd.read_csv(results_dir / "folds.csv", dtype={"id": str})
    assert np.array_equal(fold_assignments.id, data_frame.id)
    output_rows = []
    for random_seed_value in [2721, 9517]:
        predictions_list = {}
        for row_index in range(3):
            column_name = f"inner{random_seed_value}_{row_index}"
            fold_indices = fold_assignments[column_name].values
            training_mask = fold_indices >= 0
            calibration_mask = fold_indices == -2
            test_mask = fold_indices == -1
            branch_inputs = inputs("public", lookup_keys, column_name)
            for category_tag, branch_spec in [
                ("lex", ["char"]),
                ("base", ["control", "style"]),
                ("initial", ["partial", "rank", "char", "robust", "ruai", "voi"]),
                ("stack", lookup_keys),
                (
                    "mil",
                    [
                        field_name + "_mil"
                        if field_name in ["partial", "rank", "control"]
                        else field_name
                        for field_name in lookup_keys
                    ],
                ),
            ]:
                feature_matrix = combine(branch_inputs, branch_spec)
                for data_kind in ["raw"] if category_tag == "lex" else ["lr", "hgb"]:
                    model_name = category_tag + "_" + data_kind
                    model_scores = (
                        feature_matrix[:, 0]
                        if data_kind == "raw"
                        else score(
                            feature_matrix,
                            make_model(
                                feature_matrix[training_mask], true_labels[training_mask], data_kind
                            ),
                        )
                    )
                    score_buffer = predictions_list.setdefault(
                        model_name, np.zeros((len(true_labels), 4))
                    )
                    score_buffer[test_mask, 0] = model_scores[test_mask]
                    for model_index, run_mode in enumerate(["f1", "strict", "precision"], 1):
                        score_buffer[test_mask, model_index] = threshold(
                            true_labels[calibration_mask], model_scores[calibration_mask], run_mode
                        )
        for category_tag, data_array in predictions_list.items():
            for model_index, run_mode in enumerate(["f1", "strict", "precision"], 1):
                for metric_record in by(data_frame, data_array[:, 0], data_array[:, model_index]):
                    output_rows.append(
                        dict(model=category_tag, seed=random_seed_value, mode=run_mode, **metric_record)
                    )
        np.savez_compressed(dataset_dir / f"oof-{random_seed_value}.npz", **predictions_list)
    pd.DataFrame(output_rows).to_csv(results_dir / "oof.csv", index=False)


def exclusions():
    from sklearn.model_selection import StratifiedGroupKFold

    from scripts.study_lex import fit, lex_score, matrix

    data_frame = frame("public")
    feature_matrix = matrix("public", "char")
    style_features = load("public", "style")
    true_labels = data_frame.label.values
    source_records = []
    # Исключённое семейство не участвует в обучении.
    for field_name in ["family", "generator"]:
        for model_name in sorted(set(data_frame[field_name]) - {"human"}):
            held_out_rows = data_frame[field_name] == model_name
            possible = ~data_frame.group.isin(data_frame.group[held_out_rows])
            fold_index = pd.read_csv(results_dir / "folds.csv").outer2721.values
            test_mask = (held_out_rows | (true_labels == 0)).values
            model_scores = np.zeros((len(true_labels), 3))
            for row_index in range(3):
                heldout_mask = (fold_index == row_index) & test_mask
                eligible = np.flatnonzero(possible & (fold_index != row_index))
                training_positions, calibration_indices = next(
                    StratifiedGroupKFold(5, shuffle=True, random_state=random_seed).split(
                        eligible, true_labels[eligible], data_frame.group.values[eligible]
                    )
                )
                training_indices, class_counts = (
                    eligible[training_positions],
                    eligible[calibration_indices],
                )
                assert not set(data_frame.group[training_indices]) & set(data_frame.group[heldout_mask])
                raw_scores = lex_score(
                    feature_matrix, fit(feature_matrix[training_indices], true_labels[training_indices])
                )
                predicted_class = (
                    0.6 * raw_scores
                    + 0.4
                    * score(
                        style_features,
                        make_model(
                            style_features[training_indices], true_labels[training_indices], "hgb"
                        ),
                    )
                    / 3
                )
                model_scores[heldout_mask, 0] = predicted_class[heldout_mask]
                model_scores[heldout_mask, 1:] = [
                    threshold(true_labels[class_counts], predicted_class[class_counts], threshold_mode)
                    for threshold_mode in ["f1", "strict"]
                ]
            for model_index, run_mode in enumerate(["f1", "strict"], 1):
                source_records.append(
                    dict(
                        field=field_name,
                        name=model_name,
                        mode=run_mode,
                        **metrics(
                            true_labels[test_mask],
                            model_scores[test_mask, 0],
                            model_scores[test_mask, model_index],
                        ),
                    )
                )
            np.save(dataset_dir / f"exclude-{field_name}-{model_name}.npy", model_scores)
    pd.DataFrame(source_records).to_csv(results_dir / "exclusions.csv", index=False)


if __name__ == "__main__":
    argument_parser = argparse.ArgumentParser()
    argument_parser.add_argument("stage", choices=["dev", "oof", "exclude"])
    argument_parser.add_argument("--extra", nargs="*", default=[])
    arguments = argument_parser.parse_args()
    if arguments.stage == "dev":
        development(arguments.extra)
    elif arguments.stage == "oof":
        oof(all_branches + arguments.extra)
    else:
        exclusions()
