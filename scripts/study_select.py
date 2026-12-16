"""Выбор на валидации и отдельная калибровка."""

import json
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from detector.fusion import cat_score, combine
from scripts.study_data import dataset_dir, digest, manifest_dir, results_dir
from scripts.study_metrics import by, metrics, threshold
from scripts.study_stack import all_branches, lexical_cache, make_model, mask_weights, mixed_data, valid


def numeric(catboost_model):
    with tempfile.TemporaryDirectory() as root_dir:
        file_path = Path(root_dir) / "cat.json"
        catboost_model.save_model(str(file_path), format="json")
        file_info = json.loads(file_path.read_text())
    scale_factor, model_bias = file_info["scale_and_bias"]
    tree_parameters = file_info["oblivious_trees"]
    tree_depth = [len(tree_definition["splits"] or []) for tree_definition in tree_parameters]
    window_width = max(tree_depth)
    column_name = np.zeros((len(tree_depth), window_width), int)
    split_threshold = column_name.astype(np.float32)
    leaf_values = np.zeros((len(tree_depth), 2**window_width))
    for tree_index, tree_definition in enumerate(tree_parameters):
        leaf_values[tree_index, : 2 ** tree_depth[tree_index]] = tree_definition["leaf_values"]
        for split_index, split_name in enumerate(tree_definition["splits"] or []):
            assert split_name["split_type"] == "FloatFeature"
            column_name[tree_index, split_index] = split_name["float_feature_index"]
            split_threshold[tree_index, split_index] = split_name["border"]
    return dict(
        col=column_name,
        border=split_threshold,
        depth=np.array(tree_depth),
        leaves=leaf_values,
        bias=model_bias[0],
        scale=scale_factor,
    )


def mil(lookup_keys):
    return [
        field_name + "_mil" if field_name in ["control", "partial", "rank"] else field_name
        for field_name in lookup_keys
    ]


def basekeys(branch_spec):
    return [field_name.removesuffix("_mil") for field_name in branch_spec]


def catfit(feature_matrix, true_labels, sample_weights):
    fitted_model = make_model(feature_matrix, true_labels, "cat", sample_weights)
    model_state = numeric(fitted_model)
    assert np.allclose(
        fitted_model.predict(feature_matrix[:400], prediction_type="RawFormulaVal"),
        cat_score(feature_matrix[:400], model_state),
        atol=1e-6,
    )
    return model_state


def candidates(extra_data):
    lookup_keys = all_branches + ["frida"] + extra_data
    combined_frame, branch_inputs = mixed_data(lookup_keys)
    training_mask, sample_weights = mask_weights(combined_frame, "fit", 1.0)
    validation_mask = valid(combined_frame) & combined_frame.part.eq("dev").values
    true_labels = combined_frame.label.values
    model_configs = {
        "full": all_branches,
        "mil": mil(all_branches),
        "frida": mil(all_branches + ["frida"]),
        "swap": mil([branch_name for branch_name in all_branches if branch_name != "ruai"] + ["frida"]),
        "small": ["partial_mil", "style", "char", "word", "frida", "voi"],
        "independent": ["partial_mil", "rank_mil", "control_mil", "style", "char", "word"],
    }
    if extra_data:
        model_configs.update(
            {branch_name: mil(all_branches + ["frida", branch_name]) for branch_name in extra_data}
        )
        model_configs["all"] = mil(lookup_keys)
        model_configs["external_free"] = mil(
            ["partial", "rank", "control", "style", "char", "word"] + extra_data
        )
        for branch_name in extra_data:
            model_configs["compact_" + branch_name] = [
                "partial_mil",
                "style",
                "char",
                "word",
                "frida",
                "voi",
                "ruai",
                branch_name,
            ]
            model_configs["lean_" + branch_name] = [
                "style",
                "char",
                "word",
                "frida",
                "voi",
                "ruai",
                branch_name,
            ]
            model_configs["single_" + branch_name] = [
                "style",
                "char",
                "word",
                "voi",
                "ruai",
                branch_name,
            ]
    output_rows = []
    prediction_scores = {}
    for candidate_name, branch_spec in model_configs.items():
        start_time = time.monotonic()
        feature_matrix = combine(branch_inputs, branch_spec)
        model_state = catfit(
            feature_matrix[training_mask], true_labels[training_mask], sample_weights[training_mask]
        )
        model_scores = cat_score(feature_matrix, model_state)
        prediction_scores[candidate_name] = model_scores
        archive_scores = model_scores[validation_mask & combined_frame.source.eq("archive").values]
        # Порог определяется на валидации.
        score_cutoff = threshold(np.zeros(len(archive_scores)), archive_scores, "strict")
        for metric_record in by(combined_frame[validation_mask], model_scores, score_cutoff):
            output_rows.append(
                dict(
                    model=candidate_name,
                    branches=",".join(branch_spec),
                    seconds=time.monotonic() - start_time,
                    **metric_record,
                )
            )
        print(candidate_name, round(time.monotonic() - start_time, 2), flush=True)
    pd.DataFrame(output_rows).to_csv(results_dir / "candidates.csv", index=False)
    np.savez_compressed(dataset_dir / "candidate_scores.npz", **prediction_scores)


def choose(model_name):
    data_frame = pd.read_csv(results_dir / "candidates.csv")
    branch_spec = data_frame[data_frame.model == model_name].iloc[0].branches.split(",")
    model_config = dict(
        spec=branch_spec,
        model=model_name,
        mix=1.0,
        meta="cat",
        seed=47291,
        calibration="separate, strict-max-source",
        selection=digest(results_dir / "candidates.csv"),
    )
    config_file = Path("configs/ensemble.json")
    if config_file.exists() and json.loads(config_file.read_text())["spec"] != branch_spec:
        raise ValueError(
            "Выбор модели уже зафиксирован. Повторный отбор по тестовым результатам запрещён."
        )
    config_file.write_text(json.dumps(model_config, indent=2) + "\n")


def calibrate(data_frame, model_scores, write_results=True):
    from scipy.optimize import minimize_scalar
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression

    calibration_rows = (data_frame.part == "cal").values & valid(data_frame)
    true_labels = data_frame.label.values
    table_rows = []
    thresholds_list = {}
    for data_source in ["public", "archive", "external", "combined"]:
        selected_indices = calibration_rows.copy()
        if data_source in ["public", "archive"]:
            selected_indices &= data_frame.source.eq(data_source).values
        if data_source == "external":
            selected_indices &= ~data_frame.source.isin(["public", "archive"]).values
        for language_route in ["global", "ru", "en", "other"]:
            subset_rows = (
                selected_indices
                if language_route == "global"
                else selected_indices & data_frame.route.eq(language_route).values
            )
            if (subset_rows & (true_labels == 0)).sum() < 100:
                continue
            for run_mode in (
                ["strict", "np", "f1", "precision"]
                if true_labels[subset_rows].sum()
                else ["strict", "np"]
            ):
                score_threshold = threshold(
                    true_labels[subset_rows], model_scores[subset_rows], run_mode
                )
                thresholds_list[data_source, language_route, run_mode] = score_threshold
                table_rows.append(
                    dict(
                        cal_source=data_source,
                        route=language_route,
                        mode=run_mode,
                        cut=score_threshold,
                        **metrics(true_labels[subset_rows], model_scores[subset_rows], score_threshold),
                    )
                )
    if write_results:
        pd.DataFrame(table_rows).to_csv(results_dir / "thresholds.csv", index=False)
    decision_rules = {
        field_name: thresholds_list["public", "global", field_name]
        for field_name in ["f1", "precision", "strict"]
    }
    for language_route in ["ru", "en"]:
        decision_rules[language_route] = max(
            [
                thresholds_list["public", "global", "strict"],
                thresholds_list["archive", language_route, "np"],
            ]
            + [
                thresholds_list[calibration_source, language_route, "strict"]
                for calibration_source in ["public", "external"]
                if (calibration_source, language_route, "strict") in thresholds_list
            ]
        )
    decision_rules["other"] = max(decision_rules["en"], decision_rules["ru"])
    public_rows = calibration_rows & data_frame.source.eq("public").values
    calibration_scores = model_scores[public_rows]
    calibration_labels = true_labels[public_rows]
    learning_rate = LogisticRegression().fit(calibration_scores[:, None], calibration_labels)
    isotonic_model = IsotonicRegression(out_of_bounds="clip").fit(
        calibration_scores, calibration_labels
    )
    temporary_path = minimize_scalar(
        lambda temperature: (
            np.logaddexp(0, calibration_scores / temperature).mean()
            - np.mean(calibration_scores * calibration_labels / temperature)
        ),
        bounds=(0.1, 10),
        method="bounded",
    ).x
    decision_rules.update(
        platt=[float(learning_rate.coef_[0, 0]), float(learning_rate.intercept_[0])],
        temperature=float(temporary_path),
        isotonic=[isotonic_model.X_thresholds_.tolist(), isotonic_model.y_thresholds_.tolist()],
    )
    return decision_rules


def freeze():
    file_path = Path("configs/ensemble.json")
    model_config = json.loads(file_path.read_text())
    branch_spec = model_config["spec"]
    lookup_keys = basekeys(branch_spec)
    combined_frame, branch_inputs = mixed_data(lookup_keys, "all")
    training_mask, sample_weights = mask_weights(combined_frame, "all", model_config["mix"])
    feature_matrix = combine(branch_inputs, branch_spec)
    model_state = catfit(
        feature_matrix[training_mask],
        combined_frame.label.values[training_mask],
        sample_weights[training_mask],
    )
    model_scores = cat_score(feature_matrix, model_state)
    target_value = manifest_dir / "ensemble"
    target_value.mkdir(exist_ok=True)
    np.savez_compressed(target_value / "trees.npz", **model_state)
    model_config.update(
        rules=calibrate(combined_frame, model_scores),
        train_docs=int(training_mask.sum()),
        train_groups=combined_frame[training_mask].group.nunique(),
        calibration_docs=int(((combined_frame.part == "cal") & valid(combined_frame)).sum()),
    )
    file_paths = [target_value / "trees.npz"]
    for branch_name in lookup_keys:
        if branch_name in ["char", "word"]:
            with np.load(lexical_cache / f"{branch_name}-all.npz") as lexical_weights:
                np.savez_compressed(
                    target_value / f"{branch_name}.npz",
                    **{
                        parameter_name: lexical_weights[parameter_name]
                        for parameter_name in ["idf", "coef", "bias"]
                    },
                )
            file_paths.append(target_value / f"{branch_name}.npz")
        elif branch_name in ["partial", "control", "rank"] or branch_name.startswith("E"):
            from scripts.study_features import base_models

            file_paths.append(
                Path("models/gpu") / (base_models[branch_name] + ".safetensors")
                if branch_name in base_models
                else manifest_dir / (branch_name + ".safetensors")
            )
            base_model = Path("models/base/mmBERT-small")
            file_paths += list(base_model.glob("*.json"))
            if branch_name in ["partial", "E5"]:
                file_paths.append(base_model / "pytorch_model.bin")
        elif branch_name != "style":
            file_paths += list((dataset_dir / branch_name).glob("*.json")) + [
                dataset_dir / branch_name / "model.safetensors"
            ]
    model_config["files"] = {
        str(asset_path): digest(asset_path) for asset_path in sorted(set(file_paths))
    }
    (target_value / "manifest.json").write_text(json.dumps(model_config, indent=2) + "\n")
    print(
        model_config["spec"],
        model_config["train_docs"],
        {
            branch_name: field_value
            for branch_name, field_value in model_config["rules"].items()
            if branch_name != "isotonic"
        },
    )
    (results_dir / "frozen.json").write_text(
        json.dumps(
            dict(
                manifest=digest(target_value / "manifest.json"),
                selection=model_config["selection"],
                train=model_config["train_docs"],
                groups=model_config["train_groups"],
                cal=model_config["calibration_docs"],
                bytes=sum(asset_path.stat().st_size for asset_path in set(file_paths)),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    import sys

    if sys.argv[1] == "dev":
        candidates(sys.argv[2:])
    if sys.argv[1] == "choose":
        choose(sys.argv[2])
    if sys.argv[1] == "freeze":
        freeze()
