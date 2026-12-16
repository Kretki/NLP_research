import numpy as np
import pandas as pd

from detector.study import view
from detector.torch_model import infer
from scripts.study_data import dataset_dir, domain, manifest_dir, read, results_dir, uid
from scripts.study_features import load
from scripts.study_lex import cross, matrix
from scripts.study_metrics import metrics, threshold
from scripts.study_stack import frame, make_model, score
from scripts.study_train import load_model


def main():
    encoder_model = load_model("E5strong", manifest_dir / "exclusions")
    public_frame = frame("public")
    true_labels = public_frame.label.values
    neural_scores = infer(
        encoder_model,
        encoder_model.tokenize([view(text_item) for text_item in public_frame.text]),
        batch_size=64,
    )
    style_features = load("public", "style")
    character_model = matrix("public", "char")
    word_model = matrix("public", "word")
    training_sites = {
        uid("host:" + domain(sample_record["source_url"]))
        for sample_record in read("data/processed/dataset.jsonl")
    }
    model_family = public_frame.generator.str.contains("DeepSeek|Gemini", case=False).values
    blocked_ids = public_frame.group.isin(public_frame.group[model_family]).values
    training_site_mask = public_frame.group.isin(training_sites).values
    sample_rows = (model_family | (true_labels == 0)) & ~training_site_mask
    fold_table = pd.read_csv(results_dir / "folds.csv")
    output_rows = []
    for random_seed_value in [2721, 9517]:
        model_scores = np.zeros((len(true_labels), 2))
        thresholds_list = np.zeros_like(model_scores)
        for outer_fold in range(3):
            inner_folds = fold_table[f"inner{random_seed_value}_{outer_fold}"].values.copy()
            test_mask = (inner_folds == -1) & sample_rows
            inner_folds[blocked_ids | training_site_mask] = -1
            calibration_mask = inner_folds == -2
            training_mask = inner_folds >= 0
            assert not model_family[training_mask | calibration_mask].any()
            assert not (
                set(public_frame.group[training_mask | calibration_mask])
                & set(public_frame.group[test_mask])
            )
            character_scores, unused_item = cross(character_model, true_labels, inner_folds)
            word_scores, unused_item = cross(word_model, true_labels, inner_folds)
            for row_index, feature_matrix in enumerate(
                [
                    np.c_[style_features, character_scores, word_scores],
                    np.c_[style_features, character_scores, word_scores, neural_scores],
                ]
            ):
                predicted_scores = score(
                    feature_matrix,
                    make_model(feature_matrix[training_mask], true_labels[training_mask], "cat"),
                )
                model_scores[test_mask, row_index] = predicted_scores[test_mask]
                thresholds_list[test_mask, row_index] = threshold(
                    true_labels[calibration_mask], predicted_scores[calibration_mask], "strict"
                )
        for row_index, model_name in enumerate(["lexical_style", "plus_encoder"]):
            for language_code in ["all", "ru", "en"]:
                evaluation_mask = (
                    sample_rows
                    if language_code == "all"
                    else sample_rows & (public_frame.lang == language_code).values
                )
                output_rows.append(
                    dict(
                        model=model_name,
                        seed=random_seed_value,
                        lang=language_code,
                        **metrics(
                            true_labels[evaluation_mask],
                            model_scores[evaluation_mask, row_index],
                            thresholds_list[evaluation_mask, row_index],
                        ),
                    )
                )
        np.savez(
            dataset_dir / f"family_stack_{random_seed_value}.npz",
            score=model_scores,
            cut=thresholds_list,
            test=sample_rows,
        )
    data_frame = pd.DataFrame(output_rows)
    data_frame.to_csv(results_dir / "family_stack.csv", index=False)
    print(
        data_frame.query("lang=='all'")[
            ["model", "seed", "n", "ap", "tpr1", "fp", "fpr", "recall"]
        ].round(4)
    )


if __name__ == "__main__":
    main()
