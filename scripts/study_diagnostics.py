"""Перенос между корпусами и вероятностные признаки."""

import sys
import time

import numpy as np
import pandas as pd

from detector.study import view
from scripts.study_data import dataset_dir, random_seed, results_dir
from scripts.study_features import load
from scripts.study_metrics import metrics, threshold
from scripts.study_stack import frame, make_model, score, valid


def sources():
    data_frame = frame("tune")
    style_matrix = load("tune", "style")
    true_labels = data_frame.label.values
    output_rows = []
    for field_name in ["source", "kind", "genre", "lang"]:
        for source_name in sorted(set(data_frame[field_name])):
            if field_name == "kind" and source_name in ["original", "human", "LP", "DP", "update"]:
                continue
            document_groups = data_frame.group[data_frame[field_name] == source_name]
            training_mask = (
                valid(data_frame)
                & data_frame.part.eq("stack").values
                & ~data_frame.group.isin(document_groups).values
            )
            evaluation_mask = (
                valid(data_frame)
                & data_frame.part.eq("dev").values
                & data_frame.group.isin(document_groups).values
            )
            if field_name == "kind":
                evaluation_mask &= (data_frame.kind.eq(source_name) | (data_frame.label == 0)).values
            calibration_rows = (
                valid(data_frame)
                & data_frame.part.eq("cal").values
                & ~data_frame.group.isin(document_groups).values
            )
            if (
                min(training_mask.sum(), calibration_rows.sum(), evaluation_mask.sum()) < 100
                or len(np.unique(true_labels[evaluation_mask])) < 2
            ):
                continue
            model_scores = score(
                style_matrix, make_model(style_matrix[training_mask], true_labels[training_mask], "hgb")
            )
            for run_mode in ["strict", "f1"]:
                output_rows.append(
                    dict(
                        excluded=field_name,
                        name=source_name,
                        mode=run_mode,
                        train=training_mask.sum(),
                        **metrics(
                            true_labels[evaluation_mask],
                            model_scores[evaluation_mask],
                            threshold(
                                true_labels[calibration_rows], model_scores[calibration_rows], run_mode
                            ),
                        ),
                    )
                )
    pd.DataFrame(output_rows).to_csv(results_dir / "transfer_style.csv", index=False)


def probabilities():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    data_frame = frame("public")
    sampled_frame = pd.concat(
        [
            data_frame[data_frame.part == split_name].sample(n=sample_size, random_state=random_seed)
            for split_name, sample_size in [("fit", 720), ("dev", 480)]
        ]
    )
    tokenized_inputs = None
    data_array = []
    timings_list = []
    for model_name in ["Qwen2.5-0.5B", "Qwen2.5-0.5B-Instruct"]:
        file_path = "models/base/" + model_name
        tokenizer = AutoTokenizer.from_pretrained(file_path, local_files_only=True)
        if tokenized_inputs is None:
            tokenized_inputs = tokenizer(
                [view(document_text) for document_text in sampled_frame.text],
                truncation=True,
                max_length=97,
                padding=True,
                return_tensors="pt",
            )
            vocabulary = tokenizer.get_vocab()
        assert vocabulary == tokenizer.get_vocab()
        language_model = (
            AutoModelForCausalLM.from_pretrained(
                file_path,
                local_files_only=True,
                dtype=torch.bfloat16,
                use_kernels=False,
                use_safetensors=True,
            )
            .eval()
            .cuda()
        )
        started_at = time.monotonic()
        features = []
        with torch.no_grad():
            for batch_start in range(0, len(sampled_frame), 6):
                batch_token_ids = tokenized_inputs.input_ids[batch_start : batch_start + 6].cuda()
                attention_mask = (
                    tokenized_inputs.attention_mask[batch_start : batch_start + 6, 1:].bool().cuda()
                )
                token_logits = language_model(
                    input_ids=batch_token_ids[:, :-1], use_cache=False
                ).logits.float()
                log_likelihood = token_logits.log_softmax(-1)
                observed_log_probs = log_likelihood.gather(-1, batch_token_ids[:, 1:, None]).squeeze(-1)
                token_rank = (log_likelihood > observed_log_probs[:, :, None]).sum(-1)
                token_entropy = -(log_likelihood.exp() * log_likelihood).sum(-1)
                token_features = torch.stack(
                    [
                        observed_log_probs,
                        token_rank.float().log1p(),
                        (token_rank < 10).float(),
                        token_entropy,
                        log_likelihood.amax(-1),
                        observed_log_probs + token_entropy,
                    ],
                    -1,
                )
                for feature_values, keep_mask in zip(
                    token_features.cpu().numpy(), attention_mask.cpu().numpy()
                ):
                    filtered_features = (
                        feature_values[keep_mask] if keep_mask.any() else np.zeros((1, 6))
                    )
                    features.append(
                        np.r_[
                            filtered_features.mean(0),
                            filtered_features.std(0),
                            np.quantile(filtered_features, [0.1, 0.5, 0.9], axis=0).ravel(),
                            np.exp(-filtered_features[:, 0].mean()),
                        ]
                    )
                del token_logits, log_likelihood
        timings_list.append(time.monotonic() - started_at)
        data_array.append(np.asarray(features))
        print(model_name, timings_list[-1], flush=True)
        del language_model
    feature_matrix = np.hstack([*data_array, data_array[0] - data_array[1]])
    encoder_model = np.hstack(
        [
            load("public", field_name)[sampled_frame.index, :1]
            for field_name in ["partial", "rank", "control", "ruai", "voi"]
        ]
    )
    training_mask = sampled_frame.part.eq("fit").values
    true_labels = sampled_frame.label.values
    document_rows = []
    for model_name, feature_values in [
        ("base", data_array[0]),
        ("ratio", feature_matrix),
        ("encoder", encoder_model),
        ("combined", np.hstack([feature_matrix, encoder_model])),
    ]:
        model_scores = score(
            feature_values, make_model(feature_values[training_mask], true_labels[training_mask], "lr")
        )
        document_rows.append(
            dict(
                name=model_name,
                base_s=timings_list[0],
                instruct_s=timings_list[1],
                **metrics(true_labels[~training_mask], model_scores[~training_mask]),
            )
        )
    pd.DataFrame(document_rows).to_csv(results_dir / "likelihood.csv", index=False)
    np.savez_compressed(
        dataset_dir / "likelihood.npz", features=feature_matrix, idx=sampled_frame.index
    )


if __name__ == "__main__":
    for job_name in sys.argv[1:]:
        dict(sources=sources, probabilities=probabilities)[job_name]()
