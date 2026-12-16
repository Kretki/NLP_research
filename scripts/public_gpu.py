import gc
import json
import time
from pathlib import Path

import joblib
import numpy as np
import torch

from detector.classic import Style, bounded
from detector.inference import adjust
from detector.neural import LastBlock, base_language_model, batch, load, qwen_instruct_model, tokenize
from detector.torch_model import Encoder, digest, infer, results_dir
from scripts.freeze_gpu import all_trials
from scripts.public_methods import cut, emit, inputs, output_dir


@torch.inference_mode()
def judge(data_frame):
    tokenizer, language_model = load(qwen_instruct_model)
    language_model.cuda()
    class_labels = [
        tokenizer.encode(class_symbol, add_special_tokens=False) for class_symbol in ("0", "1")
    ]
    assert all(len(padded_tokens) == 1 for padded_tokens in class_labels)
    token_sequences = tokenize(tokenizer, data_frame.text.tolist(), True)
    prediction_scores = []
    for batch_start in range(0, len(token_sequences), 32):
        padded_tokens, unused_item, token_lengths = batch(
            token_sequences[batch_start : batch_start + 32]
        )
        hidden_states = language_model.model(padded_tokens.cuda(), use_cache=False).last_hidden_state
        label_scores = (
            hidden_states[torch.arange(len(padded_tokens)), token_lengths - 1]
            @ language_model.lm_head.weight[[label_token[0] for label_token in class_labels]].T
        )
        prediction_scores.extend((label_scores[:, 1] - label_scores[:, 0]).cpu().tolist())
    emit(data_frame, "judge", prediction_scores, cut("judge"))


def run_encoders(data_frame):
    from collections import defaultdict

    document_groups = defaultdict(list)
    for encoder_trial in all_trials():
        encoder_recipe = encoder_trial["recipe"]
        lookup_key = (
            (encoder_recipe["base"], encoder_recipe["prefix"])
            if encoder_recipe["mode"] == "frozen"
            else (encoder_trial["name"],)
        )
        document_groups[lookup_key].append(encoder_trial)
    document_texts = data_frame.text.tolist()
    for category_tag in ["bce", "rank"]:
        model_config = json.loads(Path(f"experiments/detector/{category_tag}.json").read_text())["cfg"]
        document_groups[(model_config["name"],)] = [model_config]
    for lookup_key in sorted(
        document_groups, key=lambda field_name: (len(field_name) == 1, field_name[0])
    ):
        trial_results = document_groups[lookup_key]
        if all(
            (output_dir / (trial_record["name"] + ".json")).exists() for trial_record in trial_results
        ):
            continue
        start_time = time.monotonic()
        prediction_model = Encoder(trial_results[0]["recipe"], restoring=True)
        documents = prediction_model.tokenize(document_texts)
        features = None
        for trial_record in trial_results:
            model_name = trial_record["name"]
            file_path = results_dir / (model_name + ".safetensors")
            assert digest(file_path) == (
                trial_record["sha256"]
                if "sha256" in trial_record
                else trial_record["files"][str(file_path.relative_to(Path.cwd()))]
            )
            prediction_model.restore(file_path)
            prediction_model.cuda().eval()
            if trial_record["recipe"]["mode"] == "frozen":
                if features is None:
                    features = infer(prediction_model, documents, batch_size=32, return_features=True)
                with torch.inference_mode():
                    prediction_scores = (
                        prediction_model.head(
                            torch.tensor(
                                features[:, int(trial_record["recipe"]["pool"] == "cls")],
                                device="cuda",
                                dtype=torch.float32,
                            )
                        )
                        .flatten()
                        .cpu()
                        .numpy()
                    )
            else:
                prediction_scores = infer(prediction_model, documents, batch_size=32)
            if "calibration" in trial_record:
                emit(
                    data_frame,
                    model_name,
                    adjust(document_texts, prediction_scores, trial_record["calibration"]),
                    1.0,
                )
            else:
                emit(
                    data_frame, model_name, prediction_scores, trial_record["metrics"]["thresholds"][0]
                )
        del prediction_model
        gc.collect()
        torch.cuda.empty_cache()
        print("encoder", lookup_key, round(time.monotonic() - start_time, 1), flush=True)


@torch.inference_mode()
def likelihood(data_frame):
    from detector.neural import statistics

    tokenizer, language_model = load(base_language_model)
    last_block = LastBlock(language_model)
    # Контрольная модель остаётся без изменений.
    import copy

    classification_head = copy.deepcopy(last_block)
    classification_head.load_state_dict(torch.load("models/last_block.pt", weights_only=True))
    classification_head.eval()
    language_model.cuda()
    input_data = tokenize(tokenizer, data_frame.text.tolist())
    features = {feature_name: [] for feature_name in ("last", "mean", "middle", "partial", "prob")}
    start_time = time.monotonic()
    for batch_start in range(0, len(input_data), 16):
        padded_tokens, selection_mask, token_lengths = [
            batch_tensor.cuda() for batch_tensor in batch(input_data[batch_start : batch_start + 16])
        ]
        model_output = language_model.model(padded_tokens, use_cache=False, output_hidden_states=True)
        hidden_states = model_output.last_hidden_state
        features["last"].append(
            hidden_states[torch.arange(len(token_lengths)), token_lengths - 1].cpu().numpy()
        )
        for feature_name, layer_values in [
            ("mean", hidden_states),
            ("middle", model_output.hidden_states[12]),
        ]:
            features[feature_name].append(
                ((layer_values * selection_mask[:, :, None]).sum(1) / token_lengths[:, None])
                .cpu()
                .numpy()
            )
        features["partial"].append(
            classification_head(
                [
                    layer_values[: int(column_index)]
                    for layer_values, column_index in zip(
                        model_output.hidden_states[-2].half().cpu(), token_lengths.tolist()
                    )
                ]
            ).numpy()
        )
        features["prob"].append(
            statistics(language_model.lm_head, hidden_states, padded_tokens, selection_mask)
            .cpu()
            .numpy()
        )
        if batch_start % 512 == 0:
            print("causal", batch_start, round(time.monotonic() - start_time, 1), flush=True)
    for feature_name, feature_values in features.items():
        layer_values = np.concatenate(feature_values)
        emit(
            data_frame,
            feature_name,
            layer_values
            if feature_name == "partial"
            else joblib.load("models/" + feature_name + ".joblib").decision_function(layer_values),
            cut(feature_name),
        )
    combined_features = np.hstack(
        (
            np.concatenate(features["prob"]),
            Style("lexical").transform(bounded(data_frame.text.tolist())),
        )
    )
    emit(
        data_frame,
        "prob_style",
        joblib.load("models/prob_style.joblib").decision_function(combined_features),
        cut("prob_style"),
    )


def gpu(data_frame):
    assert torch.cuda.is_available()
    if not (output_dir / "judge.json").exists():
        judge(data_frame)
    run_encoders(data_frame)
    if not (output_dir / "prob_style.json").exists():
        likelihood(data_frame)


if __name__ == "__main__":
    gpu(inputs())
