"""Один опыт с фиксированным начальным состоянием."""

import argparse
import json
import random
import resource
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file
from sklearn.linear_model import LogisticRegression
from torch.nn import functional as F

from detector.data import processed_dir, read, sha
from detector.experiment import get, labels, ordinary, text
from detector.metrics import evaluate, thresholds
from detector.torch_model import Encoder, digest, infer, results_dir, sync

run_config = json.loads(Path("configs/gpu.json").read_text())
training_log = Path("experiments/gpu")
random_seed = run_config["seed"]


def dataset(extended):
    extra_rows = [
        document_record
        for document_record in read(processed_dir / "gpu_pairs.jsonl")
        if document_record["split"] in ("train", "val")
    ]
    training_rows = get("train") + (
        [document_record for document_record in extra_rows if document_record["split"] == "train"]
        if extended
        else []
    )
    validation_checks = {
        "val": ordinary(get("val")),
        "long_val": [
            document_record for document_record in extra_rows if document_record["split"] == "val"
        ],
        "web_dev": get("web_dev"),
    }
    assert not {document_record["source_document_id"] for document_record in training_rows} & {
        document_record["source_document_id"]
        for sample_rows in validation_checks.values()
        for document_record in sample_rows
    }
    return training_rows, validation_checks


def measure(validation_checks, prediction_scores):
    document_rows = sum(validation_checks.values(), [])
    token_offsets = np.cumsum([0] + [len(field_value) for field_value in validation_checks.values()])
    # Опубликованные генерации не участвуют в калибровке.
    keep_mask = np.array(
        [
            document_record["split"] == "val" or not document_record["label"]
            for document_record in document_rows
        ]
    )
    decision_threshold = thresholds(labels(document_rows)[keep_mask], prediction_scores[keep_mask])
    statistics = {
        lookup_key: evaluate(
            sample_rows, prediction_scores[lower_bound:upper_bound], *decision_threshold
        )
        for (lookup_key, sample_rows), lower_bound, upper_bound in zip(
            validation_checks.items(), token_offsets, token_offsets[1:]
        )
    }
    for language_code in ["ru", "en"]:
        selection_mask = np.array(
            [
                document_record["lang"] == language_code and document_record["split"] == "val"
                for document_record in document_rows
            ]
        )
        statistics[language_code] = evaluate(
            [
                document_record
                for document_record, field_name in zip(document_rows, selection_mask)
                if field_name
            ],
            prediction_scores[selection_mask],
            *decision_threshold,
        )
    statistics["objective"] = sum(
        statistics[lookup_key]["ap"] * sample_weight
        for lookup_key, sample_weight in run_config["selection"].items()
    )
    statistics["thresholds"] = decision_threshold
    return statistics


def save_result(
    model_name, file_info, prediction_model, statistics, training_history, prediction_scores
):
    model_weights = results_dir / (model_name + ".safetensors")
    save_file(prediction_model.learned(), model_weights)
    file_info = dict(
        file_info,
        name=model_name,
        recipe=dict(prediction_model.model_recipe),
        metrics=statistics,
        history=training_history,
        params=sum(
            model_parameter.numel()
            for model_parameter in prediction_model.parameters()
            if model_parameter.requires_grad
        ),
        weights_bytes=model_weights.stat().st_size,
        sha256=digest(model_weights),
        peak_mib=torch.cuda.max_memory_allocated() / 2**20,
        peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
        rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    )
    np.save(training_log / (model_name + ".npy"), prediction_scores)
    (training_log / (model_name + ".json")).write_text(json.dumps(file_info, indent=2))
    print(
        model_name,
        {
            field_name: round(statistics[field_name]["ap"], 4)
            for field_name in ("val", "long_val", "web_dev", "ru")
        },
        "objective",
        round(statistics["objective"], 4),
        flush=True,
    )


def frozen(prediction_model, model_name, training_rows, validation_checks, token_ids, file_info):
    file_path = Path("data/cache") / (
        "gpu-"
        + sha(
            json.dumps(prediction_model.model_recipe)
            + file_info["data_sha"]
            + file_info["revision"]
            + digest("detector/torch_model.py")
        )
        + ".npy"
    )
    start_time = time.monotonic()
    file_info["cached"] = file_path.exists()
    if not file_path.exists():
        features = infer(prediction_model, token_ids, return_features=True)
        np.save(file_path, features)
    else:
        features = np.load(file_path)
    file_info["embedding_s"] = time.monotonic() - start_time
    for row_index, sample_pool in enumerate(["mean", "cls"]):
        prediction_model.model_recipe["pool"] = sample_pool
        start_time = time.monotonic()
        logistic_model = LogisticRegression(
            C=30, class_weight="balanced", max_iter=1000, random_state=random_seed
        )
        logistic_model.fit(features[: len(training_rows), row_index], labels(training_rows))
        with torch.no_grad():
            prediction_model.head.weight.copy_(torch.from_numpy(logistic_model.coef_))
            prediction_model.head.bias.copy_(torch.from_numpy(logistic_model.intercept_))
        sync("cuda")
        file_info["fit_s"] = time.monotonic() - start_time
        start_time = time.monotonic()
        prediction_scores = infer(prediction_model, token_ids[len(training_rows) :])
        file_info["score_s"] = time.monotonic() - start_time
        statistics = measure(validation_checks, prediction_scores)
        save_result(
            model_name + "-" + sample_pool,
            file_info,
            prediction_model,
            statistics,
            [],
            prediction_scores,
        )


def tune(prediction_model, model_name, training_rows, validation_checks, token_ids, file_info):
    run_mode = prediction_model.model_recipe["mode"]
    learning_rate = run_config["lora_lr" if run_mode == "lora" else "lr"]
    batch_size = run_config["batch"]
    accumulation_steps = run_config["accumulation"]
    epoch_count = run_config["epochs"]
    training_steps = epoch_count * (
        (len(training_rows) + batch_size * accumulation_steps - 1) // (batch_size * accumulation_steps)
    )
    optimizer = torch.optim.AdamW(
        [
            dict(
                params=[
                    model_parameter
                    for model_parameter in prediction_model.body.parameters()
                    if model_parameter.requires_grad
                ],
                lr=learning_rate,
            ),
            dict(params=prediction_model.head.parameters(), lr=run_config["head_lr"]),
        ],
        weight_decay=0.01,
        fused=True,
    )
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda document_text: (
            min(1, (document_text + 1) / max(1, int(0.1 * training_steps)))
            * max(0.1, 1 - document_text / training_steps)
        ),
    )
    true_labels = labels(training_rows)
    class_weights = torch.tensor(
        len(true_labels) / (2 * np.bincount(true_labels)), device="cuda", dtype=torch.float32
    )
    true_labels = torch.tensor(true_labels, device="cuda")
    random_generator = random.Random(random_seed)
    document_ids = list(range(len(training_rows)))
    training_history = []
    best_result = -1
    fitted_model = scored_rows = 0
    for epoch_index in range(1, epoch_count + 1):
        start_time = time.monotonic()
        prediction_model.train()
        random_generator.shuffle(document_ids)
        loss_sum = torch.zeros((), device="cuda")
        for batch_start in range(0, len(document_ids), batch_size * accumulation_steps):
            optimizer.zero_grad(set_to_none=True)
            document_group = document_ids[batch_start : batch_start + batch_size * accumulation_steps]
            for batch_offset in range(0, len(document_group), batch_size):
                text_chunk = document_group[batch_offset : batch_offset + batch_size]
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    batch_logits = prediction_model(
                        [token_ids[field_name] for field_name in text_chunk]
                    )
                    training_loss = F.binary_cross_entropy_with_logits(
                        batch_logits,
                        true_labels[text_chunk].float(),
                        weight=class_weights[true_labels[text_chunk]],
                        reduction="sum",
                    )
                loss_sum += training_loss.detach()
                (training_loss / len(document_group)).backward()
            torch.nn.utils.clip_grad_norm_(prediction_model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            schedule.step()
        sync("cuda")
        fitted_model += time.monotonic() - start_time
        start_time = time.monotonic()
        prediction_scores = infer(prediction_model, token_ids[len(training_rows) :])
        scored_rows += time.monotonic() - start_time
        statistics = measure(validation_checks, prediction_scores)
        training_history.append(
            dict(
                epoch=epoch_index,
                loss=loss_sum.item() / len(document_ids),
                metrics=statistics,
                fit_s=fitted_model,
                score_s=scored_rows,
            )
        )
        print(
            model_name,
            epoch_index,
            round(training_history[-1]["loss"], 4),
            round(statistics["objective"], 4),
            round(fitted_model, 2),
            flush=True,
        )
        if statistics["objective"] > best_result:
            best_result = statistics["objective"]
            best_epoch = epoch_index
            best_scores = prediction_scores
            best_stats = statistics
            best_state = prediction_model.learned()
        if epoch_index - best_epoch >= run_config["patience"]:
            break
    prediction_model.load_state_dict(best_state, strict=False)
    file_info.update(
        fit_s=fitted_model, score_s=scored_rows / len(training_history), best_epoch=best_epoch
    )
    save_result(model_name, file_info, prediction_model, best_stats, training_history, best_scores)


def main():
    argument_parser = argparse.ArgumentParser()
    argument_parser.add_argument("base", choices=run_config["encoders"])
    argument_parser.add_argument("mode", choices=["frozen", "partial", "full", "lora"])
    argument_parser.add_argument("--original", action="store_true")
    argument_parser.add_argument("--no-prefix", action="store_true")
    argument_parser.add_argument(
        "--windows", type=int, default=run_config["windows"], choices=[1, 2, 3]
    )
    arguments = argument_parser.parse_args()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Для этой серии требуется CUDA с поддержкой BF16.")
    torch.manual_seed(random_seed)
    np.random.seed(random_seed)
    random.seed(random_seed)
    torch.cuda.reset_peak_memory_stats()
    training_rows, validation_checks = dataset(not arguments.original)
    document_rows = training_rows + sum(validation_checks.values(), [])
    model_recipe = dict(
        base=arguments.base,
        mode=arguments.mode,
        pool="mean",
        tokens=run_config["tokens"],
        windows=arguments.windows,
        prefix="query: " if "e5" in arguments.base and not arguments.no_prefix else "",
    )
    model_name = (
        arguments.base
        + "-"
        + arguments.mode
        + ("-orig" if arguments.original else "")
        + ("-raw" if arguments.no_prefix else "")
        + (f"-w{arguments.windows}" if arguments.windows != 3 else "")
    )
    if (results_dir / "selected.json").exists() and json.loads(
        (results_dir / "selected.json").read_text()
    )["name"] in [
        model_name,
        model_name + "-mean",
        model_name + "-cls",
    ]:
        raise RuntimeError(
            "Веса защищены от перезаписи. Повторное обучение возможно в отдельной копии проекта."
        )
    start_time = time.monotonic()
    prediction_model = Encoder(model_recipe).cuda()
    sync("cuda")
    loading_seconds = time.monotonic() - start_time
    start_time = time.monotonic()
    token_ids = prediction_model.tokenize(text(document_rows))
    token_seconds = time.monotonic() - start_time
    file_info = dict(
        hardware=torch.cuda.get_device_name(),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        revision=run_config["encoders"][arguments.base],
        config=run_config,
        load_s=loading_seconds,
        token_s=token_seconds,
        n_train=len(training_rows),
        data_sha=sha(
            json.dumps(
                [
                    (document_record["id"], document_record["text_hash"], document_record["label"])
                    for document_record in document_rows
                ]
            )
        ),
        token_count=sum(len(window_tokens) for document in token_ids for window_tokens in document),
        train_tokens=sum(
            len(window_tokens)
            for document in token_ids[: len(training_rows)]
            for window_tokens in document
        ),
        training="original" if arguments.original else "extended",
        seed=random_seed,
        train_precision="BF16 autocast" if arguments.mode != "frozen" else "FP32 encoder / CPU LR",
        eval_precision="FP32",
    )
    (frozen if arguments.mode == "frozen" else tune)(
        prediction_model, model_name, training_rows, validation_checks, token_ids, file_info
    )


if __name__ == "__main__":
    main()
