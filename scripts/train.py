"""Обучение mmBERT на переписываниях."""

import csv
import gc
import json
import random
import resource
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file
from torch.nn import functional as F

from detector.data import read, sha
from detector.inference import adjust, config_path
from detector.metrics import evaluate
from detector.torch_model import Encoder, digest, infer, project_root, results_dir
from scripts.calibration import calibrate, cutoff
from scripts.corpus import dataset_dir, training_config
from scripts.train_gpu import dataset

training_log = Path("experiments/detector")
prior_config = json.loads(
    (
        (results_dir / "selected.json") if (results_dir / "selected.json").exists() else config_path
    ).read_text()
)


def data():
    training_rows, validation_checks = dataset(True)
    document_rows = list(read(dataset_dir / "train.jsonl"))
    assert not any(sample_record["split"].startswith("test") for sample_record in document_rows)
    training_rows += [
        sample_record for sample_record in document_rows if sample_record["split"] == "train"
    ]
    for language_code in ("en", "ru"):
        validation_checks[language_code + "_dev"] = [
            sample_record
            for sample_record in document_rows
            if sample_record["split"] == "dev" and sample_record["lang"] == language_code
        ]
    calibration_rows = [
        sample_record
        for sample_record in document_rows
        if sample_record["split"] in ("cal", "cal_human")
    ]
    used_ids = set()
    for data_partition in [training_rows, sum(validation_checks.values(), []), calibration_rows]:
        document_groups = {sample_record["source_document_id"] for sample_record in data_partition}
        assert not used_ids & document_groups
        used_ids.update(document_groups)
    return training_rows, validation_checks, calibration_rows


def fit_epoch(
    prediction_model,
    token_ids,
    true_labels,
    document_pairs,
    optimizer,
    schedule,
    random_generator,
    token_rank,
):
    prediction_model.train()
    sort_order = list(range(len(document_pairs)))
    random_generator.shuffle(sort_order)
    total_count = torch.zeros((), device="cuda")
    for start_offset in range(0, len(sort_order), training_config["batch"] // 2):
        optimizer.zero_grad(set_to_none=True)
        text_chunk = sort_order[start_offset : start_offset + training_config["batch"] // 2]
        for batch_offset in range(0, len(text_chunk), 8):
            row_indices = [
                document_index
                for row_index in text_chunk[batch_offset : batch_offset + 8]
                for document_index in document_pairs[row_index]
            ]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                batch_logits = prediction_model(
                    [token_ids[document_index] for document_index in row_indices]
                )
                training_loss = F.binary_cross_entropy_with_logits(
                    batch_logits, true_labels[row_indices]
                )
                if token_rank:
                    training_loss += (
                        training_config["rank_weight"]
                        * F.softplus(batch_logits[::2] - batch_logits[1::2]).mean()
                    )
            total_count += training_loss.detach() * (len(row_indices) // 2)
            (training_loss * (len(row_indices) / (2 * len(text_chunk)))).backward()
        torch.nn.utils.clip_grad_norm_(prediction_model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        schedule.step()
    return total_count.item() / len(sort_order)


def assess(validation_checks, prediction_scores, decision_threshold=0.0, low_threshold=0.0):
    start_offset = 0
    statistics = {}
    for lookup_key, sample_rows in validation_checks.items():
        statistics[lookup_key] = evaluate(
            sample_rows,
            prediction_scores[start_offset : start_offset + len(sample_rows)],
            decision_threshold,
            low_threshold,
        )
        start_offset += len(sample_rows)
    assert start_offset == len(prediction_scores)
    return statistics, sum(
        statistics[field_name]["ap"] * metric_weight
        for field_name, metric_weight in training_config["weights"].items()
    )


def trial(category_tag, training_rows, validation_checks, calibration_rows):
    torch.cuda.reset_peak_memory_stats()
    start_time = time.monotonic()
    torch.manual_seed(training_config["seed"])
    random_generator = random.Random(training_config["seed"])
    reference = category_tag == "reference"
    model_recipe = dict(prior_config["recipe"], windows=3 if category_tag == "rank3" else 2)
    model_name = (
        prior_config["name"]
        if reference
        else ("detector" if category_tag == "rank3" else "paired-" + category_tag)
    )
    file_path = results_dir / (model_name + ".safetensors")
    prediction_model = Encoder(model_recipe, restoring=reference)
    if reference:
        prediction_model.restore(file_path)
    prediction_model.cuda()
    load_seconds = time.monotonic() - start_time
    validation_rows = sum(validation_checks.values(), [])
    batch_start_time = time.monotonic()
    token_ids, validation_tokens, calibration_tokens = [
        prediction_model.tokenize([document_record["text"] for document_record in data_partition])
        for data_partition in (training_rows, validation_rows, calibration_rows)
    ]
    tokenization_start = time.monotonic() - batch_start_time
    records_by_id = {
        document_record["id"]: row_index
        for row_index, document_record in enumerate(training_rows)
        if not document_record["label"]
    }
    document_pairs = [
        (records_by_id[document_record["source_document_id"]], row_index)
        for row_index, document_record in enumerate(training_rows)
        if document_record["label"]
    ]
    true_labels = torch.tensor(
        [document_record["label"] for document_record in training_rows],
        device="cuda",
        dtype=torch.float32,
    )
    assert len(
        set(document_index for document_pair in document_pairs for document_index in document_pair)
    ) == len(training_rows)
    optimizer = torch.optim.AdamW(
        [
            dict(params=prediction_model.body.parameters(), lr=training_config["learning_rate"]),
            dict(params=prediction_model.head.parameters(), lr=training_config["head_lr"]),
        ],
        weight_decay=0.01,
        fused=True,
    )
    training_steps = training_config["epochs"] * (
        (2 * len(document_pairs) + training_config["batch"] - 1) // training_config["batch"]
    )
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda document_text: (
            min(1, (document_text + 1) / max(1, int(0.1 * training_steps)))
            * max(0.1, 1 - document_text / training_steps)
        ),
    )
    training_history = []
    best_result = -1
    for epoch_index in [0] if reference else range(1, training_config["epochs"] + 1):
        batch_start_time = time.monotonic()
        training_loss = (
            None
            if reference
            else fit_epoch(
                prediction_model,
                token_ids,
                true_labels,
                document_pairs,
                optimizer,
                schedule,
                random_generator,
                category_tag.startswith("rank"),
            )
        )
        fit_seconds = time.monotonic() - batch_start_time
        batch_start_time = time.monotonic()
        prediction_scores = infer(prediction_model, validation_tokens)
        statistics, parsed_object = assess(validation_checks, prediction_scores)
        precision_values = {
            field_name: round(field_value["ap"], 6) for field_name, field_value in statistics.items()
        }
        training_history.append(
            dict(
                epoch=epoch_index,
                loss=training_loss,
                fit_s=fit_seconds,
                score_s=time.monotonic() - batch_start_time,
                ap=precision_values,
                objective=parsed_object,
            )
        )
        print(
            category_tag,
            epoch_index,
            round(parsed_object, 5),
            precision_values,
            round(fit_seconds, 2),
            flush=True,
        )
        if parsed_object > best_result:
            if not reference:
                save_file(prediction_model.learned(), file_path)
            best_epoch, best_result, development_scores = epoch_index, parsed_object, prediction_scores
    if not reference:
        prediction_model.restore(file_path)
    raw_scores = infer(prediction_model, calibration_tokens)
    model_specs, low_threshold, cal_metrics = calibrate(calibration_rows, raw_scores)
    global_cut = cutoff(
        [document_record["label"] for document_record in calibration_rows],
        raw_scores,
        training_config["max_calibration_fpr"],
    )
    validation, unused_item = assess(
        validation_checks,
        adjust(
            [document_record["text"] for document_record in validation_rows],
            development_scores,
            model_specs,
        ),
        1.0,
        low_threshold,
    )
    file_names = {
        field_name: field_value
        for field_name, field_value in prior_config["files"].items()
        if not field_name.endswith("safetensors")
    }
    file_names[str(file_path.relative_to(project_root))] = digest(file_path)
    model_config = dict(
        format=2,
        name=model_name,
        recipe=model_recipe,
        revision=prior_config["revision"],
        files=file_names,
        threshold=1.0,
        low_threshold=low_threshold,
        calibration=model_specs,
        global_cut=global_cut,
        objective=best_result,
        epoch=best_epoch,
        trial=category_tag,
        selection=training_config["weights"],
        data_hash=sha(
            json.dumps(
                [
                    (document_record["id"], document_record["label"], sha(document_record["text"]))
                    for document_record in training_rows + validation_rows + calibration_rows
                ]
            )
        ),
        settings_hash=digest("configs/training.json"),
    )
    report_data = dict(
        cfg=model_config,
        n_train=len(training_rows) if not reference else 1012,
        training_pairs_per_epoch=0 if reference else len(document_pairs),
        validation=validation,
        cal_metrics=cal_metrics,
        history=training_history,
        settings=training_config,
        load_s=load_seconds,
        tokenize_s=tokenization_start,
        seconds=time.monotonic() - start_time,
        vram_mib=torch.cuda.max_memory_allocated() / 2**20,
        rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        device=torch.cuda.get_device_name(),
        torch=torch.__version__,
    )
    if reference:
        report_data["legacy"] = assess(
            validation_checks,
            development_scores,
            prior_config["threshold"],
            prior_config["low_threshold"],
        )[0]
    (training_log / (category_tag + ".json")).write_text(json.dumps(report_data, indent=2))
    np.savez(
        training_log / (category_tag + ".npz"), validation=development_scores, calibration=raw_scores
    )
    return report_data


def main():
    training_log.mkdir(exist_ok=True, parents=True)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Требуется CUDA с поддержкой BF16.")
    training_rows, validation_checks, calibration_rows = data()
    source_records = []
    for category_tag in ["reference", "bce", "rank", "rank3"]:
        document_record = trial(category_tag, training_rows, validation_checks, calibration_rows)
        source_records.append(document_record)
        gc.collect()
        torch.cuda.empty_cache()
    best_candidate = max(
        source_records, key=lambda document_record: document_record["cfg"]["objective"]
    )["cfg"]
    with (training_log / "validation.csv").open("w") as output_stream:
        csv_writer = csv.writer(output_stream)
        csv_writer.writerow(["trial", "epoch", "objective", *validation_checks, "seconds", "peak_mib"])
        for document_record in source_records:
            trial_config = document_record["cfg"]
            csv_writer.writerow(
                [
                    trial_config["trial"],
                    trial_config["epoch"],
                    trial_config["objective"],
                    *[
                        document_record["history"][trial_config["epoch"] - 1]["ap"][field_name]
                        for field_name in validation_checks
                    ],
                    document_record["seconds"],
                    document_record["vram_mib"],
                ]
            )
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(json.dumps(best_candidate, indent=2))
    print("frozen", best_candidate["trial"], digest(config_path), flush=True)


if __name__ == "__main__":
    main()
