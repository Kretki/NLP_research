"""Обучение на парах без меток public."""

import argparse
import resource
import time
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
from safetensors.torch import save_file
from torch.nn import functional as F

from detector.study import view
from detector.torch_model import Encoder, infer
from scripts.study_data import dataset_dir, manifest_dir, random_seed, read, results_dir, uid
from scripts.study_metrics import metrics

encoder_recipe = dict(
    base="mmBERT-small", mode="partial", pool="mean", tokens=192, windows=1, prefix=""
)
training_plan = {
    "E1": ["web"],
    "E2": ["detect"],
    "E3": ["trace"],
    "E4": ["grad"],
    "E5": ["detect", "trace", "grad", "slop"],
    "E6": ["web", "web", "web", "detect", "trace"],
    "E7hard": ["detect", "trace", "grad", "slop"],
    "E7random": ["detect", "trace", "grad", "slop"],
    "E8": ["detect", "trace", "grad", "slop"],
    "E9": ["detect", "trace", "grad", "slop"],
    "E10": ["detect", "trace", "grad", "slop"],
    "E5rank": ["detect", "trace", "grad", "slop"],
    "E5margin": ["detect", "trace", "grad", "slop"],
    "E5full": ["detect", "trace", "grad", "slop"],
    "E5lora": ["detect", "trace", "grad", "slop"],
    "E5base": ["detect", "trace", "grad", "slop"],
    "E5freeze": ["detect", "trace", "grad", "slop"],
    "E5double": ["detect", "trace", "grad", "slop"],
    "E5small": ["detect", "trace", "grad", "slop"],
    "E2tri": ["detect"],
    "E5strong": ["detect", "trace", "grad", "slop"],
}


def original():
    for document_record in read("data/processed/dataset.jsonl"):
        if document_record["split"] in ["train", "validation"]:
            yield dict(
                document_record,
                group=document_record["source_document_id"],
                part="fit" if document_record["split"] == "train" else "dev",
                source="web",
                kind=document_record["generation_type"],
            )


def corpora():
    document_groups = defaultdict(list)
    development_rows = []
    mixed_rows = []
    for source_records in [
        read(dataset_dir / "external.jsonl"),
        original(),
        read(dataset_dir / "public.jsonl"),
        read(dataset_dir / "own.jsonl") if (dataset_dir / "own.jsonl").exists() else [],
    ]:
        for document_record in source_records:
            if document_record["kind"] == "update":
                continue
            if document_record["part"] == "fit" and document_record["source"] == "mixed":
                mixed_rows.append(document_record)
                continue
            if document_record["label"] < 0:
                continue
            if document_record["part"] == "dev":
                development_rows.append(document_record)
            if document_record["part"] != "fit" or document_record["source"] == "public":
                continue
            document_groups[document_record["group"]].append(document_record)
    document_pairs = defaultdict(list)
    for group_key, grouped_records in sorted(document_groups.items()):
        human_records = [
            source_record for source_record in grouped_records if not source_record["label"]
        ]
        generated_records = [
            source_record for source_record in grouped_records if source_record["label"]
        ]
        if not human_records or not generated_records:
            continue
        sampling_arm = grouped_records[0].get("arm", grouped_records[0]["source"])
        document_pairs[sampling_arm].append((human_records[0], generated_records))
    for language_code in ["ru", "en"]:
        pair_count = min(
            sum(
                human_record["lang"] == language_code
                for human_record, unused_item in document_pairs[sampling_method]
            )
            for sampling_method in ["hard", "random"]
        )
        for group_key in ["hard", "random"]:
            document_pairs[group_key] = [
                document_pair
                for document_pair in document_pairs[group_key]
                if document_pair[0]["lang"] != language_code
            ] + [
                document_pair
                for document_pair in document_pairs[group_key]
                if document_pair[0]["lang"] == language_code
            ][:pair_count]
    document_pairs["own"] = document_pairs["hard"] + document_pairs["random"]
    counts_by_stratum = defaultdict(int)
    validation_rows = []
    for source_record in sorted(
        development_rows, key=lambda candidate_record: uid(candidate_record["id"])
    ):
        lookup_key = source_record["source"], source_record["label"], source_record["lang"]
        if counts_by_stratum[lookup_key] >= 72:
            continue
        counts_by_stratum[lookup_key] += 1
        validation_rows.append(source_record)
    print(
        "training pairs",
        {group_key: len(field_value) for group_key, field_value in document_pairs.items()},
        "dev",
        len(validation_rows),
        "mixed",
        len(mixed_rows),
        flush=True,
    )
    return document_pairs, validation_rows, mixed_rows


def token_targets(token_offsets, intervals):
    # Смещения до нормализации. Правая граница исключена.
    token_labels = []
    for start_offset, end_offset in token_offsets:
        if end_offset <= start_offset:
            token_labels.append(-1)
            continue
        matched_rows = sum(
            max(0, min(end_offset, interval_end) - max(start_offset, interval_start))
            for interval_start, interval_end in intervals
        )
        token_labels.append(int(matched_rows * 2 >= end_offset - start_offset))
    return token_labels


def token_pass(encoder_model, batch_examples, max_length=192):
    token_batch = encoder_model.tokenize.tokenizer(
        [document_record["text"] for document_record in batch_examples],
        return_offsets_mapping=True,
        return_tensors="pt",
        truncation=True,
        max_length=max_length,
        padding=True,
    )
    token_offsets = token_batch.pop("offset_mapping").tolist()
    token_labels = torch.tensor(
        [
            token_targets(token_offsets, source_record["intervals"])
            for token_offsets, source_record in zip(token_offsets, batch_examples)
        ],
        device="cuda",
    )
    hidden_states = encoder_model.body(
        input_ids=token_batch.input_ids.cuda(), attention_mask=token_batch.attention_mask.cuda()
    ).last_hidden_state
    token_logits = encoder_model.head(hidden_states).squeeze(-1).float()
    return token_logits, token_labels


def evaluate_tokens(encoder_model):
    encoder_model.eval()
    document_rows = []
    for data_partition in ["dev", "locked"]:
        selected_indices = [
            token_metrics
            for token_metrics in read(dataset_dir / "external.jsonl")
            if token_metrics["source"] == "mixed" and token_metrics["part"] == data_partition
        ]
        ground_truth = []
        data_values = []
        with torch.no_grad():
            for batch_start in range(0, len(selected_indices), 16):
                token_predictions, token_targets_batch = token_pass(
                    encoder_model, selected_indices[batch_start : batch_start + 16], 512
                )
                ground_truth.extend(
                    [field_value[field_value >= 0].cpu().numpy() for field_value in token_targets_batch]
                )
                data_values.extend(
                    [
                        document_scores[document_labels >= 0].cpu().numpy()
                        for document_scores, document_labels in zip(
                            token_predictions, token_targets_batch
                        )
                    ]
                )
        true_labels = np.concatenate(ground_truth)
        predicted_scores = np.concatenate(data_values)
        if data_partition == "dev":
            from scripts.study_metrics import threshold

            score_cutoff = threshold(true_labels, predicted_scores, "f1")
        token_metrics = metrics(true_labels, predicted_scores, score_cutoff)
        token_metrics.update(
            part=data_partition,
            cut=score_cutoff,
            docs=len(selected_indices),
            iou=token_metrics["tp"]
            / max(1, token_metrics["tp"] + token_metrics["fp"] + token_metrics["fn"]),
            mae=np.mean(
                [
                    abs(np.mean(predicted_values >= score_cutoff) - expected_values.mean())
                    for predicted_values, expected_values in zip(data_values, ground_truth)
                    if len(expected_values)
                ]
            ),
        )
        document_rows.append(token_metrics)
    pd.DataFrame(document_rows).to_csv(results_dir / "intervals.csv", index=False)


def recipe(model_name):
    return dict(
        encoder_recipe,
        base="mmBERT-base" if model_name == "E5base" else encoder_recipe["base"],
        mode={"E5freeze": "frozen", "E5strong": "full", "E5full": "full", "E5lora": "lora"}.get(
            model_name, "partial"
        ),
    )


def train(model_name, input_data, destination=manifest_dir):
    torch.manual_seed(random_seed)
    random_generator = np.random.default_rng(random_seed)
    torch.cuda.reset_peak_memory_stats()
    document_pairs, validation_rows, mixed_rows = input_data
    started_at = time.monotonic()
    encoder_model = Encoder(recipe(model_name)).cuda()
    auxiliary_head = torch.nn.Linear(encoder_model.head.in_features, 4).cuda()
    optimizer = torch.optim.AdamW(
        [
            {
                "params": [
                    model_parameter
                    for model_parameter in encoder_model.body.parameters()
                    if model_parameter.requires_grad
                ],
                "lr": 3e-5,
            },
            {
                "params": list(encoder_model.head.parameters()) + list(auxiliary_head.parameters()),
                "lr": 0.00065,
            },
        ],
        weight_decay=0.01,
    )
    tokenize_documents = encoder_model.tokenize
    validation_tokens = tokenize_documents(
        [view(sample_record["text"]) for sample_record in validation_rows]
    )
    cache_path = {}

    def pack(batch_examples):
        unique_records = {
            sample_record["id"]: view(sample_record["text"])
            for sample_record in batch_examples
            if sample_record["id"] not in cache_path
        }
        if unique_records:
            cache_path.update(zip(unique_records, tokenize_documents(list(unique_records.values()))))
        return [cache_path[sample_record["id"]] for sample_record in batch_examples]

    training_steps = 192 if model_name == "E5strong" else 96 if model_name == "E5double" else 48
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step_number: (
            min(1, (step_number + 1) / 6) * (1 - 0.7 * step_number / (training_steps + 32))
        ),
    )
    seen_ids = set()
    elapsed_time = 0.0
    training_log = []
    for row_index in range(training_steps + 32):
        encoder_model.train()
        start_time = time.monotonic()
        batch_examples = []
        for pair_index in range(16):
            if row_index < training_steps:
                data_source = training_plan[model_name][
                    (16 * row_index + pair_index) % len(training_plan[model_name])
                ]
            else:
                data_source = "web"
                if pair_index % 4 == 0:
                    data_source = {"E7hard": "hard", "E7random": "random", "E10": "own"}.get(
                        model_name, data_source
                    )
                if model_name == "E6" and pair_index % 5 == 0:
                    data_source = "trace" if row_index % 2 else "detect"
            candidates = document_pairs[data_source]
            sample_limit = min(len(candidates), 64) if model_name == "E5small" else len(candidates)
            human_record, generated_records = candidates[random_generator.integers(sample_limit)]
            seen_ids.add(human_record["group"])
            batch_examples.extend(
                [human_record, generated_records[random_generator.integers(len(generated_records))]]
            )
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            embedding_vector = encoder_model.embeddings(pack(batch_examples))[0]
            document_logits = encoder_model.head(embedding_vector).flatten().float()
            binary_labels = torch.arange(len(batch_examples), device="cuda").float() % 2
            training_loss = F.binary_cross_entropy_with_logits(document_logits, binary_labels)
            score_margin = document_logits[1::2] - document_logits[::2]
            if model_name in ["E5rank", "E8"]:
                training_loss = training_loss + 0.5 * F.softplus(-score_margin).mean()
            if model_name == "E5margin":
                training_loss = training_loss + 0.5 * F.relu(1 - score_margin).mean()
            if model_name in ["E8", "E2tri"]:
                auxiliary_logits = auxiliary_head(embedding_vector).float()
                class_logits = torch.tensor(
                    [
                        0
                        if not sample_record["label"]
                        else (
                            2
                            if sample_record["kind"] in ["refined", "rewrite", "pivot", "paraphrase"]
                            else 1
                        )
                        for sample_record in batch_examples
                    ],
                    device="cuda",
                )
                training_loss = training_loss + 0.3 * F.cross_entropy(
                    auxiliary_logits[:, :3], class_logits
                )
                if model_name == "E8":
                    target_value = torch.tensor(
                        [
                            sample_record.get("intensity", float(sample_record["label"]))
                            for sample_record in batch_examples
                        ],
                        device="cuda",
                    )
                    training_loss = training_loss + 0.3 * F.mse_loss(
                        auxiliary_logits[:, 3].sigmoid(), target_value
                    )
            if model_name == "E9":
                token_logits, interval_logits = token_pass(
                    encoder_model,
                    [
                        mixed_rows[pair_index]
                        for pair_index in random_generator.integers(len(mixed_rows), size=12)
                    ],
                )
                selection_mask = interval_logits >= 0
                per_document = F.binary_cross_entropy_with_logits(
                    token_logits, interval_logits.clamp(min=0).float(), reduction="none"
                )
                training_loss = (
                    training_loss
                    + 0.6
                    * (
                        (per_document * selection_mask).sum(1) / selection_mask.sum(1).clamp(min=1)
                    ).mean()
                )
        if not torch.isfinite(training_loss):
            raise ValueError(f"Некорректная функция потерь для {model_name}")
        training_loss.backward()
        torch.nn.utils.clip_grad_norm_(encoder_model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        torch.cuda.synchronize()
        elapsed_time += time.monotonic() - start_time
        if row_index + 1 in [training_steps, training_steps + 32] or (
            model_name == "E5strong" and row_index + 1 in [48, 96, 144]
        ):
            document_logits = infer(encoder_model, validation_tokens, batch_size=64)
            for source_name, subset_rows in pd.DataFrame(validation_rows).groupby("source"):
                training_log.append(
                    dict(
                        name=model_name,
                        step=row_index + 1,
                        source=source_name,
                        groups=len(seen_ids),
                        train_s=elapsed_time,
                        wall_s=time.monotonic() - started_at,
                        vram=torch.cuda.max_memory_allocated() // 2**20,
                        rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024,
                        **metrics(subset_rows.label, document_logits[subset_rows.index]),
                    )
                )
            print(
                model_name,
                row_index + 1,
                round(elapsed_time, 1),
                {
                    document_record["source"]: round(document_record["ap"], 3)
                    for document_record in training_log
                    if document_record["step"] == row_index + 1
                },
                flush=True,
            )
    file_path = destination / f"{model_name}.safetensors"
    save_file(encoder_model.learned(), file_path)
    if model_name in ["E8", "E2tri"]:
        save_file(auxiliary_head.state_dict(), destination / f"{model_name}_aux.safetensors")
    pd.DataFrame(training_log).to_csv(destination / f"{model_name}.csv", index=False)


def load_model(model_name, destination=manifest_dir):
    encoder_model = Encoder(recipe(model_name), restoring=True)
    encoder_model.restore(destination / f"{model_name}.safetensors")
    return encoder_model.to("cuda").eval()


if __name__ == "__main__":
    argument_parser = argparse.ArgumentParser()
    argument_parser.add_argument("names", nargs="*")
    argument_parser.add_argument("--features", nargs="+")
    argument_parser.add_argument("--intervals", action="store_true")
    arguments = argument_parser.parse_args()
    if arguments.intervals:
        evaluate_tokens(load_model("E9"))
    elif arguments.features:
        from scripts.study_features import cache_key, get

        for model_name in arguments.names:
            encoder_model = load_model(model_name)
            for data_source in arguments.features:
                document_texts = [
                    view(document_record["text"])
                    for document_record in read(dataset_dir / f"{data_source}.jsonl")
                ]
                started_at = time.monotonic()
                model_scores = infer(
                    encoder_model, encoder_model.tokenize(document_texts), batch_size=64
                )
                file_path = get(data_source, model_name)
                temporary_path = file_path.with_suffix(".partial.npz")
                np.savez(
                    temporary_path, key=cache_key(data_source, model_name), x=model_scores[:, None]
                )
                temporary_path.replace(file_path)
                print(model_name, data_source, time.monotonic() - started_at, flush=True)
    else:
        input_data = corpora()
        for model_name in arguments.names or list(training_plan):
            if not (manifest_dir / f"{model_name}.csv").exists():
                train(model_name, input_data)
            pd.concat(
                [
                    pd.read_csv(checkpoint_path)
                    for checkpoint_path in sorted(manifest_dir.glob("E*.csv"))
                ]
            ).to_csv(results_dir / "adaptation.csv", index=False)
