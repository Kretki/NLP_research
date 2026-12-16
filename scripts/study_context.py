"""Влияние длины контекста и очистки текста."""

import time

import numpy as np
import pandas as pd
import torch

from detector.study import local_scores, paragraphs, partial_model, view
from scripts.study_data import dataset_dir, results_dir
from scripts.study_metrics import metrics
from scripts.study_stack import frame


def run():
    input_data = frame("public")
    validation_frame = input_data[input_data.part == "dev"]
    prediction_model = partial_model("mmBERT-small-partial", "cuda")
    source_records = []
    for run_mode, window_width, window_count in [
        ("canonical", token_width, window_count)
        for token_width, window_count in [
            (192, 1),
            (192, 2),
            (192, 3),
            (256, 3),
            (512, 3),
            (1024, 2),
            (2048, 1),
        ]
    ] + [
        (aggregate_index, 192, 3)
        for aggregate_index in [
            "raw",
            "plain",
            "paragraph",
            "compat",
            "shift",
            "rotate",
            "short",
            "units",
        ]
    ]:
        document_texts = [view(document_text, run_mode) for document_text in validation_frame.text]
        if run_mode == "shift":
            document_texts = [sample_text[90:] for sample_text in document_texts]
        if run_mode == "rotate":
            document_texts = [
                sample_text[len(sample_text) // 2 :] + " " + sample_text[: len(sample_text) // 2]
                for sample_text in document_texts
            ]
        if run_mode == "short":
            document_texts = [sample_text[:950] for sample_text in document_texts]
        start_time = time.monotonic()
        if run_mode == "units":
            documents = [paragraphs(sample_text) for sample_text in document_texts]
            split_names = np.cumsum([len(document_windows) for document_windows in documents])
            window_scores = local_scores(prediction_model, sum(documents, []), window_width, 1)[:, 0]
            from detector.study import window_stats

            prediction_scores = np.array(
                [window_stats(score_group) for score_group in np.split(window_scores, split_names[:-1])]
            )
        else:
            prediction_scores = local_scores(
                prediction_model,
                document_texts,
                window_width,
                window_count,
                batch_size=max(1, 4096 // window_width),
            )
        elapsed_seconds = time.monotonic() - start_time
        for aggregate_index, model_name in [
            (0, "mean"),
            (1, "median"),
            (3, "max"),
            (6, "top2"),
            (14, "logsumexp"),
        ]:
            source_records.append(
                dict(
                    mode=run_mode,
                    width=window_width,
                    windows=window_count,
                    pool=model_name,
                    time=elapsed_seconds,
                    **metrics(validation_frame.label, prediction_scores[:, aggregate_index]),
                )
            )
        pd.DataFrame(source_records).to_csv(results_dir / "context.csv", index=False)
        print(
            run_mode,
            window_width,
            window_count,
            round(elapsed_seconds, 2),
            round(source_records[-5]["ap"], 4),
            flush=True,
        )


def mdeb():
    from sklearn.linear_model import LogisticRegression
    from transformers import AutoModel, AutoTokenizer

    from scripts.study_train import corpora

    document_pairs, development_rows, unused_item = corpora()
    training_rows = []
    for source_name in ["web", "detect", "trace", "slop", "grad"]:
        for human_record, generated_records in document_pairs[source_name][:160]:
            training_rows.extend([human_record, generated_records[0]])
    result_rows = []
    for model_name in ["mdeb", "mmBERT-small", "mmBERT-base", "multilingual-e5-base"]:
        file_path = dataset_dir / model_name if model_name == "mdeb" else "models/base/" + model_name
        tokenizer = AutoTokenizer.from_pretrained(file_path, local_files_only=True)
        prediction_model, file_info = AutoModel.from_pretrained(
            file_path,
            local_files_only=True,
            use_kernels=False,
            weights_only=True,
            output_loading_info=True,
        )
        if file_info["missing_keys"]:
            print(model_name, file_info["missing_keys"][:3])
            continue
        prediction_model.eval().cuda()
        feature_vector = []
        input_data = training_rows + development_rows
        start_time = time.monotonic()
        with torch.no_grad():
            for batch_start in range(0, len(input_data), 32):
                text_prefix = "query: " if model_name.startswith("multilingual") else ""
                token_batch = tokenizer(
                    [
                        text_prefix + view(document_record["text"])
                        for document_record in input_data[batch_start : batch_start + 32]
                    ],
                    padding=True,
                    truncation=True,
                    max_length=192,
                    return_tensors="pt",
                ).to("cuda")
                hidden_states = prediction_model(
                    input_ids=token_batch.input_ids, attention_mask=token_batch.attention_mask
                ).last_hidden_state
                feature_vector.append(
                    torch.nn.functional.normalize(
                        (hidden_states * token_batch.attention_mask[:, :, None]).sum(1)
                        / token_batch.attention_mask.sum(1, keepdim=True)
                    )
                    .cpu()
                    .numpy()
                )
        features_matrix = np.concatenate(feature_vector)
        elapsed_seconds = time.monotonic() - start_time
        true_labels = np.array([document_record["label"] for document_record in training_rows])
        hidden_states = (
            LogisticRegression(C=20, max_iter=400)
            .fit(features_matrix[: len(true_labels)], true_labels)
            .decision_function(features_matrix[len(true_labels) :])
        )
        for validation_source, subset_rows in pd.DataFrame(development_rows).groupby("source"):
            result_rows.append(
                dict(
                    model=model_name,
                    source=validation_source,
                    seconds=elapsed_seconds,
                    **metrics(subset_rows.label, hidden_states[subset_rows.index]),
                )
            )
        print(model_name, elapsed_seconds, flush=True)
        pd.DataFrame(result_rows).to_csv(results_dir / "frozen.csv", index=False)
        del prediction_model


if __name__ == "__main__":
    import sys

    for command_line in sys.argv[1:]:
        dict(mdeb=mdeb, context=run)[command_line]()
