import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from detector.classic import bounded
from detector.data import sha
from detector.experiment import get, labels, ordinary
from detector.metrics import evaluate, thresholds


def run():
    import torch
    from transformers import AutoModel, AutoTokenizer

    argument_parser = argparse.ArgumentParser()
    argument_parser.add_argument(
        "checkpoint",
        choices=["intfloat/multilingual-e5-base", "jhu-clsp/mmBERT-base", "jhu-clsp/mmBERT-small"],
    )
    argument_parser.add_argument("--revision", required=True)
    argument_parser.add_argument("--pool", choices=["mean", "cls"], default="mean")
    argument_parser.add_argument("--no-prefix", action="store_true")
    arguments = argument_parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(
        arguments.checkpoint, revision=arguments.revision, local_files_only=True
    )
    encoder_model = AutoModel.from_pretrained(
        arguments.checkpoint, revision=arguments.revision, local_files_only=True
    ).eval()
    compute_device = "cuda" if torch.cuda.is_available() else "cpu"
    encoder_model.to(compute_device)
    text_prefix = "query: " if "e5" in arguments.checkpoint and not arguments.no_prefix else ""

    def emb(document_rows):
        document_texts = bounded([document_record["text"] for document_record in document_rows])
        destination = Path("data/cache") / (
            "emb-" + sha(json.dumps(vars(arguments)) + json.dumps(document_texts)) + ".npy"
        )
        if not destination.exists():
            output_data = []
            with torch.no_grad():
                for batch_start in range(0, len(document_rows), 8):
                    encoded_batch = tokenizer(
                        [
                            text_prefix + sample_text
                            for sample_text in document_texts[batch_start : batch_start + 8]
                        ],
                        padding=True,
                        truncation=True,
                        max_length=512,
                        return_tensors="pt",
                    ).to(compute_device)
                    hidden_states = encoder_model(**encoded_batch).last_hidden_state
                    selection_mask = encoded_batch.attention_mask[:, :, None]
                    pooled_embeddings = (
                        hidden_states[:, 0]
                        if arguments.pool == "cls"
                        else (hidden_states * selection_mask).sum(1) / selection_mask.sum(1)
                    )
                    output_data.append(
                        torch.nn.functional.normalize(pooled_embeddings, dim=1).cpu().numpy()
                    )
            np.save(destination, np.vstack(output_data))
        return np.load(destination)

    training_rows, validation_rows, development_rows = (
        get("train"),
        ordinary(get("val")),
        get("web_dev"),
    )
    prediction_model = LogisticRegression(C=10).fit(emb(training_rows), labels(training_rows))
    prediction_scores = prediction_model.decision_function(emb(validation_rows))
    decision_threshold = thresholds(labels(validation_rows), prediction_scores)
    parsed_object = dict(
        config=vars(arguments),
        val=evaluate(validation_rows, prediction_scores, *decision_threshold),
        web_dev=evaluate(
            development_rows,
            prediction_model.decision_function(emb(development_rows)),
            *decision_threshold,
        ),
    )
    Path("experiments/optional-" + sha(str(arguments))[:10] + ".json").write_text(
        json.dumps(parsed_object, indent=2)
    )


if __name__ == "__main__":
    run()
