import csv
import gc
import json
import time

import numpy as np
import torch

from detector.metrics import evaluate
from detector.torch_model import Encoder, digest, infer, results_dir
from scripts.freeze_gpu import all_trials
from scripts.test_gpu import output_dir, views
from scripts.train_gpu import dataset, training_log


def compare():
    model_config = json.loads((results_dir / "selected.json").read_text())
    assert digest("results/gpu/validation.csv") == model_config["validation_sha256"]
    unused_item, validation_checks = dataset(True)
    test_cases = {
        test_name: field_value
        for test_name, field_value in views().items()
        if not test_name.startswith("beemo")
    }
    training_history = {}
    for trial_record in all_trials():
        model_name = trial_record["name"]
        model_state = results_dir / (model_name + ".safetensors")
        assert trial_record["sha256"] == digest(model_state)
        start_time = time.monotonic()
        prediction_model = Encoder(trial_record["recipe"], restoring=True)
        prediction_model.restore(model_state)
        prediction_model.cuda()
        document_rows = sum(validation_checks.values(), []) + sum(test_cases.values(), [])
        prediction_scores = infer(
            prediction_model,
            prediction_model.tokenize([document_record["text"] for document_record in document_rows]),
        )
        expected = np.load(training_log / (model_name + ".npy"))
        score_delta = float(np.max(abs(prediction_scores[: len(expected)] - expected)))
        print(model_name, "max validation delta", score_delta, flush=True)
        assert score_delta <= 1e-3
        record_count = len(expected)
        output_data = {}
        decision_threshold = trial_record["metrics"]["thresholds"]
        for test_name, test_subset in test_cases.items():
            output_data[test_name] = evaluate(
                test_subset,
                prediction_scores[record_count : record_count + len(test_subset)],
                *decision_threshold,
            )
            if test_name == "previous_test":
                for language_code in ["en", "ru"]:
                    selection_mask = np.array(
                        [document_record["lang"] == language_code for document_record in test_subset]
                    )
                    output_data[test_name + "/lang/" + language_code] = evaluate(
                        [
                            document_record
                            for document_record in test_subset
                            if document_record["lang"] == language_code
                        ],
                        prediction_scores[record_count : record_count + len(test_subset)][
                            selection_mask
                        ],
                        *decision_threshold,
                    )
            record_count += len(test_subset)
        np.save(output_dir / (model_name + ".test.npy"), prediction_scores[len(expected) :])
        training_history[model_name] = dict(
            metrics=output_data,
            max_validation_delta=score_delta,
            elapsed_s=time.monotonic() - start_time,
        )
        del prediction_model
        gc.collect()
        torch.cuda.empty_cache()
        (output_dir / "comparison.json").write_text(json.dumps(training_history, indent=2))
    with (output_dir / "comparison.csv").open("w") as output_stream:
        csv_writer = csv.writer(output_stream)
        csv_writer.writerow(
            "model AP ROC_AUC TPR_at_FPR_1pct F1 RU_AP EN_AP fresh_RU_AP previous_web_AP unknown_Phi_AP fresh_web_AP web_FPR web_TPR paraphrase_recall dev_seconds vram_train_mib".split()
        )
        for trial_record in all_trials():
            model_name = trial_record["name"]
            trial_metrics = training_history[model_name]["metrics"]
            web_metrics = trial_metrics["fresh_web"]
            transfer_metrics = trial_metrics["previous_test"]
            csv_writer.writerow(
                [
                    model_name,
                    transfer_metrics["ap"],
                    transfer_metrics["auc"],
                    transfer_metrics["tpr1"],
                    transfer_metrics["f1"],
                    trial_metrics["previous_test/lang/ru"]["ap"],
                    trial_metrics["previous_test/lang/en"]["ap"],
                    trial_metrics["fresh_ru"]["ap"],
                    trial_metrics["previous_web"]["ap"],
                    trial_metrics["fresh_phi"]["ap"],
                    web_metrics["ap"],
                    web_metrics["fpr"],
                    web_metrics["recall"],
                    trial_metrics["previous_paraphrase"]["recall"],
                    trial_record["score_s"],
                    trial_record["peak_mib"],
                ]
            )


if __name__ == "__main__":
    compare()
