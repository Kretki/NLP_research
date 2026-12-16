import csv
import json

from detector.data import processed_dir
from detector.runtime import Detector
from detector.torch_model import digest, project_root, results_dir
from scripts.train_gpu import dataset, measure, training_log


def all_trials():
    return [
        json.loads(trial_path.read_text())
        for trial_path in sorted(training_log.glob("*.json"))
        if trial_path.name.startswith(("mmBERT-", "multilingual-"))
    ]


def classic():
    unused_item, validation_checks = dataset(True)
    detector_model = Detector()
    model_scores = detector_model.predict(
        [document_record["text"] for document_record in sum(validation_checks.values(), [])]
    )
    statistics = measure(validation_checks, model_scores)
    print("hybrid, historical CPU AP objective", statistics["objective"])
    (training_log / "classic_validation.json").write_text(json.dumps(statistics, indent=2))


def freeze():
    trial_results = all_trials()
    assert len(trial_results) >= 14
    ranking_loss = sorted(trial_results, key=lambda text_item: -text_item["metrics"]["objective"])
    best_candidate = ranking_loss[0]
    for document_record in ranking_loss:
        trial_metrics = document_record["metrics"]
        print(
            document_record["name"],
            round(trial_metrics["objective"], 4),
            round(trial_metrics["web_dev"]["ap"], 4),
            trial_metrics["web_dev"]["fp"],
            trial_metrics["web_dev"]["tp"],
            round(trial_metrics["ru"]["ap"], 3),
        )
    table_rows = []
    for document_record in ranking_loss:
        trial_metrics = document_record["metrics"]
        input_row = dict(
            model=document_record["name"],
            objective=trial_metrics["objective"],
            fit_s=document_record["fit_s"],
            embedding_s=document_record.get("embedding_s", 0),
            score_s=document_record["score_s"],
            peak_mib=document_record["peak_mib"],
            rss_mib=document_record["rss_mib"],
            learned_bytes=document_record["weights_bytes"],
        )
        for lookup_key in ["val", "long_val", "web_dev", "ru", "en"]:
            for metric_name in ["ap", "f1", "tpr1", "auc", "fpr", "recall", "fixed_fpr", "fixed_tpr"]:
                input_row[lookup_key + "_" + metric_name] = trial_metrics[lookup_key][metric_name]
        input_row["pareto"] = not any(
            trial_record["metrics"]["objective"] > trial_metrics["objective"]
            and trial_record["score_s"] <= document_record["score_s"]
            for trial_record in ranking_loss
        )
        table_rows.append(input_row)
    with open("results/gpu/validation.csv", "w") as metric_name:
        csv_writer = csv.DictWriter(metric_name, fieldnames=table_rows[0])
        csv_writer.writeheader()
        csv_writer.writerows(table_rows)
    classic()
    base_model = project_root / "models/base" / best_candidate["recipe"]["base"]
    weights_path = results_dir / (best_candidate["name"] + ".safetensors")
    assert digest(weights_path) == best_candidate["sha256"]
    file_paths = [
        base_model / input_values
        for input_values in [
            "config.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "tokenizer.json",
            "model.safetensors" if "e5" in base_model.name else "pytorch_model.bin",
        ]
    ]
    if best_candidate["recipe"]["mode"] == "full":
        file_paths = file_paths[:-1]
    file_names = {
        str(file_path.relative_to(project_root)): digest(file_path)
        for file_path in [weights_path] + file_paths
    }
    input_paths = [
        processed_dir / (lookup_key + ".jsonl")
        for lookup_key in ("pairs", "web", "gpu_pairs", "fresh_web", "ru_pairs", "beemo")
    ]
    best_result, low_threshold = best_candidate["metrics"]["thresholds"]
    final_rows = dict(
        name=best_candidate["name"],
        recipe=best_candidate["recipe"],
        revision=best_candidate["revision"],
        files=file_names,
        datasets={str(file_path): digest(file_path) for file_path in input_paths},
        threshold=best_result,
        low_threshold=low_threshold,
        objective=best_candidate["metrics"]["objective"],
        selection="max weighted AP on val / long_val / web_dev",
        validation_sha256=digest("results/gpu/validation.csv"),
    )
    target_value = results_dir / "selected.json"
    if target_value.exists() and json.loads(target_value.read_text()) != final_rows:
        raise RuntimeError("Модель уже зафиксирована.")
    target_value.write_text(json.dumps(final_rows, indent=2))
    print("frozen", best_candidate["name"], best_result, low_threshold)


if __name__ == "__main__":
    freeze()
