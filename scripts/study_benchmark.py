"""Замеры в независимых процессах."""

import csv
import json
import os
import subprocess
import sys
import time

import numpy as np

from scripts.study_data import dataset_dir, digest, read, results_dir, write


def main():
    dataset_rows = list(read(dataset_dir / "public.jsonl"))
    random_generator = np.random.default_rng(47291)
    selected = random_generator.choice(len(dataset_rows), 2996, replace=False)
    document_rows = [
        dict(id=dataset_rows[run_number]["id"], text=dataset_rows[run_number]["text"])
        for run_number in selected
    ]
    document_rows.extend(
        [
            dict(id="empty", text=""),
            dict(id="one", text="Я"),
            dict(id='a,"例', text="🧁 中文 العربية"),
            dict(id="extreme", text=("Текст смешанной страницы. A long document. " * 17000)[:650000]),
        ]
    )
    assert len(document_rows[-1]["text"]) == 650000
    file_path = dataset_dir / "bench.jsonl"
    write(file_path, document_rows)
    run_summaries = []
    predictions_list = []
    for run_number in [1, 2]:
        statistics = dataset_dir / f"profile{run_number}.json"
        csv_path = dataset_dir / f"bench{run_number}.csv"
        start_time = time.monotonic()
        child_process = subprocess.Popen(
            [
                sys.executable,
                "predict.py",
                "--input",
                str(file_path),
                "--output",
                str(csv_path),
                "--device",
                "cuda",
                "--profile",
                str(statistics),
            ]
        )
        unused_item, exit_status, resource_usage = os.wait4(child_process.pid, 0)
        child_process.returncode = os.waitstatus_to_exitcode(exit_status)
        if child_process.returncode:
            raise RuntimeError("Не удалось выполнить классификацию.")
        elapsed_seconds = time.monotonic() - start_time
        metric_details = json.loads(statistics.read_text())
        prediction_rows = list(csv.DictReader(csv_path.open()))
        assert [prediction_row["id"] for prediction_row in prediction_rows] == [
            prediction_row["id"] for prediction_row in document_rows
        ]
        run_scores = np.array([float(prediction_row["score"]) for prediction_row in prediction_rows])
        assert np.isfinite(run_scores).all() and np.array_equal(
            run_scores >= 1, [int(prediction_row["pred"]) for prediction_row in prediction_rows]
        )
        predictions_list.append(run_scores)
        run_summaries.append(
            dict(
                seconds=elapsed_seconds,
                rss_mib=resource_usage.ru_maxrss / 1024,
                output_sha256=digest(csv_path),
                docs_s=len(document_rows) / elapsed_seconds,
                tokenized_tokens_s=metric_details["tokenized_tokens"] / elapsed_seconds,
                **metric_details,
            )
        )
        print(run_number, elapsed_seconds, resource_usage.ru_maxrss / 1024, flush=True)
    import torch

    output_data = dict(
        gpu=torch.cuda.get_device_name(),
        torch=torch.__version__,
        runs=run_summaries,
        input_sha256=digest(file_path),
        max_abs_delta=float(abs(predictions_list[0] - predictions_list[1]).max()),
        changed=int(np.sum((predictions_list[0] >= 1) != (predictions_list[1] >= 1))),
        extreme_chars=len(document_rows[-1]["text"]),
        manifest=digest("models/study/ensemble/manifest.json"),
    )
    (results_dir / "benchmark.json").write_text(json.dumps(output_data, indent=2) + "\n")
    assert (
        output_data["changed"] == 0
        and output_data["max_abs_delta"] <= 0.001
        and max(run_record["seconds"] for run_record in run_summaries) < 1800
    )


if __name__ == "__main__":
    main()
