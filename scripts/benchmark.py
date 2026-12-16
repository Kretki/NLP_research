import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from itertools import islice
from pathlib import Path

import numpy as np

from detector.data import processed_dir, raw_data_dir, read, write


def build():
    documents = []
    for document_record in read(processed_dir / "pairs.jsonl"):
        documents.append(dict(id=document_record["id"], text=document_record["text"]))
    for row_index, document_record in enumerate(
        islice(read(next(raw_data_dir.glob("c4-validation*gz"))), 2996 - len(documents))
    ):
        documents.append(dict(id=f"archive-{row_index}", text=document_record["text"][:650000]))
    documents.extend(
        [
            dict(id="empty", text=""),
            dict(id="one", text="ñ"),
            dict(id='тест,"🚲', text="Привет! 你好 — é"),
            dict(id="long", text=("Русский и English. 天気は晴れ。 " * 35000)[:650000]),
        ]
    )
    assert (
        len({sample_record["id"] for sample_record in documents}) == 3000
        and len(documents[-1]["text"]) == 650000
    )
    return documents


def main(compute_device="cuda"):
    cli_path = "predict.py"
    directory_path = Path("results/detector")
    directory_path.mkdir(exist_ok=True, parents=True)
    documents = build()
    input_path = Path("data/cache/bench.jsonl")
    write(input_path, documents)
    statistics = []
    predictions = []
    for row_index in range(2):
        output_path = directory_path / f"bench{row_index}.csv"
        metric_values = directory_path / f"profile{row_index}.json"
        options_list = ["--model", "control", "--device", compute_device] + [
            "--profile",
            str(metric_values),
        ]
        start_time = time.perf_counter()
        child_process = subprocess.Popen(
            [
                sys.executable,
                cli_path,
                "--input",
                str(input_path),
                "--output",
                str(output_path),
                *options_list,
            ]
        )
        process_id, exit_status, resource_usage = os.wait4(child_process.pid, 0)
        child_process.returncode = os.waitstatus_to_exitcode(exit_status)
        if child_process.returncode:
            raise RuntimeError("Не удалось получить прогнозы.")
        elapsed_seconds = time.perf_counter() - start_time
        with output_path.open(encoding="utf8") as input_stream:
            csv_reader = csv.DictReader(input_stream)
            assert csv_reader.fieldnames == ["id", "score", "pred"]
            document_rows = list(csv_reader)
        assert [document_record["id"] for document_record in document_rows] == [
            document_record["id"] for document_record in documents
        ]
        prediction_scores = np.array(
            [float(document_record["score"]) for document_record in document_rows]
        )
        class_labels = np.array([int(document_record["pred"]) for document_record in document_rows])
        assert np.isfinite(prediction_scores).all() and set(class_labels) <= {0, 1}
        run_profile = json.loads(metric_values.read_text())
        assert np.array_equal(
            class_labels,
            prediction_scores
            >= json.loads(Path("models/detector/selected.json").read_text())["threshold"],
        )
        predictions.append((prediction_scores, class_labels))
        statistics.append(
            dict(
                elapsed_s=elapsed_seconds,
                profile=run_profile,
                docs_s=len(documents) / elapsed_seconds,
                peak_mib=resource_usage.ru_maxrss / 1024,
                sha256=hashlib.sha256(output_path.read_bytes()).hexdigest(),
            )
        )
    score_delta = float(np.max(abs(predictions[0][0] - predictions[1][0])))
    changed_count = int(sum(predictions[0][1] != predictions[1][1]))
    report_data = dict(
        runs=statistics,
        docs=len(documents),
        chars=sum(len(document_record["text"]) for document_record in documents),
        max_chars=max(len(document_record["text"]) for document_record in documents),
        median_chars=float(np.median([len(document_record["text"]) for document_record in documents])),
        max_delta=score_delta,
        changed=changed_count,
        device=compute_device,
        input_sha256=hashlib.sha256(input_path.read_bytes()).hexdigest(),
    )
    (directory_path / "benchmark.json").write_text(json.dumps(report_data, indent=2))
    print(report_data)
    assert (
        score_delta <= 1e-3
        and changed_count == 0
        and max(run_profile["elapsed_s"] for run_profile in statistics) < 1800
    )


if __name__ == "__main__":
    import argparse

    argument_parser = argparse.ArgumentParser()
    argument_parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    main(argument_parser.parse_args().device)
