"""Сверка с официальным оценщиком по локальному Parquet."""

import argparse
import csv
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import pyarrow.parquet as pq


def run(labels_path, predictions_path, compute_device, evaluator_path=None, metrics_path=None):
    if labels_path.resolve() == predictions_path.resolve() or (
        metrics_path and metrics_path.resolve() in (labels_path.resolve(), predictions_path.resolve())
    ):
        raise ValueError("Для меток, прогнозов и метрик требуются разные файлы.")
    source_records = pq.read_table(labels_path, columns=["id", "text"]).to_pylist()
    document_ids = [document_record["id"] for document_record in source_records]
    if len(set(document_ids)) != len(document_ids):
        raise ValueError("Во входном файле повторяются идентификаторы.")
    predictions_path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory() as working_directory:
        file_path = Path(working_directory) / "documents.jsonl"
        with file_path.open("w", encoding="utf-8") as output_stream:
            for document_record in source_records:
                print(json.dumps(document_record, ensure_ascii=False), file=output_stream)
        cli_path = Path(__file__).resolve().parents[1] / "predict.py"
        subprocess.run(
            [
                sys.executable,
                str(cli_path),
                "--input",
                str(file_path),
                "--output",
                str(predictions_path),
                "--device",
                compute_device,
            ],
            check=True,
        )
    with predictions_path.open(encoding="utf8") as output_stream:
        input_reader = csv.DictReader(output_stream)
        if input_reader.fieldnames != ["id", "score", "pred"]:
            raise ValueError("Неверный заголовок CSV.")
        document_rows = list(input_reader)
    if document_ids != [document_record["id"] for document_record in document_rows] or not all(
        math.isfinite(float(document_record["score"]))
        and document_record["pred"] == str(int(float(document_record["score"]) >= 1.0))
        for document_record in document_rows
    ):
        raise ValueError("Неверный формат прогноза или порядок строк.")
    if evaluator_path:
        arguments = [
            sys.executable,
            str(evaluator_path),
            "--labels",
            str(labels_path),
            "--predictions",
            str(predictions_path),
        ]
        if metrics_path:
            metrics_path.parent.mkdir(exist_ok=True, parents=True)
            arguments += ["--out", str(metrics_path)]
        subprocess.run(arguments, check=True)


def main():
    argument_parser = argparse.ArgumentParser()
    argument_parser.add_argument("--labels", type=Path, default=Path("public.parquet"))
    argument_parser.add_argument("--output", type=Path, default=Path("predictions.csv"))
    argument_parser.add_argument("--evaluate", type=Path)
    argument_parser.add_argument("--metrics", type=Path)
    argument_parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    arguments = argument_parser.parse_args()
    if arguments.metrics and not arguments.evaluate:
        argument_parser.error("Для --metrics требуется параметр --evaluate.")
    run(arguments.labels, arguments.output, arguments.device, arguments.evaluate, arguments.metrics)


if __name__ == "__main__":
    main()
