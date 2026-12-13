"""Evaluate the frozen detector on a local Parquet file, forwarding only id and text."""

import argparse
import csv
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import pyarrow.parquet as pq


def run(labels, output, device, evaluator=None, metrics=None):
    if labels.resolve() == output.resolve() or (
        metrics and metrics.resolve() in (labels.resolve(), output.resolve())
    ):
        raise ValueError("Use separate paths for labels, predictions and metrics")
    records = pq.read_table(labels, columns=["id", "text"]).to_pylist()
    ids = [r["id"] for r in records]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate input ids")
    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "documents.jsonl"
        with path.open("w", encoding="utf-8") as f:
            for r in records:
                print(json.dumps(r, ensure_ascii=False), file=f)
        cli = Path(__file__).resolve().parents[1] / "predict.py"
        subprocess.run(
            [
                sys.executable,
                str(cli),
                "--input",
                str(path),
                "--output",
                str(output),
                "--device",
                device,
            ],
            check=True,
        )
    with output.open(encoding="utf8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != ["id", "score", "pred"]:
            raise ValueError("Bad CSV header")
        rows = list(reader)
    if ids != [r["id"] for r in rows] or not all(
        math.isfinite(float(r["score"])) and r["pred"] == str(int(float(r["score"]) >= 1.0))
        for r in rows
    ):
        raise ValueError("Invalid prediction rows")
    if evaluator:
        args = [sys.executable, str(evaluator), "--labels", str(labels), "--predictions", str(output)]
        if metrics:
            metrics.parent.mkdir(exist_ok=True, parents=True)
            args += ["--out", str(metrics)]
        subprocess.run(args, check=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--labels", type=Path, default=Path("public.parquet"))
    p.add_argument("--output", type=Path, default=Path("predictions.csv"))
    p.add_argument("--evaluate", type=Path)
    p.add_argument("--metrics", type=Path)
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    a = p.parse_args()
    if a.metrics and not a.evaluate:
        p.error("--metrics requires --evaluate")
    run(a.labels, a.output, a.device, a.evaluate, a.metrics)


if __name__ == "__main__":
    main()
