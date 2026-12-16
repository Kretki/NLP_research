"""Сборка и автономная проверка модели."""

import csv
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from scripts.package import build, digest, prepare_run, runtime_archive


def smoke():
    python_path = Path(".venv_check/bin/python").absolute()
    with tempfile.TemporaryDirectory() as temporary_dir:
        root_dir = Path(temporary_dir)
        weight_count = prepare_run(root_dir)
        environment = dict(
            os.environ, HF_HUB_OFFLINE="1", HF_HOME=str(root_dir / "empty-hf"), PYTHONPATH=""
        )
        subprocess.run(
            [
                str(python_path),
                "-I",
                "-c",
                "import torch,transformers;print(torch.__version__,transformers.__version__)",
            ],
            env=environment,
            cwd=root_dir,
            check=True,
        )
        for run_number in [1, 2]:
            subprocess.run(
                [
                    str(python_path),
                    "predict.py",
                    "--input",
                    "tests/smoke.jsonl",
                    "--output",
                    f"out{run_number}.csv",
                    "--device",
                    "cpu",
                ],
                cwd=root_dir,
                check=True,
                env=environment,
            )
        assert digest(root_dir / "out1.csv") == digest(root_dir / "out2.csv")
        with (root_dir / "out1.csv").open() as input_stream:
            document_rows = list(csv.DictReader(input_stream))
        assert len(document_rows) == len((root_dir / "tests/smoke.jsonl").read_text().splitlines())
        output_data = dict(
            sha256=digest(runtime_archive),
            bytes=runtime_archive.stat().st_size,
            smoke=digest(root_dir / "out1.csv"),
            rows=len(document_rows),
            runs=2,
            weight_files=weight_count,
        )
        Path("results/study/distribution.json").write_text(json.dumps(output_data, indent=2) + "\n")
        print(output_data)


if __name__ == "__main__":
    for job_name in sys.argv[1:]:
        dict(build=build, smoke=smoke)[job_name]()
