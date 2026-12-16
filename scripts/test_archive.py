import csv
import json
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

from detector.data import read
from detector.torch_model import digest
from scripts.package import control_archive


def run():
    target_value = Path("results/detector")
    with tempfile.TemporaryDirectory() as temporary_dir:
        root_dir = Path(temporary_dir)
        with zipfile.ZipFile(control_archive) as release_archive:
            release_archive.extractall(root_dir)
        output_values = []
        profiles = []
        for compute_device in ["cpu", "auto"]:
            subprocess.run(
                [
                    sys.executable,
                    "predict.py",
                    "--input",
                    "tests/smoke.jsonl",
                    "--output",
                    "smoke.csv",
                    "--profile",
                    "profile.json",
                    "--device",
                    compute_device,
                ],
                cwd=root_dir,
                check=True,
            )
            with (root_dir / "smoke.csv").open() as input_stream:
                output_values.append(list(csv.DictReader(input_stream)))
            profiles.append(json.loads((root_dir / "profile.json").read_text()))
        assert profiles[0]["device"] == "cpu" and "NVIDIA" in profiles[1]["device"]
        model_inputs = list(read(root_dir / "tests/smoke.jsonl"))
        for first_record, second_record, reference_record in zip(
            *output_values, model_inputs, strict=True
        ):
            assert (
                first_record["id"] == second_record["id"] == reference_record["id"]
                and first_record["pred"] == second_record["pred"]
            )
        score_delta = max(
            abs(float(first_result["score"]) - float(second_result["score"]))
            for first_result, second_result in zip(*output_values, strict=True)
        )
        assert score_delta <= 1e-3
        (target_value / "smoke.csv").write_bytes((root_dir / "smoke.csv").read_bytes())
        (target_value / "portable.json").write_text(
            json.dumps(
                dict(
                    sha256=digest(control_archive),
                    profiles=profiles,
                    n=len(model_inputs),
                    max_delta=score_delta,
                ),
                indent=2,
            )
        )
        print(profiles[1]["device"], len(model_inputs), score_delta)


if __name__ == "__main__":
    run()
