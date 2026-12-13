"""Exercise the actual release in an empty directory on both CPU and auto (GPU)."""

import csv
import json
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

from detector.data import read
from detector.torch_model import digest
from scripts.package import ARCHIVE


def run():
    target = Path("results/detector")
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        with zipfile.ZipFile(ARCHIVE) as z:
            z.extractall(root)
        outputs = []
        profiles = []
        for device in ["cpu", "auto"]:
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
                    device,
                ],
                cwd=root,
                check=True,
            )
            with (root / "smoke.csv").open() as f:
                outputs.append(list(csv.DictReader(f)))
            profiles.append(json.loads((root / "profile.json").read_text()))
        assert profiles[0]["device"] == "cpu" and "NVIDIA" in profiles[1]["device"]
        inputs = list(read(root / "tests/smoke.jsonl"))
        for a, b, x in zip(*outputs, inputs, strict=True):
            assert a["id"] == b["id"] == x["id"] and a["pred"] == b["pred"]
        delta = max(abs(float(x["score"]) - float(y["score"])) for x, y in zip(*outputs, strict=True))
        assert delta <= 1e-3
        (target / "smoke.csv").write_bytes((root / "smoke.csv").read_bytes())
        (target / "portable.json").write_text(
            json.dumps(
                dict(sha256=digest(ARCHIVE), profiles=profiles, n=len(inputs), max_delta=delta),
                indent=2,
            )
        )
        print(profiles[1]["device"], len(inputs), delta)


if __name__ == "__main__":
    run()
