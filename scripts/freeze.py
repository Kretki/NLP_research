"""Reissue deployment metadata from the validation-selected model."""

import hashlib
import json
from pathlib import Path

from detector.data import PROC

name = "hybrid"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


result = json.loads(Path("experiments/hybrid.json").read_text())
cfg = {
    "model": name,
    "sha256": digest(Path("models/hybrid.joblib")),
    "threshold": result["thresholds"][0],
    "low_threshold": result["thresholds"][1],
    "train_val_dev": result["data_sha"],
    "web_sha256": digest(PROC / "web.jsonl"),
    "pairs_sha256": digest(PROC / "pairs.jsonl"),
    "seed": result["seed"],
}
Path("models/selected.json").write_text(json.dumps(cfg, indent=2) + "\n")
