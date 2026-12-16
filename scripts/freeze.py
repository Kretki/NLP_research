import hashlib
import json
from pathlib import Path

from detector.data import processed_dir

model_name = "hybrid"


def digest(file_path):
    return hashlib.sha256(file_path.read_bytes()).hexdigest()


output_data = json.loads(Path("experiments/hybrid.json").read_text())
model_config = {
    "model": model_name,
    "sha256": digest(Path("models/hybrid.joblib")),
    "threshold": output_data["thresholds"][0],
    "low_threshold": output_data["thresholds"][1],
    "train_val_dev": output_data["data_sha"],
    "web_sha256": digest(processed_dir / "web.jsonl"),
    "pairs_sha256": digest(processed_dir / "pairs.jsonl"),
    "seed": output_data["seed"],
}
Path("models/selected.json").write_text(json.dumps(model_config, indent=2) + "\n")
