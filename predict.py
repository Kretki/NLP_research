"""Offline UTF-8 JSONL to id,score,pred. Output is committed atomically."""

import argparse
import csv
import json
import math
import os
import tempfile
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1" if key.startswith("OPENBLAS") else "6"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"


def load_detector(device="auto"):
    import torch

    from detector.inference import WebDetector

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device not in ("cpu", "cuda"):
        raise ValueError("Expected cpu, cuda or auto")
    return WebDetector(device)


def predict(src, dst, detector=None):
    if Path(src).resolve() == Path(dst).resolve():
        raise ValueError("Input and output must be distinct")
    model = detector or load_detector()
    seen = set()
    ids = []
    texts = []
    temp = None

    def flush():
        if not ids:
            return
        scores = model.predict(texts)
        for doc, score in zip(ids, scores, strict=True):
            if not math.isfinite(score):
                raise ValueError("Non-finite score")
            writer.writerow([doc, repr(float(score)), int(score >= model.threshold)])
        ids.clear()
        texts.clear()

    try:
        with (
            open(src, encoding="utf-8-sig") as f,
            tempfile.NamedTemporaryFile(
                dir=Path(dst).parent, mode="w", encoding="utf-8", newline="", delete=False
            ) as out,
        ):
            temp = Path(out.name)
            writer = csv.writer(out)
            writer.writerow(["id", "score", "pred"])
            for i, line in enumerate(f, 1):
                try:
                    row = json.loads(line)
                    key, s = row["id"], row["text"]
                    if not isinstance(key, str) or not isinstance(s, str) or key in seen:
                        raise ValueError
                except (KeyError, ValueError, TypeError) as e:
                    raise ValueError(f"Line {i}: expected a unique string id and string text") from e
                ids.append(key)
                seen.add(key)
                texts.append(s)
                if len(ids) >= 32:
                    flush()
            flush()
        temp.replace(dst)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--profile", help="Save PyTorch timing and memory statistics as JSON")
    a = p.parse_args()
    if a.profile and Path(a.profile).resolve() in (Path(a.input).resolve(), Path(a.output).resolve()):
        p.error("Use a separate profile file")
    detector = load_detector(a.device)
    predict(a.input, a.output, detector)
    if a.profile:
        Path(a.profile).write_text(json.dumps(detector.profile(), indent=2))
